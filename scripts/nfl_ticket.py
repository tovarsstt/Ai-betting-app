#!/usr/bin/env python3
"""
nfl_ticket.py — evalua un parlay NFL de punta a punta con TODO el motor:
  mercado (ESPN, linea actual) + motor calibrado line-model v2 (numeros clave, sd heterocedastico, Platt) + simulador drive-por-drive (lesiones, QB)
  -> probabilidad por pierna en TU linea, mezcla 85% mercado / 15% simulador (el simulador no le gana al cierre: solo aporta flujo e informacion de lesiones),
  -> probabilidad conjunta (juegos distintos = independientes), EV, comparacion con el cash-out, y que pierna cambiar por una linea mas segura/justa.

legs = [{"team": "JAX", "opp": "PHI", "home": "JAX", "kind": "spread"|"ml", "line": -5.5, "odds": 1.59}, ...]   line = handicap del equipo (ML: omitir)
"""
from __future__ import annotations
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import line_model_service as lm
import nfl_fair
import nfl_sim_service as ns

W_SIM = 0.0   # wf_eval 2024-25 (388 juegos): peso optimo del sim sobre el cierre = 0 (MAE, Brier, logloss)


def _spread_price(ps: dict) -> tuple:
    """(devigged P(home covers its spread), opening home spread) from ESPN's DraftKings pointSpread block; (None, None) when a price or line is missing."""
    try:
        d = nfl_fair.american_to_decimal(np.array([float(ps["home"]["close"]["odds"]), float(ps["away"]["close"]["odds"])]))
        q = float(nfl_fair.devig_two_way(d[0], d[1]))
    except (KeyError, TypeError, ValueError):
        q = None
    try:
        op = float(ps["home"]["open"]["line"])
    except (KeyError, TypeError, ValueError):
        op = None
    return q, op


def espn_lines() -> dict:
    u = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    d = json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=25))
    out = {}
    for e in d["events"]:
        c = e["competitions"][0]
        h_ = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]["abbreviation"]
        a_ = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]["abbreviation"]
        h, a = ns.team_code(h_) or h_, ns.team_code(a_) or a_                       # abreviaturas de ESPN (WSH, LAR) -> codigo nflverse (WAS, LA)
        o = (c.get("odds") or [{}])[0]
        det, ou = o.get("details"), o.get("overUnder")
        sp = None                                            # spread del LOCAL (negativo = local favorito)
        if det and det.upper() not in ("EVEN", "PK", "PICK", "OFF"):
            try:                                             # 'DET -3.5'; cualquier otro formato -> sin linea (no se adivina) en vez de tumbar TODO el scoreboard
                t, v = det.split()[0], float(det.split()[1])
                tc = ns.team_code(t) or t
                sp = v if tc == h else -v if tc == a else None
            except (IndexError, ValueError):
                sp = None
        q_home, sp_open = _spread_price(o.get("pointSpread") or {})
        out[(h, a)] = {"home_spread": sp, "total": ou, "state": e["status"]["type"]["state"], "kickoff": e["date"], "event_id": e["id"], "q_home_cover": q_home, "open_spread": sp_open}
    return out


def cover_prob(pmf_home: dict, side_is_home: bool, handicap: float | None) -> float:
    """P(el equipo cubre su handicap).  handicap negativo = da puntos.  ML = handicap 0 (empate cuenta 1/2)."""
    hcap = 0.0 if handicap is None else float(handicap)
    tot = 0.0
    for m, p in pmf_home.items():
        mt = m if side_is_home else -m                       # margen del equipo
        v = mt + hcap
        tot += p * (1.0 if v > 0 else 0.5 if v == 0 else 0.0)
    return tot


def cover_probs(pmf_home: dict, side_is_home: bool, handicap: float | None) -> tuple[float, float]:
    """(P(gana), P(push)).  cover_prob = P(gana) + 0.5*P(push) pays a push as HALF a win, which misprices every integer line (-3, +7: the key numbers): Stake REFUNDS a push.
    Exact EV of a refund-on-push leg is p_win*odds + p_push - 1 and its fair price is (1 - p_push) / p_win.  ML (handicap None) has no push: a tie there splits 50/50."""
    hcap = 0.0 if handicap is None else float(handicap)
    win = push = 0.0
    for m, p in pmf_home.items():
        v = (m if side_is_home else -m) + hcap
        if v > 0: win += p
        elif v == 0: push += p
    if handicap is None:
        return win + 0.5 * push, 0.0
    return win, push


def leg_ev(p_win: float, p_push: float, odds: float) -> float:
    """EV per $1 of a leg that refunds on push."""
    return p_win * odds + p_push - 1.0


def fair_odds(p_win: float, p_push: float) -> float | None:
    """Break-even decimal price of a refund-on-push leg: (1 - p_push) / p_win."""
    return round((1.0 - p_push) / p_win, 2) if p_win > 0 else None


def _fair_params():
    """nfl_fair parameters (market-anchored margins and totals with learned key numbers, validated 2021-26); None -> the older curve is used."""
    return json.loads(nfl_fair.PARAMS.read_text()) if nfl_fair.PARAMS.exists() else None


def platt(p: float) -> float:
    """Old moneyline recalibration (it belongs to the older margin curve; the nfl_fair distribution is used as is)."""
    V = lm._nfl_v2()
    if _fair_params() or not V:
        return p
    lg = float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))
    return float(1 / (1 + np.exp(-(V["platt"]["a"] * lg + V["platt"]["b"]))))


def market_pmf(home_spread: float, absences=None, total: float = 44.0, q_cover: float = 0.5) -> dict:
    V = lm._nfl_v2()
    mu = -float(home_spread)                                                          # nflverse: positivo = local favorito
    coef = dict(zip(V["feature_cols"], V["coef"])) if V else {}
    adj = 0.0                                   # the market number already holds home field; adding the old "hfa" (0.04) moved -3/-7 off the integer and turned P(cover | no push) into P(margin >= 4)
    for t in (V["tiers"] if V else []):
        h = float((absences or {}).get("home", {}).get(t, 0.0)); a = float((absences or {}).get("away", {}).get(t, 0.0))
        adj += coef.get(f"d_{t}", 0.0) * (a - h)
    fair = _fair_params()
    if fair:
        margins, _ = nfl_fair.distributions(fair, mu + adj, float(total or 44.0), q_cover=q_cover)
        return {int(g): float(x) for g, x in zip(nfl_fair.MARGINS, margins[0])}
    grid, p, sd = lm._nfl_pmf(V, mu + adj)
    return {int(g): float(x) for g, x in zip(grid, p)}


def analyze(legs: list[dict], stake: float, payout: float, cashout: float | None = None, n_sim: int = 8000) -> dict:
    lines = espn_lines()
    rows, p_mkt_joint, p_sim_joint = [], 1.0, 1.0
    games = sorted({(lg["home"], lg["opp"] if lg["team"] == lg["home"] else lg["team"]) for lg in legs})
    sims = {}
    if len(games) > 1:                                                     # varios juegos: simular en paralelo (6 procesos)
        try:
            import nfl_board as nb
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=min(6, len(games))) as ex:
                for h_, a_, r_ in ex.map(nb._sim_one, [(h_, a_, n_sim) for h_, a_ in games]):
                    sims[(h_, a_)] = r_
        except Exception:
            sims = {}
    p_eff, wins, group_idx = [], [], {}
    for lg in legs:
        h, a = lg["home"], lg["opp"] if lg["team"] == lg["home"] else lg["team"]
        info = lines.get((h, a), {})
        sp = info.get("home_spread")
        side_home = lg["team"] == h
        hcap = None if lg["kind"] == "ml" else float(lg["line"])
        r = {"leg": f"{lg['team']} {'ML' if hcap is None else f'{hcap:+g}'}", "game": f"{a} @ {h}", "odds": lg["odds"], "mercado_ESPN_local": sp, "estado": info.get("state")}
        pm = pm_push = None
        if sp is not None:
            mk = market_pmf(sp, total=info.get("total") or 44.0, q_cover=info.get("q_home_cover") or 0.5)
            if hcap is None:                                                  # moneyline: P(gana) calibrada. Platt se aplica al LOCAL y el visitante es su complemento
                p_home = platt(cover_prob(mk, True, None))                    # (platt(1-p) != 1-platt(p) porque b != 0: dos pernas ML del mismo juego sumaban 0.98)
                pm, pm_push = (p_home if side_home else 1.0 - p_home), 0.0
            else:
                w_, pp_ = cover_probs(mk, side_home, hcap); pm, pm_push = w_ + 0.5 * pp_, pp_
        ps = ps_push = None
        cached = sims.get((h, a))
        if cached:
            pmf = cached["pmf"]; ps = cover_prob(pmf, side_home, hcap); ps_push = cover_probs(pmf, side_home, hcap)[1]
            r["sim"] = {**cached["info"]}
        else:
            sim = ns.simulate_matchup(h, a, n=n_sim)
            if sim.get("status") == "OK":
                pmf = {int(k): v for k, v in sim["margin_pmf"].items()}
                ps = cover_prob(pmf, side_home, hcap); ps_push = cover_probs(pmf, side_home, hcap)[1]
                r["sim"] = {"margen_medio_local": sim["margin_home_minus_away"]["mean"], "total_medio": sim["total"]["mean"], "p_local_gana": sim["p_home_win"],
                            "qbs": {k: v.get("name") for k, v in sim["qbs"].items()},
                            "faltan_titulares": {t: v.get("missing_starters_vs_last_game") for t, v in (sim.get("lineup") or {}).items() if isinstance(v, dict)}}
        if pm is None and ps is None:                                          # sin linea ESPN (juego en curso / terminado) Y sin simulador: no hay probabilidad que inventar
            return {"status": "SIN_PROBABILIDAD", "detalle": f"sin linea de mercado ni simulador para {r['leg']} ({r['game']}): no se evalua el ticket", "piernas": rows + [r]}
        p = (1 - W_SIM) * pm + W_SIM * ps if (pm is not None and ps is not None) else (pm if pm is not None else ps)
        pp = ((1 - W_SIM) * pm_push + W_SIM * ps_push) if (pm is not None and ps is not None) else (pm_push if pm is not None else ps_push)
        pw = p - 0.5 * pp                                                       # P(gana) estricto
        r.update({"p_mercado": None if pm is None else round(pm, 4), "p_simulador": None if ps is None else round(ps, 4), "p_final": round(p, 4), "p_push": round(pp, 4),
                  "p_implicita_libro": round(1 / lg["odds"], 4), "edge_vs_precio": round(p - 1 / lg["odds"], 4), "ev_por_$1": round(leg_ev(pw, pp, lg["odds"]), 4)})
        # lineas alternas del MISMO equipo: que cuota justa tendria la linea mas corta/larga
        ladder = {}
        if sp is not None and hcap is not None:
            mk = market_pmf(sp, total=info.get("total") or 44.0, q_cover=info.get("q_home_cover") or 0.5)
            for d in (-3, -2, -1, 0, 1, 2, 3):
                h2 = hcap + d
                qw, qp = cover_probs(mk, side_home, h2)
                if ps is not None:
                    sw, spush = cover_probs(pmf, side_home, h2); qw, qp = (1 - W_SIM) * qw + W_SIM * sw, (1 - W_SIM) * qp + W_SIM * spush
                q = qw + 0.5 * qp
                ladder[f"{h2:+g}"] = {"p": round(q, 3), "cuota_justa": fair_odds(qw, qp)}
        r["escalera_misma_pierna"] = ladder
        rows.append(r)
        wins.append(pw); p_eff.append(pw + pp / lg["odds"])    # p_eff * odds - 1 = EV exacto de la pierna con reembolso en push
        group_idx.setdefault((h, a), []).append(len(rows) - 1)
        p_mkt_joint *= pm if pm is not None else p
        p_sim_joint *= ps if ps is not None else p
    # varias piernas del MISMO juego (SGM pegado como multi): NO son independientes -> probabilidad conjunta exacta sobre la misma distribucion de margen, no el producto
    same_game = {g: ix for g, ix in group_idx.items() if len(ix) > 1}
    aviso = None
    if same_game:
        aviso = ("Hay piernas del MISMO juego: no son independientes. La probabilidad conjunta de ese juego se calcula sobre la distribucion de margen (push cuenta como perdida); "
                 "Stake ademas fija su propio precio para el SGM: compara con la cuota que te muestre.")
        for (h, a), ix in same_game.items():
            info = lines.get((h, a), {}); sp = info.get("home_spread")
            if sp is None:
                continue
            mk = market_pmf(sp, total=info.get("total") or 44.0, q_cover=info.get("q_home_cover") or 0.5)
            def _ok(m, lg_):
                v = (m if lg_["team"] == h else -m) + (0.0 if lg_["kind"] == "ml" else float(lg_["line"]))
                return v > 0
            pg = sum(pr for m, pr in mk.items() if all(_ok(m, legs[i]) for i in ix))
            for i in ix:
                p_eff[i] = None
            p_eff[ix[0]] = pg; wins[ix[0]] = pg
            for i in ix[1:]:
                p_eff[i] = 1.0; wins[i] = 1.0
    p_eff = [x if x is not None else 1.0 for x in p_eff]
    p_win_ticket = float(np.prod(wins))
    ev_exact = float(payout * np.prod(p_eff) - stake)
    odds_total = float(np.prod([l["odds"] for l in legs]))
    out = {"piernas": rows, "cuota_total": round(odds_total, 2), "pago_si_gana": payout, "stake": stake,
           "P_gana_ticket": round(p_win_ticket, 4), "P_solo_mercado": round(p_mkt_joint, 4), "P_solo_simulador": round(p_sim_joint, 4), "P_implicita_libro": round(1 / odds_total, 4),
           "EV_en_$": round(ev_exact, 2), "EV_pct": round(100 * ev_exact / stake, 1) if stake else None,
           "vig_acumulado_aprox_pct": None}
    if aviso:
        out["aviso_mismo_juego"] = aviso
    try:                                                                  # incertidumbre: cada P de pierna ~ Beta(p*k, (1-p)*k), k=300 (muestra efectiva de la ventana empirica + error de modelo)
        rng = np.random.default_rng(1); k_eff = 300.0
        draws = np.prod([rng.beta(max(pe, 1e-3) * k_eff, max(1 - pe, 1e-3) * k_eff, 20000) for pe in p_eff], axis=0)
        out["P_gana_ticket_IC90"] = [round(float(np.percentile(draws, 5)), 4), round(float(np.percentile(draws, 95)), 4)]
        out["EV_pct_IC90"] = [round(100 * (float(np.percentile(draws, 5)) * payout - stake) / stake, 1), round(100 * (float(np.percentile(draws, 95)) * payout - stake) / stake, 1)]
    except Exception:
        pass
    if cashout is not None:
        out["cashout"] = {"oferta": cashout, "valor_esperado_de_mantener": round(ev_exact + stake, 2), "mantener_menos_cashout": round(ev_exact + stake - cashout, 2)}
    return out


if __name__ == "__main__":
    legs = [{"team": "JAX", "opp": "PHI", "home": "JAX", "kind": "spread", "line": -5.5, "odds": 1.59},
            {"team": "NE", "opp": "LV", "home": "NE", "kind": "spread", "line": -1.5, "odds": 1.55},
            {"team": "MIN", "opp": "NO", "home": "NO", "kind": "ml", "line": None, "odds": 1.70},
            {"team": "MIA", "opp": "CIN", "home": "MIA", "kind": "spread", "line": 7.5, "odds": 1.75},
            {"team": "DET", "opp": "ARI", "home": "ARI", "kind": "spread", "line": -3.5, "odds": 1.74}]
    print(json.dumps(analyze(legs, 10.0, 127.57, 7.185), indent=1, ensure_ascii=False))


def analyze_text(text: str, n_sim: int = 6000) -> dict:
    """Pega el ticket de Stake tal cual -> parseo -> analisis completo (solo NFL por ahora; otros deportes devuelven lo parseado + aviso)."""
    import ticket_parser as tp
    P = tp.parse(text)
    legs, bad = [], []
    for g in P["legs"]:
        first, second = g.get("first_listed"), g.get("second_listed")
        h, a = ns.team_code(first or ""), ns.team_code(second or "")
        t = ns.team_code(g["team"])
        if not (h and a and t) or t not in (h, a):
            bad.append(g); continue
        legs.append({"team": t, "opp": a if t == h else h, "home": h, "kind": g["kind"], "line": g["line"], "odds": g["odds"]})
    out = {"parseado": P, "piernas_no_nfl_o_no_entendidas": bad}
    if legs and not bad and P.get("stake") and P.get("payout"):
        out["analisis"] = analyze(legs, P["stake"], P["payout"], P.get("cashout"), n_sim)
    elif bad:
        out["aviso"] = "Hay piernas que no se pudieron mapear a equipos NFL; no se analiza el ticket completo (no se adivina)."
    return out
