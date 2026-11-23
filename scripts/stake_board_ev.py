#!/usr/bin/env python3
"""stake_board_ev.py: pega el TABLERO de un partido NFL de Stake (el texto tal cual: Ganador, Handicap, Total, 1a Mitad, totales por equipo, cuartos, 1x2, prorroga, MT/TC)
y devuelve, para CADA linea, mi probabilidad, la cuota justa y el EV. Mercados principales (ML, handicap, total) = mercado de ESPN/DK mezclado con el simulador con el peso validado nfl_ticket.W_SIM (hoy 0: el simulador no le gana al cierre)
(calibrado con numeros clave, Platt; peso del simulador = nfl_ticket.W_SIM). Derivados (mitades, cuartos, equipo, 1x2 reglamentario, OT, MT/TC) = simulador drive por drive con los mismos QB y lesiones, recentrado a las
medias mezcladas: MENOS preciso (error tipico 3-5 pp). Sin edge validado: es para ver DONDE esta el precio justo, no una senal.
Uso: python3 scripts/stake_board_ev.py < tablero.txt"""
from __future__ import annotations
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns, nfl_ticket as nt, line_model_service as lm

OT_RATE_HIST = 0.0584
H1_SHARE_HIST = 0.505     # proporcion de puntos finales anotados en la 1a mitad (nflverse 2019-25: .5045; total>=52: .5085)
ODDS = re.compile(r"^(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}$"); LINE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")
SKIP = {"tabla", "todo", "seleccionar", "ocultar piernas"}
HEAD = [(re.compile(r"^ganador \(incl", re.I), "ML"), (re.compile(r"^h[aá]ndicap \(incl", re.I), "HC"), (re.compile(r"^total \(incl", re.I), "TOT"),
        (re.compile(r"^1[ºo°] mitad\s*-\s*h[aá]ndicap", re.I), "H1HC"), (re.compile(r"^1[ºo°] mitad\s*-\s*1x2", re.I), "H11X2"), (re.compile(r"^1[ºo°] mitad\s*-\s*total", re.I), "H1TOT"),
        (re.compile(r"^(?P<team>.+?) total \(incl", re.I), "TEAMTOT"), (re.compile(r"^(?P<q>\d)\S*\s+cuarto\s*-\s*(?P<k>1x2|apuesta sin empate|h[aá]ndicap|total)", re.I), "Q"),
        (re.compile(r"^mitad de tiempo/tiempo completo", re.I), "HTFT"), (re.compile(r"^1x2$", re.I), "X12"), (re.compile(r"^habr[aá] pr[oó]rroga", re.I), "OT")]


def _o(t): return float(t.replace(".", "").replace(",", "."))      # Stake: 1,59 -> 1.59 ; 1.234,00 -> 1234.0


def tokens(text: str) -> list[str]:
    return [t.strip() for t in text.replace("\r", "").split("\n") if t.strip() and t.strip().lower() not in SKIP]


def sections(toks):
    idx = []
    for i, t in enumerate(toks):
        for rx, kind in HEAD:
            m = rx.match(t)
            if m:
                if kind == "TEAMTOT" and t.lower().startswith("total"): continue
                idx.append((i, kind, m.groupdict())); break
    out = []
    for j, (i, kind, g) in enumerate(idx):
        end = idx[j + 1][0] if j + 1 < len(idx) else len(toks)
        out.append((kind, g, toks[i + 1:end]))
    return out


def table_rows(body, with_names=True):
    """[nombre1, nombre2, (linea1, cuota1, linea2, cuota2)*] -> (nombres, filas)"""
    names, i = [], 0
    while i < len(body) and not (LINE.match(body[i]) or ODDS.match(body[i])):
        names.append(body[i]); i += 1
    rows = []
    while i + 3 < len(body) + 0 and i + 3 <= len(body) - 1 + 0 + 0 or i + 3 < len(body):
        a, b, c, d = body[i:i + 4]
        if LINE.match(a) and ODDS.match(b) and LINE.match(c) and ODDS.match(d):
            rows.append((float(a), _o(b), float(c), _o(d))); i += 4
        else:
            break
    return names, rows


def parse_board(text: str) -> dict:
    P = {"ML": None, "HC": [], "TOT": [], "H1HC": [], "H1TOT": [], "H11X2": None, "TEAMTOT": {}, "Q": {}, "HTFT": [], "X12": None, "OT": None, "teams": None}
    for kind, g, body in sections(tokens(text)):
        if kind == "ML" and len(body) >= 4: P["ML"] = (body[0], _o(body[1]), body[2], _o(body[3])); P["teams"] = (body[0], body[2])
        elif kind in ("HC", "H1HC"):
            names, rows = table_rows(body); P[kind] = rows
            if names and not P["teams"]: P["teams"] = tuple(names[:2])
        elif kind in ("TOT", "H1TOT"):
            body = [b for b in body if b.lower() not in ("más de", "mas de", "menos de")]; _, rows = table_rows(body); P[kind] = rows
        elif kind == "TEAMTOT":
            body = [b for b in body if b.lower() not in ("más de", "mas de", "menos de")]; _, rows = table_rows(body); P["TEAMTOT"][g["team"].strip()] = rows
        elif kind == "H11X2" and len(body) >= 6: P["H11X2"] = (_o(body[1]), _o(body[3]), _o(body[5]))
        elif kind == "X12" and len(body) >= 6: P["X12"] = (_o(body[1]), _o(body[3]), _o(body[5]))
        elif kind == "OT" and len(body) >= 4: P["OT"] = (_o(body[1]), _o(body[3]))
        elif kind == "HTFT":
            for k in range(0, len(body) - 1, 2):
                if "/" in body[k] and ODDS.match(body[k + 1]): P["HTFT"].append((body[k], _o(body[k + 1])))
        elif kind == "Q":
            q, k = int(g["q"]), g["k"].lower()
            if k == "1x2" and len(body) >= 6: P["Q"].setdefault(q, {})["x12"] = (_o(body[1]), _o(body[3]), _o(body[5]))
            elif k.startswith("apuesta") and len(body) >= 4: P["Q"].setdefault(q, {})["dnb"] = (_o(body[1]), _o(body[3]))
            elif k.startswith("h"): P["Q"].setdefault(q, {})["hc"] = table_rows(body)[1]
    return P


def main_pmf(home, away, hs, total, n=15000):
    r = ns.simulate_matchup(home, away, n=n)
    sim_pmf = {int(k): v for k, v in r["margin_pmf"].items()}
    W = nt.W_SIM                                         # mismo peso que nfl_ticket/nfl_board (antes aqui 0.15 fijo y alla 0: la misma pierna tenia dos probabilidades)
    mk = nt.market_pmf(hs); pmf = {m: (1 - W) * p + W * sim_pmf.get(m, 0) for m, p in mk.items()}
    V = lm._nfl_v2(); pw = nt.cover_prob(pmf, True, 0.0); lg = np.log(np.clip(pw, 1e-4, 1 - 1e-4) / (1 - np.clip(pw, 1e-4, 1 - 1e-4)))
    p_ml = float(1 / (1 + np.exp(-(V["platt"]["a"] * lg + V["platt"]["b"]))))
    M = lm._model("nfl"); tots = total + lm._pool(M["res_t"], M["res_t_ou"], total, 700)
    def p_over(L): return float(lm._p(tots - L))         # P(over) + 1/2 P(push)
    p_over.push = lambda L: float(np.mean(tots == L))    # P(push): linea entera -> Stake reembolsa
    return pmf, p_ml, p_over, r


def price(P: dict, n_q: int = 6000) -> dict:
    t1, t2 = P["teams"]; home, away = ns.team_code(t1), ns.team_code(t2)
    ln = nt.espn_lines().get((home, away)) or {}
    hs, total = ln.get("home_spread"), ln.get("total")
    if hs is None or total is None:                          # ESPN quita las lineas en juegos en curso / terminados: ultima foto guardada
        import nfl_live
        hs, total = nfl_live.pregame_line(home, away)
    if hs is None or total is None: return {"status": "SIN_LINEA", "detalle": f"ESPN no tiene linea para {away} @ {home}"}
    pmf, p_ml, p_over, r = main_pmf(home, away, hs, total)
    rows = []
    def add(mk, sel, odds, p, push=0.0):
        """p = P(gana) + 1/2 P(push). Con push > 0 (linea entera) Stake REEMBOLSA: EV = P(gana)*cuota + P(push) - 1 y cuota justa = (1 - P(push)) / P(gana); tratar el push como media
        victoria subestima la cuota justa 1-4% en +-3/+-7."""
        p = float(p); pw = p - 0.5 * push
        rows.append({"mercado": mk, "seleccion": sel, "cuota": odds, "p": round(p, 4), "cuota_justa": round((1 - push) / max(pw, 1e-6), 2), "EV_pct": round(100 * (pw * odds + push - 1), 1),
                     "tipo": "principal" if mk in ("ML", "Handicap", "Total") else "derivado"})
    if P["ML"]: add("ML", t1, P["ML"][1], p_ml); add("ML", t2, P["ML"][3], 1 - p_ml)
    for l1, o1, l2, o2 in P["HC"]:
        (w1, pp1), (w2, pp2) = nt.cover_probs(pmf, True, l1), nt.cover_probs(pmf, False, l2)
        add("Handicap", f"{home} {l1:+g}", o1, w1 + 0.5 * pp1, pp1); add("Handicap", f"{away} {l2:+g}", o2, w2 + 0.5 * pp2, pp2)
    for L, oo, _, ou in P["TOT"]: p = p_over(L); pp = p_over.push(L); add("Total", f"Over {L:g}", oo, p, pp); add("Total", f"Under {L:g}", ou, 1 - p, pp)
    need_q = any([P["H1HC"], P["H1TOT"], P["H11X2"], P["TEAMTOT"], P["Q"], P["HTFT"], P["X12"], P["OT"]])
    info = {"status": "OK", "partido": f"{away} @ {home}", "linea_mercado": {"spread_local": hs, "total": total}, "p_ml_local": round(p_ml, 4), "qbs": (r.get("qbs") or {})}
    if need_q:
        S = ns.simulate_quarters(home, away, n_q)
        if S.get("status") != "OK": info["aviso_derivados"] = S.get("error"); P = {k: v for k, v in P.items()}; need_q = False
    if need_q:
        C, F = S["cum"], S["final"]; HF, AF = F[:, 0], F[:, 1]
        mk_h, mk_a = (total - hs) / 2, (total + hs) / 2; bl_h, bl_a = (1 - nt.W_SIM) * mk_h + nt.W_SIM * HF.mean(), (1 - nt.W_SIM) * mk_a + nt.W_SIM * AF.mean(); kh, ka = bl_h / HF.mean(), bl_a / AF.mean()
        H1, A1 = C[:, 2] * kh, C[:, 3] * ka
        # el simulador pone ~47.6% de los puntos en la 1a mitad; nflverse 2019-25 (n=1871): 50.45% (50.85% con total>=52). Reescalar la 1a mitad a la proporcion historica quita el falso 'Under 1T'.
        s1 = H1_SHARE_HIST * (bl_h + bl_a) / max(float((H1 + A1).mean()), 1e-9); H1, A1 = H1 * s1, A1 * s1; M1, T1 = H1 - A1, H1 + A1
        pt_reg = OT_RATE_HIST            # tasa historica de OT/empate reglamentario (nflverse 2012-2025: 5.84%); el simulador empata de mas (7.5% a 19% segun el tramo)
        for l1, o1, l2, o2 in P["H1HC"]:
            pA = float(np.mean(M1 + l1 > 0) + .5 * np.mean(M1 + l1 == 0)); add("1T Handicap", f"{home} {l1:+g}", o1, pA); add("1T Handicap", f"{away} {l2:+g}", o2, 1 - pA)
        for L, oo, _, ou in P["H1TOT"]: p = float(np.mean(T1 > L)); add("1T Total", f"Over {L:g}", oo, p); add("1T Total", f"Under {L:g}", ou, 1 - p)
        if P["H11X2"]:
            d = C[:, 2] - C[:, 3]; w = (np.mean(d > 0), np.mean(d == 0), np.mean(d < 0)); [add("1T 1x2", s, o, p) for s, o, p in zip((home, "Empate", away), P["H11X2"], w)]
        for team, rws in P["TEAMTOT"].items():
            code = ns.team_code(team); X = HF * kh if code == home else AF * ka
            for L, oo, _, ou in rws: p = float(np.mean(X > L)); add("Total equipo", f"{code} Over {L:g}", oo, p); add("Total equipo", f"{code} Under {L:g}", ou, 1 - p)
        for q, mk in P["Q"].items():
            lo = [0, 2, 4, 6][q - 1]; cur = (C[:, lo] - (C[:, lo - 2] if q > 1 else 0)); cua = (C[:, lo + 1] - (C[:, lo - 1] if q > 1 else 0)); d = cur - cua
            a, e, b = np.mean(d > 0), np.mean(d == 0), np.mean(d < 0)
            if "x12" in mk: [add(f"{q}C 1x2", s, o, p) for s, o, p in zip((home, "Empate", away), mk["x12"], (a, e, b))]
            if "dnb" in mk: add(f"{q}C sin empate", home, mk["dnb"][0], a / (a + b)); add(f"{q}C sin empate", away, mk["dnb"][1], b / (a + b))
            for l1, o1, l2, o2 in mk.get("hc", []):
                wA, pA = float(np.mean(d + l1 > 0)), float(np.mean(d + l1 == 0)); wB, pB = float(np.mean(-d + l2 > 0)), float(np.mean(-d + l2 == 0))     # cuartos: puntos enteros, push real
                add(f"{q}C Handicap", f"{home} {l1:+g}", o1, wA + .5 * pA, pA); add(f"{q}C Handicap", f"{away} {l2:+g}", o2, wB + .5 * pB, pB)
        if P["X12"]:
            share = p_ml; pa, pb = p_ml - pt_reg * share, (1 - p_ml) - pt_reg * (1 - share); [add("1x2 reglamentario", s, o, p) for s, o, p in zip((home, "Empate", away), P["X12"], (pa, pt_reg, pb))]
        if P["OT"]: add("Prorroga", "Si", P["OT"][0], pt_reg); add("Prorroga", "No", P["OT"][1], 1 - pt_reg)
        if P["HTFT"]:
            sim_ml = np.mean(F[:, 0] > F[:, 1]) + .5 * np.mean(F[:, 0] == F[:, 1]); d1 = C[:, 2] - C[:, 3]
            for lab, o in P["HTFT"]:
                a_, b_ = [x.strip().upper() for x in lab.split("/")]; side = lambda x: 1 if x == home else -1 if x == away else 0
                if side(a_) and side(b_): add("MT/TC", lab, o, float(np.mean((np.sign(d1) == side(a_)) & (np.sign(F[:, 0] - F[:, 1]) == side(b_)))) * (p_ml / max(sim_ml, 1e-6) if side(b_) == 1 else (1 - p_ml) / max(1 - sim_ml, 1e-6)))
    import stake_kb as kb
    promo = kb.promo_ev_pts("nfl", "ml")           # 'NFL - Reembolso 3er Cuarto': +1.18 pts de EV en el ML SIMPLE (primera apuesta por partido, min $5, reembolso max $100). Medido en nflverse 2018-25.
    for r_ in rows:
        if r_["mercado"] == "ML" and promo: r_["EV_con_promo_pct"] = round(r_["EV_pct"] + 100 * promo, 1)
    rows.sort(key=lambda x: -x["EV_pct"]); info["lineas"] = rows; info["promo_vigente"] = {"nfl_3q_refund": promo, "nota": "aplica al ML simple prepartido; no a SGM ni multis"}
    info["nota"] = "Principales (ML/handicap/total): mezcla mercado-simulador calibrada. Derivados: simulador recentrado, error tipico 3-5 pp: un EV de +-5% en un derivado es RUIDO. Sin edge validado."
    return info


def analyze_text(text: str, n_q: int = 6000) -> dict:
    P = parse_board(text)
    if not P["teams"]: return {"status": "NO_TABLERO", "detalle": "no encontre Ganador/Handicap con los dos equipos"}
    return price(P, n_q)


if __name__ == "__main__":
    import json
    r = analyze_text(sys.stdin.read())
    if r.get("status") != "OK": print(r); sys.exit(1)
    print(r["partido"], r["linea_mercado"], "P(local gana)", r["p_ml_local"], r["qbs"])
    for x in r["lineas"]: print(f'{x["tipo"][:4]} {x["mercado"]:18} {x["seleccion"]:20} cuota {x["cuota"]:6.2f}  P {100*x["p"]:5.1f}%  justa {x["cuota_justa"]:6.2f}  EV {x["EV_pct"]:+6.1f}%')
