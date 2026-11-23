#!/usr/bin/env python3
"""
tennis_ticket.py — analiza tickets de tenis de Stake (ML, handicap de juegos, handicap de sets, total de juegos) con el motor de tenis de la app.

Ancla de mercado: si el ticket trae el ML del partido, se usa (cuota con ~5% de margen quitado) para fijar el nivel del partido (motor v2 anclado). Si no, el motor
corre sin ancla (legacy) y se marca: el modelo solo llega a PARIDAD con el mercado, no a edge (ver docs/LINE_REGRESSION.md y memoria de validacion de tenis).
Piernas del MISMO partido no son independientes; se marca la correlacion en vez de multiplicar a ciegas.
Limite: solo pre-partido (los handicaps en vivo dependen del marcador y no se modelan).
"""
from __future__ import annotations
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import ticket_parser as tp
import tennis_games_model as tg


def _name(s: str) -> str:
    s = (s or "").strip()
    return " ".join(reversed([x.strip() for x in s.split(",", 1)])) if "," in s else s


def is_tennis(tickets) -> bool:
    mk = ("Hándicap de Set", "Hándicap de juego", "Partidos totales", "Handicap de Set", "Handicap de juego")
    return any(g.get("market", "").startswith(mk) or "," in (g.get("first_listed") or "") for t in tickets for g in t["legs"])


def match_sim(A: str, B: str, anchor):
    """Simulacion cruda (40k partidos) del motor v2 para A vs B: devuelve (r, offset_total, base) o None. Todas las piernas del partido se evaluan sobre LOS MISMOS partidos simulados."""
    cap = {}
    orig = tg._tv.simulate_nb
    def wrap(*a, **k):
        r = orig(*a, **k); cap["r"] = r; return r
    tg._tv.simulate_nb = wrap
    try:
        base = tg.predict(A, B, target_match_prob_a=anchor)
    finally:
        tg._tv.simulate_nb = orig
    if base.get("error") or "r" not in cap:
        return None
    tour = (base.get("totals_calibration") or {}).get("tour") or "ATP"
    base["_tilt_w"] = tilt_weights(cap["r"], anchor if anchor is not None else 0.5, tour, 3, float((base.get("totals_calibration") or {}).get("offset_games", 0.0))) if anchor is not None else None
    return cap["r"], float((base.get("totals_calibration") or {}).get("offset_games", 0.0)), base


from tennis_tilt import tilt_weights


def wmean(mask, w):
    import numpy as np
    return float(np.mean(mask)) if w is None else float(np.sum(w * mask))


def leg_mask(r, off, who_is_a: bool, g: dict):
    """Vector booleano (n,) de si la pierna gana en cada partido simulado, o None si no se sabe modelar."""
    import numpy as np
    win, sets, m, tot = np.asarray(r["winner"]), np.asarray(r["sets"]), np.asarray(r["margin"]), np.asarray(r["total"]) + off
    k, mk, line = g["kind"], g.get("market", "").lower(), g["line"]
    if k == "ml":
        return (win == 0) if who_is_a else (win == 1)
    if k == "spread" and "juego" in mk:
        mm = m if who_is_a else -m
        return mm + line > 0
    if k == "spread" and "set" in mk:
        ds = (sets[:, 0] - sets[:, 1]) if who_is_a else (sets[:, 1] - sets[:, 0])
        return ds + line > 0
    if k == "total":
        return tot > line if g["team"] in ("más de", "mas de", "sobre", "over") else tot < line
    return None


def analyze_tickets(tickets: list[dict]) -> dict:
    out_t = []
    for t in tickets:
        by_match = {}
        for g in t["legs"]:
            key = tuple(sorted([_name(g.get("first_listed")), _name(g.get("second_listed"))]))
            by_match.setdefault(key, []).append(g)
        legs_out, p_prod, notes = [], 1.0, []
        p_joint = 1.0
        for (n1, n2), gs in by_match.items():
            # ancla: ML presente en el ticket
            anchor = None
            ml = next((x for x in gs if x["kind"] == "ml"), None)
            A, B = _name(gs[0].get("first_listed")), _name(gs[0].get("second_listed"))
            if ml:
                who = _name(ml["team"]); p_ml = (1 / ml["odds"]) / 1.043          # margen medido de Stake en ML de tenis ~4.3% (4.2-4.4%)
                anchor = p_ml if who == A else 1 - p_ml
            ms = match_sim(A, B, anchor)
            base = ms[2] if ms else tg.predict(A, B, target_match_prob_a=anchor)
            if ms:
                import numpy as np
                masks = [leg_mask(ms[0], ms[1], _name(g["team"]) == A if g["kind"] != "total" else True, g) for g in gs]
                pm_w = [None if m_ is None else wmean(m_, base.get("_tilt_w")) for m_ in masks]
                if all(m is not None for m in masks):
                    p_joint *= wmean(np.logical_and.reduce(masks), base.get("_tilt_w"))
                else:
                    p_joint = None
            else:
                p_joint = None
                pm_w = None
            if base.get("error"):
                for g in gs:
                    legs_out.append({"leg": f"{g['team']} {g.get('market','')} {g['line'] if g['line'] is not None else ''}", "partido": f"{A} vs {B}", "odds": g["odds"], "estado": "sin datos de saque para un jugador (no se estima)"})
                    p_prod = None
                continue
            for gi, g in enumerate(gs):
                who = _name(g["team"]); mk = g.get("market", ""); line = g["line"]
                if ms and pm_w is not None and pm_w[gi] is not None:
                    p = pm_w[gi]                                              # misma simulacion (con margen calibrado a tour-level) que la conjunta
                elif g["kind"] == "ml":
                    pa = list(base["match_prob"].values())[0] if isinstance(base["match_prob"], dict) else base["match_prob"]      # el primero es el jugador A
                    p = pa if who == A else 1 - pa
                elif g["kind"] == "spread" and "juego" in mk.lower():
                    r = tg.predict(A, B, handicap_a=(line if who == A else -line), target_match_prob_a=anchor)
                    pc = [v for k, v in r["game_handicap"].items() if k != "p_push"][0]
                    p = pc if who == A else 1 - pc
                elif g["kind"] == "spread" and "set" in mk.lower():
                    sh = base["set_handicap"]
                    if abs(line) == 1.5:
                        a_m, b_m = sh["a_minus_1_5_sets"], sh["b_minus_1_5_sets"]
                        if who == A:
                            p = a_m if line < 0 else 1 - b_m
                        else:
                            p = b_m if line < 0 else 1 - a_m
                    else:
                        p = None
                elif g["kind"] == "total":
                    r = tg.predict(A, B, games_line=line, target_match_prob_a=anchor)
                    p = r["games_total"]["p_over"] if g["team"] in ("más de", "mas de", "sobre", "over") else r["games_total"]["p_under"]
                else:
                    p = None
                legs_out.append({"leg": f"{g['team']} {mk} {'' if line is None else f'{line:+g}'}".strip(), "partido": f"{A} vs {B}", "odds": g["odds"], "p": None if p is None else round(p, 4),
                                 "cuota_justa": None if not p else round(1 / p, 2), "edge_pp": None if p is None else round(100 * (p - 1 / g["odds"]), 1), "ancla_ml": anchor is not None,
                                 "motor": base.get("engine")})
                p_prod = None if (p is None or p_prod is None) else p_prod * p
            if len(gs) > 1:
                notes.append(f"{A} vs {B}: {len(gs)} piernas del mismo partido; estan correlacionadas: la P conjunta sale de simular los MISMOS partidos (no del producto)")
        odds = 1.0
        for g in t["legs"]:
            odds *= g["odds"] or 1.0
        out_t.append({"stake": t.get("stake"), "cuota": round(odds, 2), "piernas": legs_out, "P_ticket_independiente": None if p_prod is None else round(p_prod, 4),
                      "P_ticket_conjunta": None if p_joint is None else round(p_joint, 4),
                      "EV_pct": None if p_joint is None else round(100 * (p_joint * odds - 1), 1),
                      "EV_pct_independiente": None if p_prod is None else round(100 * (p_prod * odds - 1), 1), "avisos": notes, "estado_real": t.get("estado"),
                      "cashout": (None if (t.get("cashout") is None or p_joint is None or not t.get("stake")) else
                                  {"oferta": t["cashout"], "valor_esperado_de_mantener": round(p_joint * odds * t["stake"], 2), "mantener_menos_cashout": round(p_joint * odds * t["stake"] - t["cashout"], 2)})})
    perfiles, vistos = [], set()
    for t in tickets:
        for g in t["legs"]:
            A, B = _name(g.get("first_listed")), _name(g.get("second_listed"))
            if A and B and (A, B) not in vistos and (B, A) not in vistos:
                vistos.add((A, B))
                try:
                    import tennis_profile as tpf
                    perfiles.append(tpf.profile(A, B))
                except Exception as e:
                    perfiles.append({"partido": f"{A} vs {B}", "faltan": [f"perfil no disponible: {e!r}"[:120]]})
    return {"status": "OK", "tickets": out_t, "perfiles": perfiles, "nota": "Sin ancla de mercado el modelo de tenis queda en paridad con el mercado, no en edge. Solo pre-partido."}


def analyze_text(text: str) -> dict:
    ts = tp.parse_many(text)
    return analyze_tickets(ts) if ts else {"status": "EMPTY"}
