#!/usr/bin/env python3
"""
tennis_board.py — hoja de precios justos de UN partido de tenis a partir del ML de Stake: P y cuota justa de handicap de juegos, handicap de sets, total de juegos,
marcadores en sets y ganador del primer set. El nivel del partido se ancla al ML sin vig (devig por potencia); el motor v2 simula 40k partidos con incertidumbre de saque.
Limite: pre-partido. Sin ancla (sin ML) no se llama: el modelo solo llega a paridad con el mercado.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import tennis_ticket as tt


def devig_power(oa: float, ob: float) -> float:
    qa, qb = 1 / oa, 1 / ob
    lo, hi = 0.3, 3.0
    for _ in range(80):
        k = (lo + hi) / 2
        if qa ** k + qb ** k > 1:
            lo = k
        else:
            hi = k
    return qa ** k / (qa ** k + qb ** k)


def board(a: str, b: str, odds_a: float, odds_b: float) -> dict:
    p_anchor = devig_power(odds_a, odds_b)
    ms = tt.match_sim(a, b, p_anchor)
    if ms is None:
        return {"status": "NO_DATA", "nota": "sin datos de saque para uno de los jugadores (no se estima)"}
    r, off, base = ms
    win, sets, m, tot, s1w = (np.asarray(r[k]) for k in ("winner", "sets", "margin", "total", "s1w"))
    tot = tot + off
    w = base.get("_tilt_w")                                            # pesos que ajustan el margen a la distribucion empirica de partidos de tour
    P = lambda mask: tt.wmean(mask, w)
    fair = lambda p: round(1 / p, 2) if p > 0.003 else None
    ladder_g = []
    for h in (-9.5, -8.5, -7.5, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5):
        p = P(m + h > 0); ladder_g.append({"jugador": a if True else b, "handicap": h, "P": round(p, 4), "cuota_justa": fair(p)})
    ladder_g_b = [{"jugador": b, "handicap": -x["handicap"], "P": round(1 - x["P"], 4), "cuota_justa": fair(1 - x["P"])} for x in ladder_g]
    totals = []
    for L in (16.5, 17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5, 27.5):
        po = P(tot > L); totals.append({"linea": L, "P_over": round(po, 4), "cuota_justa_over": fair(po), "P_under": round(1 - po, 4), "cuota_justa_under": fair(1 - po)})
    sc = {}
    for (x, y), lab in (((2, 0), f"{a} 2-0"), ((2, 1), f"{a} 2-1"), ((1, 2), f"{b} 2-1"), ((0, 2), f"{b} 2-0")):
        p = P((sets[:, 0] == x) & (sets[:, 1] == y)); sc[lab] = {"P": round(p, 4), "cuota_justa": fair(p)}
    sh = {f"{a} -1.5 sets": P(sets[:, 0] - sets[:, 1] > 1.5), f"{a} +1.5 sets": P(sets[:, 0] - sets[:, 1] > -1.5), f"{b} -1.5 sets": P(sets[:, 1] - sets[:, 0] > 1.5), f"{b} +1.5 sets": P(sets[:, 1] - sets[:, 0] > -1.5)}
    cal = None
    try:
        import tennis_line_model as tlm
        tour = (base.get("totals_calibration") or {}).get("tour") or "ATP"
        fav_is_a = p_anchor >= 0.5
        tp = tlm.tennis_price(p_anchor if fav_is_a else 1 - p_anchor, tour=tour)
        mc = tp.get("ml_calibrado")
        if mc:
            cal = {"favorito": a if fav_is_a else b, "tour": tour, **mc}
    except Exception:
        cal = None
    return {"status": "OK", "a": a, "b": b, "margen_calibrado": w is not None, "ml_calibrado_favorito": cal, "p_ml_sin_vig_a": round(p_anchor, 4), "P_gana_a": round(P(win == 0), 4), "P_gana_b": round(P(win == 1), 4), "cuota_justa_ml": {a: fair(P(win == 0)), b: fair(P(win == 1))},
            "primer_set": {a: round(P(s1w == 0), 4), b: round(P(s1w == 1), 4)}, "games_esperados": round(float(tot.mean()), 2), "handicap_juegos": ladder_g + ladder_g_b,
            "handicap_sets": {k: {"P": round(v, 4), "cuota_justa": fair(v)} for k, v in sh.items()}, "marcador_en_sets": sc, "totales": totals, "motor": base.get("engine") + (" + margen calibrado a tour-level" if w is not None else ""),
            "nota": "Anclado al ML sin vig (potencia). Solo pre-partido. Entre tu cuota y la justa decide el EV."}


if __name__ == "__main__":
    import json
    print(json.dumps(board("Elina Svitolina", "Ann Li", 1.29, 3.6), indent=0)[:1500])
