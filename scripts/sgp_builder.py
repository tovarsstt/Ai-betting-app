#!/usr/bin/env python3
"""sgp_builder.py: busca combinaciones (SGP) de 2-3 piernas del MISMO partido con la mayor probabilidad conjunta REAL (misma simulacion = correlacion exacta) y las compara contra el precio.
Piernas: moneyline / handicap / total del tablero de Stake + props de jugador de Stake (probabilidades ancladas 90% al mercado, ver stake_props_ev.W_MODEL).
OJO con lo que significa cada numero:
  P_conjunta   = probabilidad de que se cumplan todas (simulacion conjunta, error MC ~0.5 pp)
  cuota_empate = 1/P_conjunta = cuota MINIMA que debe pagar Stake por el SGP para que no pierdas dinero a la larga (la cuota real del SGP la da Stake, con su propio ajuste de correlacion)
  EV_si_multiplica = EV si Stake pagara el producto de las cuotas individuales (casi nunca lo hace)
  sinergia     = P_conjunta / producto de P individuales (>1 = las piernas se ayudan)
Buscar el mejor de miles de combinaciones sobre-estima su valor (seleccion sobre ruido): se muestran con esa advertencia. Uso: python3 scripts/sgp_builder.py HOME AWAY tablero.txt props.txt"""
from __future__ import annotations
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import stake_board_ev as sb, stake_props_ev as sp, nfl_ticket as nt, nfl_sim_service as ns


def build(home: str, away: str, board_text: str, props_text: str, n_sim: int = 12000, max_legs: int = 3, min_p_leg: float = 0.50, top: int = 12, exclude: str | None = None, min_joint: tuple = (0.30, 0.18), sort: str = "EV") -> dict:
    P = sb.parse_board(board_text); props = sp.parse_props(props_text)
    res = sp.price(props, home, away, n_sim, return_arrays=True)
    if res.get("status") != "OK": return res
    M, T = res["_M"].astype(float), res["_T"].astype(float); n = len(M); rng = np.random.default_rng(5)
    ln = nt.espn_lines().get((home, away)) or {}; hs, total = ln.get("home_spread"), ln.get("total")
    pmf, p_ml, p_over, _ = sb.main_pmf(home, away, hs, total) if hs is not None else (None, None, None, None)
    legs = []   # (nombre, mask, cuota, grupo)
    if P["ML"] and p_ml is not None:
        Ma = sp.anchor(M, 0.0, p_ml, rng)                                    # margen anclado al P(gana) del mercado
        legs += [(f"{home} gana", Ma > 0, P["ML"][1], "ml"), (f"{away} gana", Ma < 0, P["ML"][3], "ml")]
        for l1, o1, l2, o2 in P["HC"]:
            if abs(l1) in (0.5,): continue
            pa = nt.cover_probs(pmf, True, l1)[0]; Mb = sp.anchor(M, -l1, pa, rng)        # P(gana) ESTRICTO: las mascaras usan > / <, el push (linea entera) no gana ni pierde
            legs += [(f"{home} {l1:+g}", Mb + l1 > 0, o1, "ml"), (f"{away} {l2:+g}", Mb + l1 < 0, o2, "ml")]
    if P["TOT"] and p_over is not None:
        for L, oo, _, ou in P["TOT"]:
            Ta = sp.anchor(T, L, p_over(L) - 0.5 * p_over.push(L), rng); legs += [(f"Over {L:g}", Ta > L, oo, "tot"), (f"Under {L:g}", Ta < L, ou, "tot")]
    for r in res["filas"]:
        if r.get("estado") != "ok": continue
        x = res["_arrays"].get((r["jugador"], r["mercado"], r["linea"]))
        if x is None: continue
        legs += [(f'{r["jugador"]} {r["mercado"]} Over {r["linea"]:g}', x > r["linea"], r["cuota_over"], "prop:" + r["jugador"]), (f'{r["jugador"]} {r["mercado"]} Under {r["linea"]:g}', x < r["linea"], r["cuota_under"], "prop:" + r["jugador"])]
    legs = [(nm, np.asarray(m)[:n], o, g) for nm, m, o, g in legs if len(m) >= n and 0.0 < np.asarray(m).mean()]
    import re as _re
    pool = [l for l in legs if l[1].mean() >= min_p_leg and not (exclude and _re.search(exclude, l[0]))]
    out = []
    for k in range(2, max_legs + 1):
        for c in itertools.combinations(range(len(pool)), k):
            gs = [pool[i][3] for i in c]
            if len(set(gs)) < len(gs) and any(g.startswith("prop:") and gs.count(g) > 1 for g in gs): continue              # no dos mercados del mismo jugador
            if sum(g in ("ml",) for g in gs) > 1 or sum(g == "tot" for g in gs) > 1: continue
            m = np.logical_and.reduce([pool[i][1] for i in c]); pj = float(m.mean())
            if pj < (min_joint[0] if k == 2 else min_joint[1]): continue
            odds = float(np.prod([pool[i][2] for i in c])); pind = float(np.prod([pool[i][1].mean() for i in c]))
            out.append({"piernas": [pool[i][0] for i in c], "P_conjunta": round(pj, 4), "cuota_empate": round(1 / pj, 2), "producto_cuotas": round(odds, 2), "EV_si_multiplica_pct": round(100 * (pj * odds - 1), 1), "sinergia": round(pj / pind, 3),
                        "P_por_pierna": [round(float(pool[i][1].mean()), 3) for i in c]})
    out.sort(key=(lambda r: -r["EV_si_multiplica_pct"]) if sort == "EV" else (lambda r: -r["sinergia"] * r["P_conjunta"]))
    return {"status": "OK", "partido": f"{away} @ {home}", "n_piernas_candidatas": len(pool), "n_combos": len(out), "top": out[:top], "mas_probables": sorted(out, key=lambda r: -r["P_conjunta"])[:6],
            "aviso": "El mejor de miles de combos sobre-estima su valor. La cuota real del SGP la fija Stake (con correlacion): compara con cuota_empate."}


if __name__ == "__main__":
    import json
    home, away = sys.argv[1], sys.argv[2]; r = build(home, away, open(sys.argv[3]).read(), open(sys.argv[4]).read())
    print(json.dumps(r, ensure_ascii=False, indent=1)[:6000])
