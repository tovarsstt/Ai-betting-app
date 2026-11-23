#!/usr/bin/env python3
"""nfl_live_slate.py — todo el slate NFL ahora: juegos en vivo (continuando desde marcador/reloj reales), finales y pendientes (mercado 85% + sim 15%)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import nfl_live as L, nfl_ticket as nt, nfl_board as nb
from concurrent.futures import ProcessPoolExecutor


def main():
    st = L.states(); lines = nt.espn_lines()
    live = [(h, a) for (h, a), s in st.items() if s["state"] == "in"]
    jobs = [(h, a, 5000, L.sim_start(st[(h, a)])) for h, a in live]
    with ProcessPoolExecutor(6) as ex:
        res = {(h, a): r for h, a, r in ex.map(L._sim, jobs)}
    print("EN VIVO:")
    for (h, a) in live:
        s = st[(h, a)]; M, T = res[(h, a)]; sp = lines.get((h, a), {}).get("home_spread")
        print(f"  {a} {s['score'][1]} @ {h} {s['score'][0]} [{s['detail']}] -> P({h} gana) {np.mean(M > 0)*100:.0f}% | final esperado: {h} por {M.mean():+.1f}, total {T.mean():.0f} | mercado pregame {h} {sp}")
    for (h, a), s in st.items():
        if s["state"] == "post":
            print(f"  FINAL {a} {s['score'][1]} @ {h} {s['score'][0]}")
    B = nb.board(True, 3000)
    print("\nPENDIENTES (85% mercado + 15% simulador):")
    for g in B["juegos"]:
        a, h = g["juego"].split(" @ ")
        if (h, a) in live:
            continue
        sm = g.get("sim") or {}
        print(f"  {g['juego']}: mercado {h} {g['mercado_local']:+g} total {g['total']} | cuota justa ML {h} {g['ml']['cuota_justa_local']} / {a} {g['ml']['cuota_justa_visita']} | sim margen {sm.get('margen_medio_local')} total {sm.get('total_medio')} QBs {sm.get('qbs')}")


if __name__ == "__main__":
    main()
