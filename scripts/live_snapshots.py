#!/usr/bin/env python3
"""live_snapshots.py: guarda, cada pocos minutos y SOLO mientras hay juegos NFL en curso, (marcador, periodo, reloj, spread/total/moneyline EN VIVO de DraftKings via ESPN core).
Objetivo: construir el dato que falta para CALIBRAR el modelo en vivo: P(cubrir | estado, linea en vivo) contra el resultado final, y medir CLV en vivo.
Salida: data/live_snapshots.jsonl (una linea por juego y toma). Uso: python3 scripts/live_snapshots.py   (LaunchAgent cada 5 min)"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import nfl_live as L, nfl_ticket as nt

OUT = Path(__file__).resolve().parent.parent / "data" / "live_snapshots.jsonl"


def main() -> int:
    st = L.states()
    live = [k for k, s in st.items() if s["state"] == "in"]
    if not live:
        return 0
    lines = nt.espn_lines(); n = 0
    with OUT.open("a") as f:
        for (h, a) in live:
            s = st[(h, a)]; ev = (lines.get((h, a)) or {}).get("event_id"); lm = L.live_market(ev)
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": ev, "home": h, "away": a, "score_h": s["score"][0], "score_a": s["score"][1], "gsec": s["gsec"], "period": s["period"],
                                "clock": s["clock"], "poss": s["poss"], "yl": s.get("yl"), "down": s.get("down"), "dist": s.get("dist"), "tos": s.get("tos"), "last_play": (s.get("last") or "")[:120], "espn_wp_home": s.get("espn_wp_home"), "live_home_spread": (lm or {}).get("home_spread"), "live_total": (lm or {}).get("total"), "live_p_home": (lm or {}).get("p_home_win")}) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    print(main(), "tomas")
