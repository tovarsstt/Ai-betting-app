#!/usr/bin/env python3
"""cfb_board.py — hoja de precios justos de college football (FBS) para hoy y los proximos dias: spread/ML/total con cuota justa de cada linea alterna.
Margen simulado desde residuos empiricos de partidos con spread parecido (line_model_cfb.json, 5k partidos). Lineas: ESPN scoreboard. Cache 15 min."""
from __future__ import annotations
import datetime as dt, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cfb_ticket as ct
import portfolio_check as pc

_C: dict = {}


def board(days: int = 3, ttl: int = 900) -> dict:
    hit = _C.get(days)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    today = dt.date.today(); games = []
    for off in range(days):
        iso = (today + dt.timedelta(days=off)).isoformat()
        for e in ct.espn_events(iso):
            if e["state"] != "pre" or e["home_spread"] is None:
                continue
            hs = e["home_spread"]
            m = pc.margins_from_lines({"x": hs}, "cfb", 80000, seed=7)["x"]                 # margen del LOCAL
            rows = []
            for d in (-7, -5, -3.5, -3, -2.5, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2.5, 3, 3.5, 5, 7):
                h = hs + d                                                                       # handicap del local (negativo = da puntos)
                p = float(np.mean(m + h > 0)); q = float(np.mean(-m - h > 0))
                if p > 0.03 and q > 0.03:
                    rows.append({"local": f"{e['home']} {h:+g}", "p_local": round(p, 4), "cuota_justa_local": round(1 / p, 2), "visita": f"{e['away']} {-h:+g}", "p_visita": round(q, 4), "cuota_justa_visita": round(1 / q, 2), "es_linea_de_mercado": d == 0})
            pw = float(np.mean(m > 0))
            tot = None
            try:
                import line_model_service as lm
                M_ = lm._model("cfb"); t_ = e.get("total")
                if M_ and t_:
                    rt = lm._pool(M_["res_t"], M_["res_t_ou"], float(t_), 700); tt_ = float(t_) + rt
                    tot = [{"linea": L_, "p_over": round(lm._p(tt_ - L_), 4), "cuota_justa_over": round(1 / max(lm._p(tt_ - L_), 1e-6), 2), "p_under": round(lm._p(L_ - tt_), 4), "cuota_justa_under": round(1 / max(lm._p(L_ - tt_), 1e-6), 2)} for L_ in [float(t_) + d_ for d_ in (-7, -4, -3, -2, -1, 0, 1, 2, 3, 4, 7)]]
            except Exception:
                tot = None
            games.append({"fecha": iso, "totales": tot, "juego": f"{e['away']} @ {e['home']}", "mercado_local": hs, "total": e["total"], "ml": {"p_local": round(pw, 4), "cuota_justa_local": round(1 / pw, 2), "p_visita": round(1 - pw, 4), "cuota_justa_visita": round(1 / (1 - pw), 2)}, "spreads": rows})
    out = {"generado": time.strftime("%Y-%m-%d %H:%M:%S"), "n_juegos": len(games), "juegos": games, "nota": "Margen: residuos empiricos de partidos FBS con spread parecido; sin simulador drive-por-drive para college."}
    _C[days] = (time.time(), out)
    return out


if __name__ == "__main__":
    b = board(); print(b["n_juegos"], b["juegos"][0]["juego"] if b["juegos"] else None)
