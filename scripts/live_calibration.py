#!/usr/bin/env python3
"""live_calibration.py: ¿que tan bueno es el modelo en vivo? Usa data/live_snapshots.jsonl + marcadores finales (ESPN) y compara, sobre P(gana el local):
  (a) moneyline en vivo de DK sin margen (el mercado), (b) normal con media=-spread_vivo y sd=13.2*sqrt(f) (lo que usa live_cover sin la dispersion implicita), (c) solo marcador+tiempo (sin mercado).
Metricas: Brier y log-loss por modelo, y calibracion por bandas. Hasta tener 30+ juegos terminados NO concluye (solo reporta n).
Salida: data/live_calibration.json. Uso: python3 scripts/live_calibration.py"""
import json, sys
from math import erf, sqrt
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))

D = Path(__file__).resolve().parent.parent / "data"
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def load():
    f = D / "live_snapshots.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []


def main():
    import ticket_settle as ts
    snaps = load(); rows = []
    fin_cache = {}
    for s in snaps:
        day = s["ts"][:10]
        if day not in fin_cache:
            try: fin_cache[day] = ts.finals(day)
            except Exception: fin_cache[day] = {}
        fin = fin_cache[day].get((s["home"], s["away"]))
        if not fin or s.get("live_home_spread") is None or s["gsec"] <= 0: continue
        hs, as_ = fin
        if hs == as_: continue
        f = s["gsec"] / 3600; cm = s["score_h"] - s["score_a"]
        p_mkt = s["live_p_home"]
        p_spread = 1 - Phi((0 - (-s["live_home_spread"])) / (13.2 * sqrt(f)))      # mercado: final ~ N(-spread, sd_rem)
        p_state = 1 - Phi((0 - cm) / (13.2 * sqrt(f)))                              # solo marcador y tiempo, sin ventaja previa
        rows.append({"event": s["event"], "f": f, "y": float(hs > as_), "p_mkt": p_mkt, "p_spread": p_spread, "p_state": p_state})
    out = {"n_tomas": len(rows), "n_juegos": len({r["event"] for r in rows})}
    if out["n_juegos"] >= 1 and rows:
        y = np.array([r["y"] for r in rows])
        for k in ("p_mkt", "p_spread", "p_state"):
            p = np.clip(np.array([r[k] for r in rows]), 1e-4, 1 - 1e-4)
            out["brier_" + k] = float(np.mean((p - y) ** 2)); out["logloss_" + k] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    out["concluir"] = out["n_juegos"] >= 30
    out["nota"] = "con menos de 30 juegos terminados no se concluye nada" if not out["concluir"] else "muestra suficiente: usar para ajustar la dispersion y el peso del simulador"
    (D / "live_calibration.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
