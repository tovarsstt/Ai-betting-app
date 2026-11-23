#!/usr/bin/env python3
"""ref_study.py: ¿el arbitro (referee del crew) predice castigos por juego y/o el residuo del total? Walk-forward (media encogida con juegos PREVIOS del arbitro) 2019-2025.
Datos: data/nflverse/officials.csv (posicion Referee) + pbp (castigos aceptados) + schedules (total_line, result). Salida: data/ref_effects.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"; NV = Path("/tmp/kg/nflverse")


def main():
    of = pd.read_csv(D / "nflverse" / "officials.csv"); of = of[of.position == "Referee"][["game_id", "official_name"]]
    fr = []
    for y in range(2019, 2026):
        d = pd.read_csv(NV / f"pbp_{y}.csv.gz", low_memory=False, usecols=["old_game_id", "game_id", "season", "season_type", "penalty", "penalty_yards", "week", "home_score", "away_score", "total_line"])
        fr.append(d[d.season_type == "REG"])
    d = pd.concat(fr, ignore_index=True); d["old_game_id"] = d.old_game_id.astype("int64")
    g = d.groupby("old_game_id").agg(pen=("penalty", "sum"), yds=("penalty_yards", "sum"), season=("season", "first"), week=("week", "first"), hs=("home_score", "max"), as_=("away_score", "max"), tl=("total_line", "first")).reset_index()
    g = g.merge(of.rename(columns={"game_id": "old_game_id"}), on="old_game_id", how="inner").sort_values(["season", "week"]).reset_index(drop=True)
    g["tot_res"] = g.hs + g.as_ - g.tl
    # walk-forward: media previa del arbitro, encogida hacia la media liga previa con k juegos
    out = {"n_juegos": int(len(g)), "n_arbitros": int(g.official_name.nunique())}
    for tgt in ("pen", "yds", "tot_res"):
        best = {}
        for k in (10, 20, 40, 80):
            pred, act = [], []
            hist = {}; allv = []
            for r in g.itertuples():
                v = getattr(r, tgt)
                if np.isnan(v): continue
                h = hist.get(r.official_name, []); mu = np.mean(allv) if allv else 0.0
                if len(allv) > 200:
                    est = (np.sum(h) + k * mu) / (len(h) + k); pred.append(est - mu); act.append(v - mu)
                hist.setdefault(r.official_name, []).append(v); allv.append(v)
            c = float(np.corrcoef(pred, act)[0, 1]); b = float(np.polyfit(pred, act, 1)[0]); best[k] = {"corr": round(c, 3), "pendiente": round(b, 2), "n": len(pred)}
        out[tgt] = best
    # error estandar de la correlacion ~ 1/sqrt(n)
    out["nota"] = "corr significativa si > ~2/sqrt(n) (~0.05 con n~1800)"
    (D / "ref_effects.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
