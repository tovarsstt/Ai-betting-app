#!/usr/bin/env python3
"""props_timesfm.py — second-opinion forecast of a player's next-game yards with Google's TimesFM (zero-shot, google-research/timesfm v1, 200M).

Walk-forward 2026 weeks 7-9 (same player-games): averaging this with the calibrated sim median lowered MAE for pass yds (58.6 -> 57.9) and
rec yds (25.5 -> 25.0); rush yds no gain (27.5 -> 27.6). Small, so it is a second opinion, not part of the default pipeline.
Needs its own venv (TimesFM 2.5 gives NaN with torch 2.2, the last torch for Intel Macs):
  ~/.venvs/timesfm1/bin/python scripts/props_timesfm.py "J.Allen:passY" "J.Cook:rushY" "K.Shakir:recY"
"""
import sys, json
import numpy as np, pandas as pd
STATS = {"passY": ("passer_player_name", lambda t: t[t.complete_pass == 1]), "rushY": ("rusher_player_name", lambda t: t[t.play_type == "run"]),
         "recY": ("receiver_player_name", lambda t: t[t.complete_pass == 1])}
def series(d, player, stat):
    who, f = STATS[stat]; t = f(d); t = t[t[who] == player]
    return t.groupby(["game_date", "game_id"]).yards_gained.sum().sort_index().values.astype(np.float32)
def main(args):
    import timesfm
    cols = ["game_id", "season_type", "game_date", "play_type", "complete_pass", "yards_gained", "passer_player_name", "rusher_player_name", "receiver_player_name"]
    d = pd.concat([pd.read_csv(f"/tmp/kg/nflverse/pbp_{y}.csv.gz", usecols=cols, low_memory=False, compression="gzip") for y in (2024, 2025, 2026)]); d = d[d.season_type == "REG"]
    asks = [a.split(":") for a in args]; ctx = [series(d, p, s) for p, s in asks]
    m = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=32, horizon_len=128, context_len=512),
                        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    ok = [i for i, c in enumerate(ctx) if len(c) >= 6]
    p, q = m.forecast([ctx[i] for i in ok], freq=[0] * len(ok))
    out = {}
    for j, i in enumerate(ok): out[f"{asks[i][0]} {asks[i][1]}"] = {"forecast": round(float(p[j, 0]), 1), "p10": round(float(q[j, 0, 1]), 1), "p90": round(float(q[j, 0, 9]), 1), "games": int(len(ctx[i]))}
    for i in set(range(len(asks))) - set(ok): out[f"{asks[i][0]} {asks[i][1]}"] = {"error": "fewer than 6 games since 2024"}
    print(json.dumps(out, indent=1))
if __name__ == "__main__":
    main(sys.argv[1:])
