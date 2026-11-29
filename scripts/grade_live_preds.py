#!/usr/bin/env python3
"""grade_live_preds.py — grade the pregame sim numbers logged in data/wf_2026_live.jsonl against the official result and closing line (nflverse pbp).

  python3 scripts/grade_live_preds.py

The log's own 'spread' field is NOT used: weeks 9 and 11 were typed with opposite sign conventions. Re-run before changing any engine weight.
First full grade (2026-11-29, 28 games): margin MAE sim 9.75 vs market 8.86; weeks 10-11 only: 10.12 vs 9.97, ATS 11-8 (n=19, parity, not an edge).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "wf_2026_live.jsonl"
PBP = Path.home() / ".cache" / "nflverse" / "pbp_2026.csv.gz"
MARGIN_SD = 13.2      # same spread -> win probability conversion as predictor_audit.py


def join(log: list[dict], games: pd.DataFrame) -> pd.DataFrame:
    """One row per logged prediction whose game has a final. line = home expected margin (nflverse spread_line: positive = home favoured)."""
    g = games.drop_duplicates("game_id").set_index("game_id")
    rows = []
    for r in log:
        if r["game_id"] not in g.index or pd.isna(g.loc[r["game_id"]].home_score):
            continue
        x = g.loc[r["game_id"]]
        rows.append({"id": r["game_id"], "week": r["week"], "margin": x.home_score - x.away_score, "total": x.home_score + x.away_score,
                     "line": x.spread_line, "total_line": x.total_line, "sim_margin": r["sim_margin"], "sim_total": r["sim_total"], "sim_p": r["sim_p_home"]})
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame) -> dict:
    won = (d.margin > 0).astype(float)
    logloss = lambda p: float(-np.mean(won * np.log(np.clip(p, 1e-9, 1)) + (1 - won) * np.log(np.clip(1 - p, 1e-9, 1))))

    def record(pick, real):           # wins-losses of taking the sim's side of a line; pushes dropped
        r = np.sign(pick) * np.sign(real)
        return int((r > 0).sum()), int((r < 0).sum())

    return {"n": len(d),
            "mae_sim": float(np.abs(d.margin - d.sim_margin).mean()), "mae_market": float(np.abs(d.margin - d.line).mean()),
            "logloss_sim": logloss(d.sim_p), "logloss_market": logloss(norm.cdf(d.line / MARGIN_SD)),
            "total_mae_sim": float(np.abs(d.total - d.sim_total).mean()), "total_mae_market": float(np.abs(d.total - d.total_line).mean()),
            "ats": record(d.sim_margin - d.line, d.margin - d.line), "ou": record(d.sim_total - d.total_line, d.total - d.total_line)}


def main() -> None:
    log = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    games = pd.read_csv(PBP, usecols=["game_id", "home_score", "away_score", "spread_line", "total_line"], low_memory=False)
    d = join(log, games)
    print(f"logged {len(log)} predictions, {len(d)} with a final")
    for label, part in [("all", d)] + [(f"week {w}", s) for w, s in d.groupby("week")]:
        s = summary(part)
        print(f"{label:8s} n={s['n']:2d} | margin MAE sim {s['mae_sim']:.2f} market {s['mae_market']:.2f} | logloss sim {s['logloss_sim']:.3f} market {s['logloss_market']:.3f}"
              f" | total MAE sim {s['total_mae_sim']:.2f} market {s['total_mae_market']:.2f} | ATS {s['ats'][0]}-{s['ats'][1]} | O/U {s['ou'][0]}-{s['ou'][1]}")


if __name__ == "__main__":
    main()
