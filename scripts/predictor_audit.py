#!/usr/bin/env python3
"""predictor_audit.py — does the sim (or any blend) predict better than the closing line? Re-run this before changing any weight.

Data: data/wf_2024|2025.jsonl (388 games: sim margin/total + close + result; copied into data/ from the peaceful-chaplygin worktree on 2026-11-22 so the audit does not depend on a worktree) and nflverse pbp 2023-26 (967 REG games: spread_line, total_line, result).
Findings 2026-11-22 (walk-forward, train one season -> test the other):
  - margin logloss: market .605/.552, market+sim .619/.538, sim alone .648/.626; pooled margin ~ 1.30*market - 0.03*sim (the sim adds nothing).
  - alt-line Brier (9 lines around the spread, 388 games): market-normal 1.6705, sim shape centred on market 1.6677 (same), sim raw 1.8583, sim 30% centre 1.7053 (worse).
  - empirical residual (key numbers) vs normal: no out-of-sample gain (0.1917 vs 0.1926; 0.1880 vs 0.1876).
  - totals: close +1.05 pts under the real total on average (4 seasons, 2.5 SE); sim bias +3.3 (tilted to 0 now).
  - 2026 home teams: -1.6 pts vs the spread (SE 1.0), home win 49.0% (n=143) — shrunk estimate ~ -0.1: the market is right within noise.
  - Stake prices: your legs paid -6.9% EV vs consensus on average (n=4 CLV legs); handicaps ~7.9% margin vs ML ~4.3%.
Conclusion: centre = the market; sim = shape, correlations, lineup/weather deltas. A sim-vs-market gap >= 6 pts has been the sim's error 68% of the time.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
WF_FILES = ("wf_2024", "wf_2025")
# data/ is the home of the 388-game files; the old worktree path stays as a fallback so an older checkout keeps working
WF_DIRS = (ROOT / "data", ROOT / ".claude" / "worktrees" / "peaceful-chaplygin-25815c" / "data")


def wf_dir(dirs=WF_DIRS) -> Path:
    for d in dirs:
        if all((d / f"{f}.jsonl").exists() for f in WF_FILES):
            return d
    raise FileNotFoundError(f"missing {', '.join(f + '.jsonl' for f in WF_FILES)} in: " + ", ".join(str(d) for d in dirs))


def walk_forward(wf: Path | None = None):
    wf = wf or wf_dir()
    rows = [json.loads(l) for f in WF_FILES for l in open(wf / f"{f}.jsonl") if l.strip()]
    d = pd.DataFrame(rows).dropna(subset=["spread", "margin_real", "sim_margin"]); d["mkt"] = d.spread.astype(float)
    out = []
    for tr_s, te_s in ((2024, 2025), (2025, 2024)):
        tr, te = d[d.season == tr_s], d[d.season == te_s]
        for name, cols in (("mercado", None), ("mercado+sim", ["mkt", "sim_margin"]), ("sim sola", ["sim_margin"])):
            if cols is None: p, sd = te.mkt.values, 13.2
            else:
                X = np.c_[np.ones(len(tr)), tr[cols].values]; b = np.linalg.lstsq(X, tr.margin_real.values, rcond=None)[0]
                sd = np.sqrt(((tr.margin_real - X @ b) ** 2).mean()); p = np.c_[np.ones(len(te)), te[cols].values] @ b
            ph = norm.cdf(p / sd); w = (te.margin_real.values > 0).astype(float)
            out.append({"train": tr_s, "test": te_s, "modelo": name, "logloss": float(-np.mean(w * np.log(ph) + (1 - w) * np.log(1 - ph))), "mae": float(np.abs(te.margin_real.values - p).mean())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(walk_forward().round(4).to_string(index=False))
