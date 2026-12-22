"""Total-anchored soccer goal rates.

solve_lambdas_from_1x2 fits only home/away-win, and the 1X2 barely identifies the goal total: on 6,166 big-5 matches it
put Over 2.5 at 45.0% where Pinnacle's own totals said 52.2% and 53.0% happened. Every totals/BTTS price built from it
was biased (fake +13% Unders that realised -5% ROI). Fix = also match P(over line):
  * a real devigged totals price when the feed has one  (source "market_total")
  * else an estimate from the 1X2 alone (holdout seasons 2025-26: RMSE 0.040 vs sd 0.104)  (source "estimated_from_1x2")
"""
from __future__ import annotations

import json
from pathlib import Path

import soccer_markets as sm

_CAL = Path(__file__).parent.parent / "data" / "soccer_total_from_1x2.json"


def estimate_over25(ph: float, pd_: float, pa: float) -> float:
    """P(over 2.5) from devigged 1X2 alone (OLS on Pinnacle closing, features |ph-pa|, pd, max(ph,pa))."""
    try:
        b = json.loads(_CAL.read_text())["beta"]
    except Exception:
        b = [0.8655, -1.0764, -2.6371, 1.2131]
    p = b[0] + b[1] * abs(ph - pa) + b[2] * pd_ + b[3] * max(ph, pa)
    return min(0.85, max(0.2, p))


def fit_anchored(ph: float, pa: float, line: float, po: float, rho: float = sm.ANCHORED_RHO, live: bool = False):
    """(lh, la) whose matrix reproduces home-win, away-win AND P(over line): Dixon-Coles(rho), or the live model's kickoff matrix if live."""
    from scipy.optimize import least_squares

    def f(v):
        m = sm.live_score_matrix(v[0], v[1]) if live else sm.score_matrix(v[0], v[1], rho=rho)
        N = len(m)
        h = sum(m[i][j] for i in range(N) for j in range(N) if i > j)
        a = sum(m[i][j] for i in range(N) for j in range(N) if i < j)
        o = sum(m[i][j] for i in range(N) for j in range(N) if i + j > line)
        return [h - ph, a - pa, o - po]
    r = least_squares(f, [1.4, 1.1], bounds=([0.05, 0.05], [5.0, 5.0]))
    return float(r.x[0]), float(r.x[1])


def lambdas(dv: dict, line: float | None = None, p_over: float | None = None, live: bool = False):
    """-> (lh, la, source). dv = devigged {'home','draw','away'}. live: anchor on the live model's kickoff matrix (sm.live_score_matrix)."""
    try:
        if line is not None and p_over is not None:
            return (*fit_anchored(dv["home"], dv["away"], line, p_over, live=live), "market_total")
        return (*fit_anchored(dv["home"], dv["away"], 2.5, estimate_over25(dv["home"], dv["draw"], dv["away"]), live=live), "estimated_from_1x2")
    except Exception:                                  # scipy missing / no convergence: the old (biased) fit, labelled
        lh, la, _ = sm.solve_lambdas_from_1x2(dv["home"], dv["draw"], dv["away"])
        return lh, la, "1x2_only_biased"
