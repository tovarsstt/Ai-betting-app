"""State-dependent in-play soccer model: goal rates change with red cards and with the score.

Measured on 2,166 matches (big-5 + UEFA 2024-26) with ESPN goal/red-card minutes vs market-anchored pre-match rates:
  * a team with FEWER men scores at 0.58x its normal rate, the team with MORE men at 1.67x (stable in both time halves)
  * trailing teams score 1.13x the tied-state rate, a team up 2+ scores 0.93x (up 1: 0.98x, noisy)
live_probs ignores both (independent Poisson). This module runs a minute-by-minute Markov chain on the remaining
goals with those rate multipliers. Red-card effect is applied once (sign of the red-card difference), not compounded.
"""
from __future__ import annotations

import numpy as np

import soccer_live as SL

STATE_MULT = {"lead2+": 0.931, "lead1": 0.978, "tied": 1.0, "trail1": 1.128, "trail2+": 1.130}
RED_MULT = (0.578, 1.671)  # (team with fewer men, team with more men)
KMAX = 8


def _cls(d: int) -> str:
    return "lead2+" if d >= 2 else "lead1" if d == 1 else "tied" if d == 0 else "trail1" if d == -1 else "trail2+"


def final_additional_goals(lam_home_full: float, lam_away_full: float, minute: float = 0, score_home: int = 0,
                           score_away: int = 0, reds_home: int = 0, reds_away: int = 0,
                           stoppage_min: int = SL.STOPPAGE_MIN, state_mult: dict | None = None,
                           red_mult: tuple[float, float] | None = None) -> np.ndarray:
    """P[a, b] = probability the home / away team score a / b MORE goals from `minute` to full time."""
    sm_ = STATE_MULT if state_mult is None else state_mult
    rm = RED_MULT if red_mult is None else red_mult
    red_h = rm[0] if reds_home > reds_away else rm[1] if reds_home < reds_away else 1.0
    red_a = rm[0] if reds_away > reds_home else rm[1] if reds_away < reds_home else 1.0
    n = KMAX + 1
    a_idx, b_idx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    d = (score_home - score_away) + a_idx - b_idx
    mult_h = np.vectorize(lambda x: sm_[_cls(int(x))])(d) * red_h
    mult_a = np.vectorize(lambda x: sm_[_cls(int(-x))])(d) * red_a
    P = np.zeros((n, n)); P[0, 0] = 1.0
    m = float(minute)
    left = SL.goals_frac_left(m, stoppage_min)
    while left > 1e-9:
        nxt = SL.goals_frac_left(m + 1.0, stoppage_min)
        frac = left - nxt
        ph = 1.0 - np.exp(-lam_home_full * frac * mult_h)
        pa = 1.0 - np.exp(-lam_away_full * frac * mult_a)
        stay = (1 - ph) * (1 - pa)
        new = P * stay
        new[1:, :] += (P * ph * (1 - pa))[:-1, :]
        new[-1, :] += (P * ph * (1 - pa))[-1, :]
        new[:, 1:] += (P * (1 - ph) * pa)[:, :-1]
        new[:, -1] += (P * (1 - ph) * pa)[:, -1]
        both = P * ph * pa
        new[1:, 1:] += both[:-1, :-1]
        new[-1, 1:] += both[-1, :-1]
        new[1:, -1] += both[:-1, -1]
        new[-1, -1] += both[-1, -1]
        P = new / new.sum()
        m, left = m + 1.0, nxt
    return P


def probs(lam_home_full: float, lam_away_full: float, minute: float = 0, score_home: int = 0, score_away: int = 0,
          reds_home: int = 0, reds_away: int = 0, stoppage_min: int = SL.STOPPAGE_MIN,
          state_mult: dict | None = None, red_mult: tuple[float, float] | None = None) -> dict[str, float]:
    """Full-time market probabilities (same keys as soccer_live.live_probs)."""
    P = final_additional_goals(lam_home_full, lam_away_full, minute, score_home, score_away, reds_home, reds_away,
                               stoppage_min, state_mult, red_mult)
    n = P.shape[0]
    gh = score_home + np.arange(n)[:, None]
    ga = score_away + np.arange(n)[None, :]
    diff, tot = gh - ga, gh + ga
    home, draw, away = float(P[diff > 0].sum()), float(P[diff == 0].sum()), float(P[diff < 0].sum())
    no_push = 1.0 - draw
    return {
        "home": home, "draw": draw, "away": away,
        "home_dnb": home / no_push if no_push > 0 else 0.0, "away_dnb": away / no_push if no_push > 0 else 0.0,
        "home_dc": home + draw, "away_dc": away + draw,
        "home_minus_1_5": float(P[diff >= 2].sum()), "away_minus_1_5": float(P[diff <= -2].sum()),
        "over_1_5": float(P[tot > 1.5].sum()), "over_2_5": float(P[tot > 2.5].sum()), "over_3_5": float(P[tot > 3.5].sum()),
        "under_2_5": float(P[tot <= 2.5].sum()), "under_3_5": float(P[tot <= 3.5].sum()),
        "btts": float(P[(gh >= 1) & (ga >= 1)].sum()),
        "exp_goals_remaining": float((P * ((gh - score_home) + (ga - score_away))).sum()),
        "minute": float(minute), "frac_left": SL.goals_frac_left(minute, stoppage_min),
    }


def fit_lambdas(ph: float, pa: float, line: float, po: float) -> tuple[float, float]:
    """Full-match (lh, la) whose state model reproduces the market home win, away win and P(over line) from kickoff."""
    from scipy.optimize import least_squares

    def f(v):
        P = final_additional_goals(v[0], v[1], 0)
        n = P.shape[0]
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        push = float(P[(i + j) == line].sum()) if float(line) == int(line) else 0.0
        return [float(P[i > j].sum()) - ph, float(P[i < j].sum()) - pa, float(P[(i + j) > line].sum()) + 0.5 * push - po]
    r = least_squares(f, [1.4, 1.1], bounds=([0.05, 0.05], [5.0, 5.0]), diff_step=1e-3, xtol=1e-10, ftol=1e-12)
    return float(r.x[0]), float(r.x[1])
