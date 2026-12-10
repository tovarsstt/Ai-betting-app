"""NBA in-play model: P(home win / cover / over) from score, clock and the DraftKings close.

Fit on 1,405 finished games (ESPN summary: DK close + scoring timeline; 2025-26 + 2026-27 to date), 8 checkpoints per game.
Win: home margin ~ N(diff + k*f^c*(-spread), a*f^b), f = game fraction left.  a=21.264 b=0.5502 k=1.6236 c=0.912
  (early margin is less informative than a sqrt-law says: NBA comebacks are frequent; recent-era dispersion is ~14, not 11.8).
Holdout (2026-27, 342 games): log-loss 0.368 -> 0.338 (ESPN's own win probability 0.343); paired bootstrap delta +0.030, CI 0.012-0.052.
Total: final > line ~ N(cur + k*f*L + beta*(cur - elapsed_share*L), a*f^b) fitted on the last 40 min.  a=18.62 b=0.1959 beta=0.4424 k=0.9844
  (over/under gain only from the 3rd quarter on: log-loss 0.395 -> 0.377 at 2400 s, 0.329 -> 0.272 at 2820 s).
Overtime is inside the fit (a tie late is a coin flip plus ~24 extra points), not modelled separately. docs/validacion_uefa_20261209.md.
"""
from __future__ import annotations

from math import erf, sqrt

A, B, K, C = 21.264, 0.5502, 1.6236, 0.912
TA, TB, TBETA, TK = 22.0489, 0.2743, 0.809, 0.9877
PACE_CAP = 0.3  # pace term capped at 30% of the points still to come
MARGIN_SD_PREGAME = 14.0            # sd of (home margin + closing spread), 1,405 games 2025-27: 14.13 (2026-27 so far 13.67); old constant 11.5-11.8 was a 2008-18 fit
GAME = 2880.0
EPS = 0.001                          # a normal tail says 0.99996 for +10 with 1:00 left; real NBA comebacks are rarer than 1 in 1,000 but not zero


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _frac_left(elapsed: float) -> float:
    return max(0.0, 1.0 - elapsed / GAME)


def margin_sd(f: float) -> float:
    return MARGIN_SD_PREGAME if f >= 1.0 else min(A * f ** B, MARGIN_SD_PREGAME * 1.5) if f > 0 else 0.0


def cover_prob(diff: float, elapsed: float, spread_home: float, handicap: float = 0.0) -> float:
    """P(home margin at the end + handicap > 0). diff = home - away now; spread_home: closing home spread (-6 = home favoured by 6)."""
    f = _frac_left(elapsed)
    if f <= 0:
        return float(diff + handicap > 0)
    if f >= 1.0:                                     # pregame: plain normal around the closing spread
        return 1.0 - _phi(-(-spread_home + handicap) / MARGIN_SD_PREGAME)
    mean = diff + K * f ** C * (-spread_home)
    p = 1.0 - _phi(-(mean + handicap) / min(A * f ** B, MARGIN_SD_PREGAME * 1.6))
    return min(1.0 - EPS, max(EPS, p))


def win_prob(diff: float, elapsed: float, spread_home: float) -> float:
    return cover_prob(diff, elapsed, spread_home, 0.0)


def over_prob(cur_total: float, elapsed: float, line: float) -> float:
    """P(final total points > line) given the points so far and the closing total."""
    f = _frac_left(elapsed)
    if f <= 0:
        return float(cur_total > line)
    kk = 1.0 - (1.0 - TK) * (1.0 - f)
    pace = cur_total - (1.0 - f) * line
    cap = PACE_CAP * f * line
    adj = max(-cap, min(cap, TBETA * (1.0 - f) * pace))
    mean = cur_total + kk * f * line + adj
    return min(1.0 - EPS, max(EPS, 1.0 - _phi((line - mean) / (TA * max(f, 1e-3) ** TB))))
