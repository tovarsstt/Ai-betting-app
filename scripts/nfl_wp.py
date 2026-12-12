"""NFL live margin model: P(team's final margin + handicap > 0) from score, clock, pregame spread and the ball.

Replaces N(f*mu, 13.2*sqrt(f)) in nfl_live.analytic. Fit 2015-2022 (pre-play score, no leakage), tested 2023-26 (173k plays, 1,006 games):
  final margin ~ N(diff + k*f^c*mu + shift, a*f^b),  f = game fraction left
  a=14.392 b=0.323 (uncertainty falls much slower than sqrt(f): a late score or onside kick still happens)
  k=1.219 c=0.609 (the pregame edge fades more slowly than linearly)
  shift = ball_sign * (g0 + g1*(100 - yardline_100)/100) * f^h  (worth ~0.9 pts against at own 99 to ~3.9 pts at the opponent goal line, fading with f^0.016)
Holdout log-loss (old -> new -> nflfastR vegas_home_wp): all plays 0.489 -> 0.455 -> 0.448; 15 min left 0.403 -> 0.381 -> 0.373;
5 min 0.328 -> 0.274 -> 0.266; 2 min 0.363 -> 0.276 -> 0.250 (still behind nflfastR in the last 2 minutes).
docs/validacion_uefa_20261209.md ("NFL en vivo"). Timeouts not modelled; overtime not modelled (clock is the OT clock).
"""
from __future__ import annotations

from math import erf, sqrt

A, B, K, C, G0, G1, H = 14.392, 0.323, 1.219, 0.609, -0.865, 4.768, 0.016
_GAME = 3600.0


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def margin_sd(f: float) -> float:
    return A * f ** B


def cover_prob(cur_margin: float, gsec: float, mu_pre: float, handicap: float = 0.0, poss: int = 0,
               yardline_100: float | None = None) -> float:
    """cur_margin, mu_pre: from the team's side (mu_pre = expected pregame margin, + = favoured). poss: +1 team has the ball,
    -1 opponent has it, 0 unknown. yardline_100: yards the team WITH the ball needs to score (smaller = closer)."""
    if gsec <= 0:
        return float(cur_margin + handicap > 0)
    f = min(1.0, gsec / _GAME)
    yl = 70.0 if yardline_100 is None else float(yardline_100)
    shift = poss * (G0 + G1 * (100.0 - yl) / 100.0) * f ** H
    mean = cur_margin + K * f ** C * mu_pre + shift
    return 1.0 - _phi((-(mean + handicap)) / margin_sd(f))
