"""
cfb_talent_adjust.py — the one genuinely CFB-specific piece missing from a
straight NFL-model port.

NFL has 32 teams under a hard salary cap and draft-parity system — this
season's points-for/against are already a fair strength signal, no talent
correction needed. CFB has ~130 FBS teams with a real, permanent talent
gradient (blue-blood recruiting vs. a Group-of-5 or FCS opponent), which is
exactly why weeks like this one are full of 40+ point spreads: a few real
games of scoring rate against mismatched schedules is noisy in a way NFL's
isn't. This blends the observed matchup rate with recruiting-talent
percentile so a small sample against a weak or strong schedule doesn't get
taken at face value.

TALENT_SCALE is a stated, conservative assumption (not fitted from a
backtest, which needs more graded CFB games than exist in this data yet) —
flagged here rather than silently presented as measured, same discipline as
DEFAULT_HOME_ADV_PTS in nfl_monte_carlo.py.
"""
from __future__ import annotations

import math
from typing import Optional

TALENT_SCALE = 0.15   # stated assumption: a 1-std-dev talent edge nudges the
                       # matchup rate by 15% — conservative, not fitted

DEFAULT_THIN_SAMPLE_PRIOR_GAMES = 6.0


def talent_percentiles(talent_composites: dict[str, float]) -> dict[str, float]:
    """Z-score each team's talent_composite against the real field it was
    measured in — a raw composite number means nothing without the
    distribution it came from."""
    values = list(talent_composites.values())
    if len(values) < 2:
        return {team: 0.0 for team in talent_composites}
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = variance ** 0.5
    if std == 0:
        return {team: 0.0 for team in talent_composites}
    return {team: (v - mean) / std for team, v in talent_composites.items()}


def talent_adjusted_rate(
    matchup_rate: float,
    own_talent_z: Optional[float],
    opp_talent_z: Optional[float],
    scale: float = TALENT_SCALE,
) -> float:
    """Scale a matchup-blended scoring rate by the real recruiting-talent gap
    between the two teams. None on either side means no correction — a
    missing talent number is not evidence of anything, so it's a no-op, not
    a guess.

    Exponential, not linear (was `max(0, 1 + scale*gap)` until 2026-09-25):
    at small gaps exp(scale*gap) ~= 1 + scale*gap (first-order Taylor), so
    validated matchups (e.g. Georgia z=2.60 vs Oklahoma z=1.85, gap=0.75)
    barely move. At large gaps the exponential grows the correction instead
    of capping it linearly, and it can never go negative on its own — no
    floor needed. This alone does not fix the worst mismatches (see
    shrink_toward_talent_prior below for why those are a different, sample-
    size problem, not a scale problem)."""
    if own_talent_z is None or opp_talent_z is None:
        return matchup_rate
    talent_gap = own_talent_z - opp_talent_z
    factor = math.exp(scale * talent_gap)
    return matchup_rate * factor


def fit_talent_regression(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """OLS fit of value ~ intercept + slope*talent_z over real (talent_z,
    value) pairs — e.g. every team's (talent_z, td_per_game). Refit from
    today's actual ratings, not a hardcoded constant. Returns (intercept,
    slope); slope=0.0 (intercept = plain mean) when there's fewer than 2
    points or the talent_z values don't vary."""
    if not pairs:
        return 0.0, 0.0
    n = len(pairs)
    mean_z = sum(p[0] for p in pairs) / n
    mean_y = sum(p[1] for p in pairs) / n
    if n < 2:
        return mean_y, 0.0
    var_z = sum((p[0] - mean_z) ** 2 for p in pairs) / n
    if var_z == 0:
        return mean_y, 0.0
    cov = sum((p[0] - mean_z) * (p[1] - mean_y) for p in pairs) / n
    slope = cov / var_z
    intercept = mean_y - slope * mean_z
    return intercept, slope


DEFAULT_MIN_RELIABLE_GAMES = 2   # this early in a season most FBS teams already
                                  # sit at 2-4 real games (the actual data ceiling
                                  # right now) — a smooth Bayesian weight formula
                                  # would keep shrinking those forever since they
                                  # never clear a games-vs-prior_games threshold;
                                  # a hard gate instead only touches genuinely
                                  # thin samples (confirmed 2026-09-25: 77 of 228
                                  # CFB teams have exactly 1 tracked game, usually
                                  # an FCS/small-school data-coverage gap, vs. 134
                                  # with 3-4, this week's normal full sample)


def shrink_toward_talent_prior(
    team_value: float, talent_z: Optional[float], n_games: int,
    intercept: float, slope: float,
    prior_games: float = DEFAULT_THIN_SAMPLE_PRIOR_GAMES,
    min_reliable_games: int = DEFAULT_MIN_RELIABLE_GAMES,
) -> float:
    """Empirical-Bayes shrinkage of a small-sample rate toward a
    talent-CONDITIONED prior (from fit_talent_regression) instead of one flat
    league-wide average. A team at or above min_reliable_games keeps its own
    measured value untouched — this is a genuinely short season already, and
    a team's own 2-4 real games is a better signal than a talent regression
    that can't see this year's form (see the Indiana Hoosiers case: they're
    outperforming their recruiting-talent number this year, and shrinking
    their own real rate toward that stale prior would erase the exact signal
    that makes them a real favorite).

    Why not the flat average (nfl_score_events.shrink_to_league_average)?
    Tried it first — it wrecked real matchups (Georgia's real-market-matching
    81% win prob collapsed to 67%) because CFB's ~130-team talent spread
    means the "average" team isn't a sane prior for either a blue-blood or a
    bottom-tier team. Conditioning the prior on the team's own talent_z fixes
    that: a good team's prior is already "good", not "average".

    Real, honest limit this does NOT fix (confirmed 2026-09-25): an
    FBS-vs-FCS blowout like Rutgers (-40.5) vs Howard, where Howard has only
    1 real tracked game. The regression is fit almost entirely on FBS teams,
    so applying it to an FCS team is itself an extrapolation — the market's
    ~55%-to-cover-a-40.5-line price reflects a structural FBS-depth effect
    (bench players, scholarship counts) that recruiting-talent percentile
    doesn't capture at all. That needs a dedicated FBS-vs-FCS signal this
    data source doesn't provide — not shipped here, flagged instead."""
    if talent_z is None or n_games >= min_reliable_games:
        return team_value
    prior = max(0.0, intercept + slope * talent_z)
    if n_games <= 0:
        return prior
    weight = n_games / (n_games + prior_games)
    return team_value * weight + prior * (1 - weight)
