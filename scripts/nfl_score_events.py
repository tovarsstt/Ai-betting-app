"""
nfl_score_events.py — discrete TD/FG scoring structure for NFL games, real
per-team rates from play-by-play. Replaces nfl_monte_carlo's continuous
Normal-on-total-points approximation (an honest limitation flagged in its own
docstring) with what actually generates an NFL score: a count of touchdowns,
a count of field goals, each worth their own point value.

Real per-game measured rates (sportsdataverse.nfl.load_nfl_pbp, 2026 season,
33 games): ~2.5 TD/team/game, ~1.6 FG made/team/game, XP make rate 96.3%,
2-point attempted on 3.6% of TDs at 50% success — matches known real-NFL
scoring structure, not invented.

Each touchdown's AFTER-TD point value (1 via XP ~96% of the time, 2 via a
rare 2-point try ~48% overall expected value, occasionally 0 on a miss) is
collapsed to its measured EXPECTED value rather than re-simulated as its own
coin flip every trial — the make rate is high enough (avg ~0.93 extra points
per TD) that this barely changes the total's variance, and it keeps the
scoring-count Poisson draws (the actual "discrete structure" being modelled)
cleanly vectorizable. Stated here, not hidden.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

LEAGUE_AVG_SAFETY_RATE = 0.5 / 33 / 2   # 1 safety in 33 games, split between the two teams


def team_score_rates(plays: list[dict]) -> Optional[dict]:
    """Real per-game TD/FG/XP/2pt rates from one team's own OFFENSIVE rows
    (caller passes plays already filtered to posteam == this team). None on
    no scoring data — no invented league-average stand-in."""
    game_ids = {p["game_id"] for p in plays if p.get("game_id")}
    if not game_ids:
        return None
    n_games = len(game_ids)

    # Real nflverse/sportsdataverse pbp rows include non-play markers ("END
    # QUARTER", "END GAME") whose numeric flag columns are NaN, not 0 — and
    # bool(float('nan')) is True in Python, so a plain truthiness check
    # silently counts them as scores (confirmed on real 2026 BUF data: 7.0
    # TD/game measured vs. 5.0 real). `== 1` is NaN-safe (NaN == 1 is False).
    n_td = sum(1 for p in plays if p.get("touchdown") == 1)
    fg_attempts = [p for p in plays if p.get("field_goal_attempt") == 1]
    n_fg_made = sum(1 for p in fg_attempts if p.get("field_goal_result") == "made")
    xp_attempts = [p for p in plays if p.get("extra_point_attempt") == 1]
    n_xp_good = sum(1 for p in xp_attempts if p.get("extra_point_result") == "good")
    two_pt_attempts = [p for p in plays if p.get("two_point_attempt") == 1]
    n_two_pt_success = sum(1 for p in two_pt_attempts if p.get("two_point_conv_result") == "success")

    return {
        "games": n_games,
        "td_per_game": round(n_td / n_games, 3),
        "fg_per_game": round(n_fg_made / n_games, 3),
        "xp_pct": round(n_xp_good / len(xp_attempts), 3) if xp_attempts else 1.0,
        "two_pt_attempt_rate": round(len(two_pt_attempts) / n_td, 3) if n_td else 0.0,
        "two_pt_pct": round(n_two_pt_success / len(two_pt_attempts), 3) if two_pt_attempts else 0.0,
    }


def opponent_allowed_rates(plays: list[dict]) -> Optional[dict]:
    """Same shape as team_score_rates, but from plays this team DEFENDED
    (caller passes rows filtered to defteam == this team) — what it allows,
    keyed td_allowed_per_game / fg_allowed_per_game for the matchup blend."""
    rates = team_score_rates(plays)
    if rates is None:
        return None
    return {
        "games": rates["games"],
        "td_allowed_per_game": rates["td_per_game"],
        "fg_allowed_per_game": rates["fg_per_game"],
    }


def expected_points_per_td(xp_pct: float, two_pt_attempt_rate: float, two_pt_pct: float) -> float:
    """Measured expected value after a TD: usually an XP try (make rate
    xp_pct, worth 1), occasionally a 2-point try (worth 2 at two_pt_pct)."""
    xp_share = 1.0 - two_pt_attempt_rate
    return 6.0 + xp_share * xp_pct * 1.0 + two_pt_attempt_rate * two_pt_pct * 2.0


def matchup_rate(team_rate: float, opp_allowed_rate: float) -> float:
    """Same blend used throughout this session's NFL work: average what a
    team does with what its opponent allows."""
    return (team_rate + opp_allowed_rate) / 2.0


DEFAULT_SHRINKAGE_PRIOR_GAMES = 8.0   # stated assumption: ~half a season of prior weight


def shrink_to_league_average(
    team_value: float, league_avg: float, n_games: int,
    prior_games: float = DEFAULT_SHRINKAGE_PRIOR_GAMES,
) -> float:
    """Empirical-Bayes shrinkage of a small-sample team rate toward the
    league average, weighted by real games played. At n_games=0 this IS the
    league average; past prior_games the team's own measured rate dominates.

    Why this matters here: with only 2-3 real games per team this early in
    the season, td_per_game/fg_per_game (and ppg/pag) are noisy enough that
    the continuous and discrete engines can flip which side they favor from
    that noise alone, not from a real modeling disagreement — this is the
    root cause behind nfl_consensus.py's SPLIT verdicts on roughly half of a
    given week's slate (confirmed 2026-09-25)."""
    if n_games <= 0:
        return league_avg
    weight = n_games / (n_games + prior_games)
    return team_value * weight + league_avg * (1 - weight)


def shrink_score_rates(
    rates: dict, league_avg: dict,
    prior_games: float = DEFAULT_SHRINKAGE_PRIOR_GAMES,
) -> dict:
    """Copy of an offense/defense rate dict with its counting rates (any key
    also present in league_avg) shrunk toward the league average by the
    dict's own 'games' field. Non-counting fields (xp_pct, etc.) pass through
    unchanged."""
    n_games = rates.get("games", 0)
    shrunk = dict(rates)
    for key, avg in league_avg.items():
        if key in shrunk:
            shrunk[key] = round(shrink_to_league_average(shrunk[key], avg, n_games, prior_games), 3)
    return shrunk


def league_average_offense(all_teams: dict) -> dict:
    """Mean td_per_game/fg_per_game across every team with real offensive
    data — the shrinkage prior, recomputed from today's actual data rather
    than a fixed textbook constant."""
    tds = [t["offense"]["td_per_game"] for t in all_teams.values() if t.get("offense")]
    fgs = [t["offense"]["fg_per_game"] for t in all_teams.values() if t.get("offense")]
    return {"td_per_game": sum(tds) / len(tds), "fg_per_game": sum(fgs) / len(fgs)}


def league_average_defense(all_teams: dict) -> dict:
    """Same as league_average_offense, for td_allowed_per_game/fg_allowed_per_game."""
    tds = [t["defense"]["td_allowed_per_game"] for t in all_teams.values() if t.get("defense")]
    fgs = [t["defense"]["fg_allowed_per_game"] for t in all_teams.values() if t.get("defense")]
    return {"td_allowed_per_game": sum(tds) / len(tds), "fg_allowed_per_game": sum(fgs) / len(fgs)}


def simulate_discrete_points(
    td_rate: float, fg_rate: float, pts_per_td: float,
    pts_per_fg: float = 3.0, safety_rate: float = 0.0, pts_per_safety: float = 2.0,
    n_sims: int = 20_000, seed: Optional[int] = None,
) -> np.ndarray:
    """Poisson-count touchdowns and field goals per trial — the actual
    discrete scoring-event structure — then value each at its real per-score
    point worth. Vectorized: n_sims independent trials at once."""
    rng = np.random.default_rng(seed)
    n_td = rng.poisson(td_rate, n_sims)
    n_fg = rng.poisson(fg_rate, n_sims)
    n_safety = rng.poisson(safety_rate, n_sims) if safety_rate > 0 else np.zeros(n_sims, dtype=int)
    return n_td * pts_per_td + n_fg * pts_per_fg + n_safety * pts_per_safety
