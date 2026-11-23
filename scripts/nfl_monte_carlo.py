"""
nfl_monte_carlo.py — Monte Carlo NFL score simulation from real season stats.

Each trial draws a game MARGIN and TOTAL independently from Normal
distributions centered on real matchup-adjusted expectations, converts them
to a (home_score, away_score) pair, and repeats thousands of times. Every
trial's win/loss outcome is itself a Bernoulli draw at the derived
probability — win_prob() / cover_prob() / total_prob() below are exactly the
empirical hit-rate of that Bernoulli process across all trials, which is what
"how often does the home team win" IS, statistically: the mean of a large
number of independent Bernoulli(p) trials converges to p (law of large
numbers) — not a separate model bolted on for the name.

Inputs are real, measured numbers, not invented:
    ppg / pag       season points-for/against per game (all_ratings.json,
                    real 2026 games only — see train_all_sports.train_nfl)
    sigma_margin    13.5, the app's existing fitted NFL margin sigma (edge_api.SIGMA)
    sigma_total     measured directly from this season's completed games'
                    actual totals (see fetch_nfl_style.py sibling script or
                    the CLI here) — not a textbook constant

Stated assumption: margin and total are drawn independently. Real NFL games
have some correlation between the two (blowouts often run up the total), but
modelling that covariance needs play-level data this module doesn't use —
flagged here rather than silently assumed away.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from nfl_score_events import (
    DEFAULT_SHRINKAGE_PRIOR_GAMES,
    expected_points_per_td,
    matchup_rate,
    shrink_to_league_average,
    simulate_discrete_points,
)

DEFAULT_HOME_ADV_PTS = 1.5   # small, standard NFL home-field point edge
DEFAULT_SIGMA_MARGIN = 13.5  # edge_api.SIGMA["NFL"] — already fitted/in use
DEFAULT_N_SIMS = 20_000


def expected_scores(
    home_ppg: float, home_pag: float, away_ppg: float, away_pag: float,
    home_adv_pts: float = DEFAULT_HOME_ADV_PTS,
) -> tuple[float, float]:
    """Matchup-adjusted expected points: average "what I usually score" with
    "what my opponent usually allows" — the standard, simple matchup blend
    (mirrors mlb_game_model.py's matchup_lambdas in spirit, without baseball's
    multiplicative run-rate structure, which doesn't hold for NFL scoring)."""
    base_home = (home_ppg + away_pag) / 2.0
    base_away = (away_ppg + home_pag) / 2.0
    return base_home + home_adv_pts / 2.0, base_away - home_adv_pts / 2.0


def shrink_team_scoring(
    ppg: float, pag: float, n_games: int,
    league_avg_ppg: float, league_avg_pag: float,
    prior_games: float = DEFAULT_SHRINKAGE_PRIOR_GAMES,
) -> tuple[float, float]:
    """Pulls a team's own small-sample ppg/pag toward the league average by
    games played (same empirical-Bayes shrinkage nfl_score_events.py applies
    to the discrete engine's td/fg rates) — call this on both teams' inputs
    before expected_scores() so the continuous model isn't taking 2-3 real
    games at full face value either."""
    return (
        shrink_to_league_average(ppg, league_avg_ppg, n_games, prior_games),
        shrink_to_league_average(pag, league_avg_pag, n_games, prior_games),
    )


@dataclass(frozen=True)
class GameSimulation:
    home_scores: np.ndarray
    away_scores: np.ndarray
    n_sims: int


def simulate_game(
    expected_home: float, expected_away: float,
    sigma_margin: float = DEFAULT_SIGMA_MARGIN,
    sigma_total: float = 16.6,
    n_sims: int = DEFAULT_N_SIMS,
    seed: Optional[int] = None,
) -> GameSimulation:
    """Independent Normal draws for margin and total (see module docstring's
    stated assumption), converted to a score pair per trial. Scores floored
    at 0 — a Normal total can dip slightly negative in the tail, and a real
    NFL score can't."""
    rng = np.random.default_rng(seed)
    expected_margin = expected_home - expected_away
    expected_total = expected_home + expected_away
    margins = rng.normal(expected_margin, sigma_margin, n_sims)
    totals = np.clip(rng.normal(expected_total, sigma_total, n_sims), 0, None)
    home = np.clip(np.round((totals + margins) / 2.0), 0, None)
    away = np.clip(np.round((totals - margins) / 2.0), 0, None)
    return GameSimulation(home_scores=home, away_scores=away, n_sims=n_sims)


def simulate_game_discrete(
    home_score_rates: dict, home_allowed_rates: dict,
    away_score_rates: dict, away_allowed_rates: dict,
    home_adv_pts: float = DEFAULT_HOME_ADV_PTS,
    home_td_bump: Optional[float] = None,
    n_sims: int = DEFAULT_N_SIMS,
    seed: Optional[int] = None,
) -> GameSimulation:
    """The discrete-structure alternative to simulate_game(): each side's
    score is built from Poisson-drawn touchdown and field-goal COUNTS (real
    per-team rates, matchup-adjusted against the opponent's allowed rates —
    see nfl_score_events.py), each valued at its own measured XP/2-point
    expectation — not a continuous Normal fit to the final total.

    home_td_bump: home-field nudge added directly to the home side's
    matchup-blended TD rate. Previously a flat, independently-guessed 0.15 —
    now derived from the SAME home_adv_pts the continuous model uses (half
    of it, matching expected_scores()'s home-only split) converted into TD
    units via this team's own measured points-per-TD, so the two engines
    share one home-field parameter instead of two that can silently drift
    apart. Pass an explicit value to override the derivation (e.g. 0.0 in
    tests that need to isolate other effects).
    """
    rng_seed_home = None if seed is None else seed
    rng_seed_away = None if seed is None else seed + 1  # independent stream, not the same draws mirrored

    home_pts_per_td = expected_points_per_td(
        home_score_rates["xp_pct"], home_score_rates["two_pt_attempt_rate"], home_score_rates["two_pt_pct"])
    away_pts_per_td = expected_points_per_td(
        away_score_rates["xp_pct"], away_score_rates["two_pt_attempt_rate"], away_score_rates["two_pt_pct"])

    if home_td_bump is None:
        home_td_bump = (home_adv_pts / 2.0) / home_pts_per_td

    home_td_rate = matchup_rate(home_score_rates["td_per_game"], away_allowed_rates["td_allowed_per_game"]) + home_td_bump
    home_fg_rate = matchup_rate(home_score_rates["fg_per_game"], away_allowed_rates["fg_allowed_per_game"])
    away_td_rate = matchup_rate(away_score_rates["td_per_game"], home_allowed_rates["td_allowed_per_game"])
    away_fg_rate = matchup_rate(away_score_rates["fg_per_game"], home_allowed_rates["fg_allowed_per_game"])

    home = simulate_discrete_points(home_td_rate, home_fg_rate, home_pts_per_td,
                                     n_sims=n_sims, seed=rng_seed_home)
    away = simulate_discrete_points(away_td_rate, away_fg_rate, away_pts_per_td,
                                     n_sims=n_sims, seed=rng_seed_away)
    return GameSimulation(home_scores=home, away_scores=away, n_sims=n_sims)


def win_prob(sim: GameSimulation) -> dict:
    """(home, away, tie) — each the Bernoulli hit-rate across all trials."""
    home_wins = int(np.sum(sim.home_scores > sim.away_scores))
    away_wins = int(np.sum(sim.away_scores > sim.home_scores))
    ties = sim.n_sims - home_wins - away_wins
    return {
        "home": round(home_wins / sim.n_sims, 4),
        "away": round(away_wins / sim.n_sims, 4),
        "tie": round(ties / sim.n_sims, 4),
    }


def cover_prob(sim: GameSimulation, spread_home: float) -> dict:
    """spread_home follows American convention: negative = home favored.
    home covers when (home - away) + spread_home > 0."""
    margin = sim.home_scores - sim.away_scores
    home_cover = float(np.mean(margin + spread_home > 0))
    away_cover = float(np.mean(margin + spread_home < 0))
    return {"home": round(home_cover, 4), "away": round(away_cover, 4)}


def total_prob(sim: GameSimulation, line: float) -> dict:
    total = sim.home_scores + sim.away_scores
    over = float(np.mean(total > line))
    under = float(np.mean(total < line))
    return {"over": round(over, 4), "under": round(under, 4)}


def summary(sim: GameSimulation) -> dict:
    """Mean/median scores plus the single most-common simulated final score —
    the simulation's own answer to "what's THE score", not just probabilities."""
    pairs = list(zip(sim.home_scores.astype(int), sim.away_scores.astype(int)))
    most_common = max(set(pairs), key=pairs.count)
    return {
        "mean_home_score": round(float(np.mean(sim.home_scores)), 1),
        "mean_away_score": round(float(np.mean(sim.away_scores)), 1),
        "median_home_score": float(np.median(sim.home_scores)),
        "median_away_score": float(np.median(sim.away_scores)),
        "most_likely_score": {"home": int(most_common[0]), "away": int(most_common[1])},
    }
