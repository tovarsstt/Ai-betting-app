"""
nfl_consensus.py — one verdict from every real NFL signal built this session.

Not separate "agent" processes — that's theater when the underlying data is
the same either way. This runs each real, tested module (nfl_style, discrete
score events, the fixed margin model, injuries) against one matchup and
synthesizes them into a single consensus read: where the modules agree, that
agreement IS the confidence; where they disagree, that disagreement is
reported, not hidden.
"""
from __future__ import annotations

from typing import Optional

from nfl_monte_carlo import expected_scores, shrink_team_scoring, simulate_game, simulate_game_discrete, summary, win_prob
from nfl_score_events import DEFAULT_SHRINKAGE_PRIOR_GAMES, shrink_score_rates


def style_mismatches(home_style: dict, away_style: dict, home: str, away: str) -> list[str]:
    """Real, counted offense-vs-defense clashes worth a human's attention —
    not narrative, each line cites the actual numbers."""
    notes = []
    h_off, a_def = home_style.get("offense"), away_style.get("defense")
    a_off, h_def = away_style.get("offense"), home_style.get("defense")

    if h_off and a_def and h_off["pass_rate"] >= 0.55 and a_def["epa_allowed_per_play"] > 0.05:
        notes.append(f"{home} throws often ({h_off['pass_rate']:.0%} pass rate) against a "
                     f"{away} defense allowing {a_def['epa_allowed_per_play']:+.3f} EPA/play — a real mismatch.")
    if a_off and h_def and a_off["pass_rate"] >= 0.55 and h_def["epa_allowed_per_play"] > 0.05:
        notes.append(f"{away} throws often ({a_off['pass_rate']:.0%} pass rate) against a "
                     f"{home} defense allowing {h_def['epa_allowed_per_play']:+.3f} EPA/play — a real mismatch.")
    if h_off and h_off.get("third_down_conv_rate") and h_off["third_down_conv_rate"] >= 0.5:
        notes.append(f"{home} converts {h_off['third_down_conv_rate']:.0%} of third downs — sustains drives.")
    if a_off and a_off.get("third_down_conv_rate") and a_off["third_down_conv_rate"] >= 0.5:
        notes.append(f"{away} converts {a_off['third_down_conv_rate']:.0%} of third downs — sustains drives.")
    return notes


def build_consensus(
    home: str, away: str,
    home_ratings: dict, away_ratings: dict,
    home_style: dict, away_style: dict,
    home_events: Optional[dict] = None, away_events: Optional[dict] = None,
    injuries: Optional[dict] = None,
    n_sims: int = 20_000, seed: Optional[int] = None,
    league_avg: Optional[dict] = None, prior_games: float = DEFAULT_SHRINKAGE_PRIOR_GAMES,
) -> dict:
    """Runs the continuous model AND the discrete TD/FG engine (when event
    rates are available) and reports where they agree/disagree — the actual
    "consensus", not a single number dressed up as one.

    league_avg: optional {"ppg", "pag", "td_per_game", "fg_per_game",
    "td_allowed_per_game", "fg_allowed_per_game"} league-wide means. When
    given, both engines' small-sample inputs are shrunk toward it by real
    games played before simulating (see nfl_score_events.shrink_to_league_average)
    — this is what fixes early-season SPLIT verdicts caused by sampling
    noise rather than a genuine model disagreement. Omit it (default) to get
    the old, unshrunk behavior unchanged."""
    home_ppg, home_pag = home_ratings["ppg"], home_ratings["pag"]
    away_ppg, away_pag = away_ratings["ppg"], away_ratings["pag"]
    if league_avg is not None:
        home_ppg, home_pag = shrink_team_scoring(
            home_ppg, home_pag, home_ratings.get("season_games", 0),
            league_avg["ppg"], league_avg["pag"], prior_games)
        away_ppg, away_pag = shrink_team_scoring(
            away_ppg, away_pag, away_ratings.get("season_games", 0),
            league_avg["ppg"], league_avg["pag"], prior_games)

    eh, ea = expected_scores(home_ppg, home_pag, away_ppg, away_pag)
    continuous = simulate_game(eh, ea, n_sims=n_sims, seed=seed)
    cont_wp, cont_summary = win_prob(continuous), summary(continuous)

    discrete_summary = None
    disc_wp = None
    if (home_events and away_events and "offense" in home_events and "defense" in home_events
            and "offense" in away_events and "defense" in away_events):
        h_off, h_def = home_events["offense"], home_events["defense"]
        a_off, a_def = away_events["offense"], away_events["defense"]
        if league_avg is not None:
            off_avg = {"td_per_game": league_avg["td_per_game"], "fg_per_game": league_avg["fg_per_game"]}
            def_avg = {"td_allowed_per_game": league_avg["td_allowed_per_game"],
                       "fg_allowed_per_game": league_avg["fg_allowed_per_game"]}
            h_off, h_def = shrink_score_rates(h_off, off_avg, prior_games), shrink_score_rates(h_def, def_avg, prior_games)
            a_off, a_def = shrink_score_rates(a_off, off_avg, prior_games), shrink_score_rates(a_def, def_avg, prior_games)
        discrete = simulate_game_discrete(h_off, h_def, a_off, a_def, n_sims=n_sims, seed=seed)
        disc_wp, discrete_summary = win_prob(discrete), summary(discrete)

    mismatches = style_mismatches(home_style, away_style, home, away)

    agree = None
    if disc_wp is not None:
        cont_favors_home = cont_wp["home"] > cont_wp["away"]
        disc_favors_home = disc_wp["home"] > disc_wp["away"]
        agree = cont_favors_home == disc_favors_home

    relevant_injuries = {}
    if injuries:
        for side, team in ((home, "home"), (away, "away")):
            rows = injuries.get(team) or []
            if rows:
                relevant_injuries[team] = rows

    return {
        "matchup": f"{away} @ {home}",
        "continuous_model": {"win_prob": cont_wp, **cont_summary},
        "discrete_model": ({"win_prob": disc_wp, **discrete_summary} if discrete_summary else None),
        "models_agree_on_winner": agree,
        "style_mismatches": mismatches,
        "injuries": relevant_injuries,
        "consensus_winner": home if cont_wp["home"] > cont_wp["away"] else away,
        "consensus_confidence": ("HIGH" if agree else "SPLIT — models disagree" if agree is not None else "MODERATE (discrete engine unavailable)"),
    }
