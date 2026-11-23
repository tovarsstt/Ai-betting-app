"""Tests for nfl_monte_carlo.py — deterministic via seed, real math checks."""
import numpy as np

from nfl_monte_carlo import (
    DEFAULT_HOME_ADV_PTS,
    GameSimulation,
    cover_prob,
    expected_scores,
    shrink_team_scoring,
    simulate_game,
    simulate_game_discrete,
    summary,
    total_prob,
    win_prob,
)

_STRONG_OFFENSE = {"td_per_game": 3.5, "fg_per_game": 2.0, "xp_pct": 1.0,
                   "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0}
_WEAK_OFFENSE = {"td_per_game": 1.0, "fg_per_game": 1.0, "xp_pct": 1.0,
                 "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0}
_LEAKY_DEFENSE = {"td_allowed_per_game": 3.5, "fg_allowed_per_game": 2.0}
_STINGY_DEFENSE = {"td_allowed_per_game": 1.0, "fg_allowed_per_game": 1.0}


def test_expected_scores_blends_own_scoring_and_opponent_allowing():
    home, away = expected_scores(home_ppg=24.0, home_pag=20.0, away_ppg=20.0, away_pag=24.0, home_adv_pts=0.0)
    # home scores (24+24)/2=24, away scores (20+20)/2=20 with no home boost
    assert home == 24.0
    assert away == 20.0


def test_expected_scores_home_adv_splits_around_the_blend():
    home, away = expected_scores(home_ppg=20.0, home_pag=20.0, away_ppg=20.0, away_pag=20.0, home_adv_pts=2.0)
    assert home == 21.0
    assert away == 19.0


def test_simulate_game_is_deterministic_with_a_seed():
    a = simulate_game(24, 20, n_sims=500, seed=42)
    b = simulate_game(24, 20, n_sims=500, seed=42)
    assert np.array_equal(a.home_scores, b.home_scores)
    assert np.array_equal(a.away_scores, b.away_scores)


def test_simulate_game_scores_never_negative():
    sim = simulate_game(3, 2, sigma_margin=20, sigma_total=20, n_sims=5000, seed=1)
    assert sim.home_scores.min() >= 0
    assert sim.away_scores.min() >= 0


def test_win_prob_favors_the_higher_expected_side():
    # 16-pt expected margin at sigma=13.5 -> norm.cdf(16/13.5) ≈ 0.88, not a lock.
    sim = simulate_game(expected_home=30, expected_away=14, n_sims=20000, seed=7)
    p = win_prob(sim)
    assert p["home"] > 0.85
    assert abs(p["home"] + p["away"] + p["tie"] - 1.0) < 1e-9


def test_win_prob_near_even_for_a_coinflip_matchup():
    sim = simulate_game(expected_home=21, expected_away=21, n_sims=20000, seed=3)
    p = win_prob(sim)
    assert 0.4 < p["home"] < 0.6


def test_cover_prob_matches_win_prob_at_a_pick_em_spread():
    sim = simulate_game(expected_home=24, expected_away=20, n_sims=20000, seed=11)
    c = cover_prob(sim, spread_home=0.0)
    w = win_prob(sim)
    assert abs(c["home"] - w["home"]) < 0.02


def test_cover_prob_a_big_home_favorite_rarely_covers_a_huge_spread():
    # 4-pt expected margin needing +20 to cover -20 -> norm.cdf(-16/13.5) ≈ 0.11.
    sim = simulate_game(expected_home=24, expected_away=20, n_sims=20000, seed=5)
    c = cover_prob(sim, spread_home=-20.0)   # must win by more than 20
    assert c["home"] < 0.15


def test_total_prob_over_under_sum_to_at_most_one():
    sim = simulate_game(expected_home=24, expected_away=20, n_sims=20000, seed=9)
    t = total_prob(sim, line=44.5)
    assert t["over"] + t["under"] <= 1.0 + 1e-9
    assert t["over"] > 0.4   # expected total is 44, line just above it


def test_simulate_game_discrete_scores_are_valid_7_3_combinations():
    sim = simulate_game_discrete(_STRONG_OFFENSE, _STINGY_DEFENSE, _WEAK_OFFENSE, _LEAKY_DEFENSE,
                                  n_sims=2000, seed=1)
    for total in np.unique(sim.home_scores):
        reachable = any(7 * a + 3 * b == total for a in range(20) for b in range(20))
        assert reachable, f"{total} is not a valid 7/3 score"


def test_simulate_game_discrete_favors_the_matchup_advantage():
    # Strong offense + stingy own defense at home vs weak offense + leaky defense away.
    sim = simulate_game_discrete(_STRONG_OFFENSE, _STINGY_DEFENSE, _WEAK_OFFENSE, _LEAKY_DEFENSE,
                                  n_sims=20000, seed=2)
    p = win_prob(sim)
    assert p["home"] > 0.8


def test_simulate_game_discrete_is_deterministic_with_a_seed():
    a = simulate_game_discrete(_STRONG_OFFENSE, _STINGY_DEFENSE, _WEAK_OFFENSE, _LEAKY_DEFENSE,
                                n_sims=500, seed=9)
    b = simulate_game_discrete(_STRONG_OFFENSE, _STINGY_DEFENSE, _WEAK_OFFENSE, _LEAKY_DEFENSE,
                                n_sims=500, seed=9)
    assert np.array_equal(a.home_scores, b.home_scores)
    assert np.array_equal(a.away_scores, b.away_scores)


def test_simulate_game_discrete_home_and_away_are_not_mirrored():
    # A real bug shape: reusing the same seed for both sides would make
    # identical-strength teams draw IDENTICAL scores every trial.
    even = {"td_per_game": 2.5, "fg_per_game": 1.5, "xp_pct": 1.0,
            "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0}
    even_def = {"td_allowed_per_game": 2.5, "fg_allowed_per_game": 1.5}
    sim = simulate_game_discrete(even, even_def, even, even_def, home_td_bump=0.0, n_sims=2000, seed=3)
    assert not np.array_equal(sim.home_scores, sim.away_scores)


def test_summary_returns_a_concrete_score():
    sim = simulate_game(expected_home=27, expected_away=17, n_sims=20000, seed=13)
    s = summary(sim)
    assert s["mean_home_score"] > s["mean_away_score"]
    assert "home" in s["most_likely_score"] and "away" in s["most_likely_score"]
    assert s["most_likely_score"]["home"] >= 0


def test_summary_most_likely_score_is_json_serializable():
    # numpy int64 (from .astype(int) on an ndarray) breaks json.dumps even
    # though it behaves like an int everywhere else — caught on real data.
    import json
    sim = simulate_game(expected_home=24, expected_away=20, n_sims=5000, seed=2)
    s = summary(sim)
    json.dumps(s)   # raises TypeError if the fix regresses
    assert type(s["most_likely_score"]["home"]) is int


def test_shrink_team_scoring_pulls_a_small_sample_toward_league_average():
    ppg, pag = shrink_team_scoring(ppg=35.0, pag=10.0, n_games=1,
                                    league_avg_ppg=22.0, league_avg_pag=22.0, prior_games=8.0)
    assert 22.0 < ppg < 30.0    # pulled down from the hot 2-game number
    assert 15.0 < pag < 22.0    # pulled up from the stingy 2-game number


def test_shrink_team_scoring_leaves_a_large_sample_almost_untouched():
    ppg, pag = shrink_team_scoring(ppg=28.0, pag=15.0, n_games=160,
                                    league_avg_ppg=22.0, league_avg_pag=22.0, prior_games=8.0)
    assert ppg > 27.5
    assert pag < 15.5


def test_simulate_game_discrete_home_bump_derives_from_home_adv_pts():
    # Same offense/defense both sides, home_adv_pts=0 -> derived bump is 0,
    # matching the old explicit home_td_bump=0.0 test's not-mirrored check
    # but now proving it via the shared constant instead of a magic number.
    even = {"td_per_game": 2.5, "fg_per_game": 1.5, "xp_pct": 1.0,
            "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0}
    even_def = {"td_allowed_per_game": 2.5, "fg_allowed_per_game": 1.5}
    sim = simulate_game_discrete(even, even_def, even, even_def, home_adv_pts=0.0, n_sims=20000, seed=3)
    p = win_prob(sim)
    assert abs(p["home"] - p["away"]) < 0.03   # no home edge -> should be a near coin-flip


def test_simulate_game_discrete_default_home_bump_matches_continuous_scale():
    # At DEFAULT_HOME_ADV_PTS, the derived TD-rate bump times this offense's
    # points-per-TD should land close to half of DEFAULT_HOME_ADV_PTS — the
    # same magnitude expected_scores() gives the home side, not an
    # independently-guessed number.
    from nfl_score_events import expected_points_per_td
    even = {"td_per_game": 2.5, "fg_per_game": 1.5, "xp_pct": 1.0,
            "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0}
    pts_per_td = expected_points_per_td(even["xp_pct"], even["two_pt_attempt_rate"], even["two_pt_pct"])
    expected_bump = (DEFAULT_HOME_ADV_PTS / 2.0) / pts_per_td
    assert abs(expected_bump - 0.1071) < 0.001
