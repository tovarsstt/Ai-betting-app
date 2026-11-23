"""Tests for nfl_score_events.py — pure math on small synthetic PBP rows."""
import numpy as np

from nfl_score_events import (
    expected_points_per_td,
    league_average_defense,
    league_average_offense,
    matchup_rate,
    opponent_allowed_rates,
    shrink_score_rates,
    shrink_to_league_average,
    simulate_discrete_points,
    team_score_rates,
)


def _play(game_id="g1", touchdown=0, field_goal_attempt=0, field_goal_result=None,
          extra_point_attempt=0, extra_point_result=None,
          two_point_attempt=0, two_point_conv_result=None):
    return dict(game_id=game_id, touchdown=touchdown,
                field_goal_attempt=field_goal_attempt, field_goal_result=field_goal_result,
                extra_point_attempt=extra_point_attempt, extra_point_result=extra_point_result,
                two_point_attempt=two_point_attempt, two_point_conv_result=two_point_conv_result)


def test_team_score_rates_none_on_no_games():
    assert team_score_rates([]) is None


def test_team_score_rates_counts_td_and_fg_per_game():
    plays = [
        _play(game_id="g1", touchdown=1, extra_point_attempt=1, extra_point_result="good"),
        _play(game_id="g1", touchdown=1, extra_point_attempt=1, extra_point_result="good"),
        _play(game_id="g1", field_goal_attempt=1, field_goal_result="made"),
        _play(game_id="g2", touchdown=1, extra_point_attempt=1, extra_point_result="good"),
        _play(game_id="g2", field_goal_attempt=1, field_goal_result="missed"),
    ]
    r = team_score_rates(plays)
    assert r["games"] == 2
    assert r["td_per_game"] == 1.5   # 3 TDs / 2 games
    assert r["fg_per_game"] == 0.5   # 1 made FG / 2 games (the missed one doesn't count)
    assert r["xp_pct"] == 1.0        # 3/3 good


def test_team_score_rates_two_point_stats():
    plays = [
        _play(game_id="g1", touchdown=1, two_point_attempt=1, two_point_conv_result="success"),
        _play(game_id="g1", touchdown=1, extra_point_attempt=1, extra_point_result="good"),
    ]
    r = team_score_rates(plays)
    assert r["two_pt_attempt_rate"] == 0.5   # 1 of 2 TDs went for 2
    assert r["two_pt_pct"] == 1.0             # that 1 attempt succeeded


def test_team_score_rates_ignores_nan_flagged_administrative_rows():
    # Real nflverse/sportsdataverse pbp rows: "END QUARTER" / "END GAME"
    # markers have NaN (not 0) in every numeric flag column, including
    # touchdown/field_goal_attempt/extra_point_attempt/two_point_attempt.
    # bool(float('nan')) is True in Python, so a plain `if p.get('touchdown')`
    # truthiness check silently counts these as scores — caught on real 2026
    # BUF data (showed 7.0 TD/game; the real number is 5.0).
    nan = float("nan")
    plays = [
        _play(game_id="g1", touchdown=1, extra_point_attempt=1, extra_point_result="good"),
        dict(game_id="g1", touchdown=nan, field_goal_attempt=nan, field_goal_result=None,
             extra_point_attempt=nan, extra_point_result=None,
             two_point_attempt=nan, two_point_conv_result=None),   # "END QUARTER" row
        dict(game_id="g1", touchdown=nan, field_goal_attempt=nan, field_goal_result=None,
             extra_point_attempt=nan, extra_point_result=None,
             two_point_attempt=nan, two_point_conv_result=None),   # "END GAME" row
    ]
    r = team_score_rates(plays)
    assert r["td_per_game"] == 1.0     # only the real TD, not the 2 NaN rows
    assert r["xp_pct"] == 1.0          # only the real XP attempt counted


def test_team_score_rates_defaults_when_no_xp_or_two_pt_attempts():
    plays = [_play(game_id="g1", field_goal_attempt=1, field_goal_result="made")]
    r = team_score_rates(plays)
    assert r["xp_pct"] == 1.0       # no attempts -> no evidence of a problem, not a fabricated miss
    assert r["two_pt_pct"] == 0.0
    assert r["two_pt_attempt_rate"] == 0.0


def test_opponent_allowed_rates_relabels_the_same_shape():
    plays = [_play(game_id="g1", touchdown=1), _play(game_id="g2", field_goal_attempt=1, field_goal_result="made")]
    r = opponent_allowed_rates(plays)
    assert r["td_allowed_per_game"] == 0.5
    assert r["fg_allowed_per_game"] == 0.5


def test_expected_points_per_td_mostly_xp():
    # 100% XP make, never goes for 2 -> exactly 7.
    assert expected_points_per_td(xp_pct=1.0, two_pt_attempt_rate=0.0, two_pt_pct=0.5) == 7.0


def test_expected_points_per_td_blends_in_two_point_tries():
    # Always goes for 2, 50% success -> 6 + 1.0*2*0.5 = 7.0 too, but via the 2pt path.
    val = expected_points_per_td(xp_pct=1.0, two_pt_attempt_rate=1.0, two_pt_pct=0.5)
    assert val == 7.0
    # Lower 2pt success rate should score less than a reliable XP path.
    val_risky = expected_points_per_td(xp_pct=1.0, two_pt_attempt_rate=1.0, two_pt_pct=0.3)
    assert val_risky < 7.0


def test_matchup_rate_averages_offense_and_opponent_defense():
    assert matchup_rate(team_rate=3.0, opp_allowed_rate=1.0) == 2.0


def test_simulate_discrete_points_deterministic_with_seed():
    a = simulate_discrete_points(2.5, 1.5, pts_per_td=7.0, n_sims=1000, seed=42)
    b = simulate_discrete_points(2.5, 1.5, pts_per_td=7.0, n_sims=1000, seed=42)
    assert np.array_equal(a, b)


def test_simulate_discrete_points_only_takes_multiples_of_the_score_values():
    # With no safeties, every simulated point total must be a non-negative
    # integer combination of 7s (pts_per_td) and 3s (pts_per_fg) — this IS
    # the discrete structure: no fractional or impossible NFL scores.
    pts = simulate_discrete_points(2.0, 1.0, pts_per_td=7.0, pts_per_fg=3.0, n_sims=2000, seed=1)
    for total in np.unique(pts):
        # a non-negative integer combo of 7 and 3 exists iff it's reachable —
        # brute-force check over a small bounded search space.
        reachable = any(7 * a + 3 * b == total for a in range(10) for b in range(10))
        assert reachable, f"{total} is not a valid 7/3 combination"


def test_simulate_discrete_points_mean_matches_rates():
    pts = simulate_discrete_points(3.0, 2.0, pts_per_td=7.0, pts_per_fg=3.0, n_sims=50_000, seed=5)
    expected_mean = 3.0 * 7.0 + 2.0 * 3.0
    assert abs(pts.mean() - expected_mean) < 1.0   # Monte Carlo tolerance


def test_shrink_to_league_average_returns_league_avg_at_zero_games():
    assert shrink_to_league_average(team_value=4.0, league_avg=2.0, n_games=0) == 2.0


def test_shrink_to_league_average_pulls_a_hot_small_sample_toward_the_mean():
    # 1 real game of a hot 4.0 TD/game rate, prior 2.0, prior_games=8 ->
    # weight 1/9 on the team's own number, mostly the league prior.
    shrunk = shrink_to_league_average(team_value=4.0, league_avg=2.0, n_games=1, prior_games=8.0)
    assert 2.0 < shrunk < 2.3


def test_shrink_to_league_average_trusts_a_large_sample_almost_fully():
    shrunk = shrink_to_league_average(team_value=4.0, league_avg=2.0, n_games=160, prior_games=8.0)
    assert shrunk > 3.9   # 160 real games should dominate an 8-game prior


def test_shrink_score_rates_shrinks_only_keys_present_in_league_avg():
    rates = {"games": 2, "td_per_game": 4.0, "fg_per_game": 1.0, "xp_pct": 1.0}
    league_avg = {"td_per_game": 2.0, "fg_per_game": 1.5}
    shrunk = shrink_score_rates(rates, league_avg, prior_games=8.0)
    assert shrunk["td_per_game"] < 4.0   # pulled toward the lower league average
    assert shrunk["xp_pct"] == 1.0       # not a counting rate -> untouched
    assert shrunk["games"] == 2          # passthrough


def test_league_average_offense_means_across_teams_with_data():
    teams = {
        "A": {"offense": {"td_per_game": 3.0, "fg_per_game": 2.0}},
        "B": {"offense": {"td_per_game": 1.0, "fg_per_game": 1.0}},
        "C": {},   # no offense data -> excluded, not treated as a zero
    }
    avg = league_average_offense(teams)
    assert avg["td_per_game"] == 2.0
    assert avg["fg_per_game"] == 1.5


def test_league_average_defense_means_across_teams_with_data():
    teams = {
        "A": {"defense": {"td_allowed_per_game": 3.0, "fg_allowed_per_game": 2.0}},
        "B": {"defense": {"td_allowed_per_game": 1.0, "fg_allowed_per_game": 1.0}},
    }
    avg = league_average_defense(teams)
    assert avg["td_allowed_per_game"] == 2.0
    assert avg["fg_allowed_per_game"] == 1.5
