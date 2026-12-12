"""NBA in-play margin/total model, fit on 1,405 games with DraftKings close + scoring timeline (2025-26, 2026-27 to date)."""
import nba_wp as W


def test_full_game_result_is_exact():
    assert W.win_prob(5, 2880, -3.0) == 1.0 and W.win_prob(-5, 2880, -3.0) == 0.0
    assert W.cover_prob(5, 2880, -3.0, -5.5) == 0.0 and W.cover_prob(5, 2880, -3.0, -4.5) == 1.0


def test_pregame_probability_matches_a_measured_spread_to_win_curve():
    # 2025-27 closing lines: home -9 or more won 82.5%, home -4 to -9 won 67.7%, pick'em ~ 50%
    assert 0.78 < W.win_prob(0, 0, -11.0) < 0.88
    assert 0.62 < W.win_prob(0, 0, -6.0) < 0.74
    assert abs(W.win_prob(0, 0, 0.0) - 0.5) < 0.02


def test_lead_matters_more_as_the_clock_runs_down():
    assert W.win_prob(8, 2400, 0.0) < W.win_prob(8, 2700, 0.0) < W.win_prob(8, 2820, 0.0)
    assert W.win_prob(8, 2400, 0.0) > W.win_prob(3, 2400, 0.0) > 0.5


def test_ten_point_lead_in_the_last_minute_is_very_likely_but_not_certain():
    p = W.win_prob(10, 2820, 0.0)
    assert 0.97 < p <= 0.999


def test_pregame_edge_fades_during_the_game():
    assert W.win_prob(0, 600, -8.0) > W.win_prob(0, 2400, -8.0) > 0.5


def test_over_probability_follows_the_pace_and_the_clock():
    base = W.over_prob(110, 1440, 230.0)               # halftime on pace for 220
    hot = W.over_prob(125, 1440, 230.0)
    assert hot > base and 0.0 < base < 0.5 < hot < 1.0
    assert W.over_prob(231, 2880, 230.0) == 1.0 and W.over_prob(229, 2880, 230.0) == 0.0
