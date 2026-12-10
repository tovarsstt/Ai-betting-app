"""Live NFL margin model: the old N(f*mu, 13.2*sqrt(f)) was overconfident late (2023-26 holdout, 120 s left: log-loss 0.324 vs 0.231)."""
import nfl_wp as W


def test_game_over_is_exact():
    assert W.cover_prob(3, 0, 0.0, 0.0) == 1.0 and W.cover_prob(-3, 0, 0.0, 0.0) == 0.0
    assert W.cover_prob(3, 0, 0.0, -3.5) == 0.0 and W.cover_prob(3, 0, 0.0, -2.5) == 1.0


def test_seven_point_lead_with_two_minutes_left_is_not_near_certain():
    p = W.cover_prob(7, 120, 0.0, 0.0)
    assert 0.85 < p < 0.97            # the old sqrt(f) law said 99.8%


def test_probability_rises_with_margin_and_falls_with_time_left_for_the_trailing_team():
    assert W.cover_prob(3, 900, 0.0, 0.0) > W.cover_prob(0, 900, 0.0, 0.0) > W.cover_prob(-3, 900, 0.0, 0.0)
    assert W.cover_prob(-7, 1800, 0.0, 0.0) > W.cover_prob(-7, 300, 0.0, 0.0)


def test_pregame_edge_fades_as_the_game_goes_on():
    assert W.cover_prob(0, 3500, 7.0, 0.0) > 0.65 > W.cover_prob(0, 300, 7.0, 0.0) > 0.5


def test_having_the_ball_late_is_worth_it_and_field_position_adds_to_it():
    base = W.cover_prob(-3, 90, 0.0, 0.0)
    own_ball = W.cover_prob(-3, 90, 0.0, 0.0, poss=1, yardline_100=40)
    opp_ball = W.cover_prob(-3, 90, 0.0, 0.0, poss=-1, yardline_100=40)
    assert opp_ball < base < own_ball
    assert W.cover_prob(-3, 90, 0.0, 0.0, poss=1, yardline_100=20) > own_ball


def test_two_sides_of_a_game_add_to_one():
    a = W.cover_prob(4, 600, 2.5, 0.0, poss=1, yardline_100=60)
    b = W.cover_prob(-4, 600, -2.5, 0.0, poss=-1, yardline_100=60)
    assert abs(a + b - 1.0) < 1e-9


def test_nfl_live_analytic_uses_the_calibrated_late_game_law():
    import nfl_live
    assert nfl_live.analytic(7, 120 / 3600, 0.0, 0.0) < 0.97
    assert nfl_live.analytic(-3, 90 / 3600, 0.0, 0.0, 1, 40) > nfl_live.analytic(-3, 90 / 3600, 0.0, 0.0, -1, 40)
