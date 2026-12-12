"""Goal timing: 44% of goals fall in the 1st half (4,162 matches, CI 43.2-44.8%), so 'minutes left' is not 'goals left'."""
import soccer_live as SL


def test_full_match_left_is_one_and_end_is_zero():
    assert SL.goals_frac_left(0) == 1.0
    assert SL.goals_frac_left(95) == 0.0 and SL.goals_frac_left(120) == 0.0


def test_halftime_has_more_goals_left_than_uniform_clock():
    uniform = (95 - 45) / 95
    assert abs(SL.goals_frac_left(45) - (1 - SL.FIRST_HALF_GOAL_SHARE)) < 0.03
    assert SL.goals_frac_left(45) > uniform + 0.03


def test_never_increases_with_the_clock():
    vals = [SL.goals_frac_left(m) for m in range(0, 100)]
    assert all(b <= a + 1e-9 for a, b in zip(vals, vals[1:]))


def test_live_probs_uses_goal_timing_not_clock():
    p = SL.live_probs(1.5, 1.5, minute=38, score_home=0, score_away=0)
    assert abs(p["frac_left"] - SL.goals_frac_left(38)) < 1e-9
    assert p["frac_left"] > (95 - 38) / 95
