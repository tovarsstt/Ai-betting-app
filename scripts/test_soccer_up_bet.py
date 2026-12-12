"""1X2 (nUP): the bet wins if the side EVER leads by n goals, or wins the match anyway."""
import soccer_live as SL


def test_already_leading_by_n_is_certain_and_other_side_is_not():
    p = SL.up_bet_probs(1.4, 1.2, by=2, minute=30, score_home=2, score_away=0)
    assert p["home"] == 1.0 and p["away"] < 0.1


def test_two_up_is_never_more_likely_than_one_up():
    p1, p2 = SL.up_bet_probs(1.5, 1.1, by=1), SL.up_bet_probs(1.5, 1.1, by=2)
    assert p2["home"] <= p1["home"] and p2["away"] <= p1["away"]


def test_up_bet_is_at_least_the_plain_win_probability():
    p = SL.up_bet_probs(1.5, 1.1, by=2)
    w = SL.live_probs(1.5, 1.1, 0, 0, 0)
    assert p["home"] >= w["home"] - 0.01 and p["away"] >= w["away"] - 0.01


def test_symmetric_teams_give_symmetric_probabilities():
    p = SL.up_bet_probs(1.3, 1.3, by=2, n=300_000)
    assert abs(p["home"] - p["away"]) < 0.01


def test_nothing_left_means_only_the_current_state_counts():
    p = SL.up_bet_probs(1.5, 1.5, by=2, minute=95, score_home=1, score_away=0)
    assert p["home"] == 1.0 and p["away"] == 0.0     # leading 1-0 at full time wins the plain 1X2; away cannot
