"""State-dependent in-play model: red cards (down x0.58 / up x1.67) and score effects (trailing x1.13, leading x0.93-0.98),
measured on 2,166 matches with minute-level goals and cards (docs/validacion_uefa_20261209.md)."""
import soccer_live as SL
import soccer_state_model as SSM


def test_neutral_multipliers_reproduce_independent_poisson():
    neutral = {k: 1.0 for k in SSM.STATE_MULT}
    r = SSM.probs(1.5, 1.1, minute=0, state_mult=neutral, red_mult=(1.0, 1.0))
    b = SL.live_probs(1.5, 1.1, 0, 0, 0)
    for k in ("home", "draw", "away", "over_2_5", "btts"):
        assert abs(r[k] - b[k]) < 4e-3, k


def test_probs_are_normalised():
    r = SSM.probs(1.4, 1.2, minute=30, score_home=1, score_away=0)
    assert abs(r["home"] + r["draw"] + r["away"] - 1.0) < 1e-6


def test_trailing_team_gets_more_goals_than_plain_poisson():
    plain = SSM.probs(1.5, 1.1, minute=30, score_home=0, score_away=1, state_mult={k: 1.0 for k in SSM.STATE_MULT})
    real = SSM.probs(1.5, 1.1, minute=30, score_home=0, score_away=1)
    assert real["home"] + real["draw"] > plain["home"] + plain["draw"]


def test_red_card_hurts_the_team_with_fewer_men():
    even = SSM.probs(1.5, 1.1, minute=30)
    red_home = SSM.probs(1.5, 1.1, minute=30, reds_home=1)
    assert red_home["home"] < even["home"] - 0.05
    assert red_home["away"] > even["away"] + 0.05
    red_away = SSM.probs(1.5, 1.1, minute=30, reds_away=1)
    assert red_away["home"] > even["home"] + 0.05


def test_equal_reds_cancel_out():
    assert SSM.probs(1.5, 1.1, minute=30, reds_home=1, reds_away=1) == SSM.probs(1.5, 1.1, minute=30)


def test_fit_lambdas_reproduces_the_market():
    lh, la = SSM.fit_lambdas(0.45, 0.28, 2.5, 0.52)
    r = SSM.probs(lh, la, minute=0)
    # 3 market targets, 2 free rates: the draw is what absorbs the compromise, so allow ~0.5 pt
    assert abs(r["home"] - 0.45) < 5e-3 and abs(r["away"] - 0.28) < 5e-3 and abs(r["over_2_5"] - 0.52) < 5e-3
