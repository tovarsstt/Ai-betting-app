import edge_api as E


def test_nba_probability_sigma_matches_recent_margin_dispersion():
    assert E.PROB_SIGMA["NBA"] == 14.0 and E.PROB_SIGMA["NFL"] == 13.5


def test_model_gate_scale_is_unchanged():
    assert E.SIGMA["NBA"] == 11.5
    assert E._model_is_usable({"avg_mae": 10.0}, 11.5) and not E._model_is_usable({"avg_mae": 11.4}, 11.5)
