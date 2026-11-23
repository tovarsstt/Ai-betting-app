"""Engine v2 inside tennis_games_model.predict (hierarchical day sd, Numba kernel). Run: python3 -m pytest scripts/test_tennis_v2.py -q"""
import pytest

import tennis_games_model as tg

PL = {"players": {
    "baez|s": {"first_serve_pct": 0.63, "first_serve_win_pct": 0.73, "second_serve_win_pct": 0.51, "n": 150, "tour": "ATP"},
    "bublik|a": {"first_serve_pct": 0.60, "first_serve_win_pct": 0.76, "second_serve_win_pct": 0.50, "n": 120, "tour": "ATP"},
    "thin|x": {"first_serve_pct": 0.60, "first_serve_win_pct": 0.70, "second_serve_win_pct": 0.50, "n": 9, "tour": "ATP"}}, "built": "test"}


@pytest.fixture(autouse=True)
def _v2(monkeypatch):
    monkeypatch.setattr(tg, "load", lambda: PL)
    if not tg.V2_ENABLED:
        pytest.skip("engine v2 not available (numba / calibration missing)")


def test_v2_is_used_for_bo3_and_legacy_for_bo5():
    assert tg.predict("Sebastian Baez", "Alexander Bublik", target_match_prob_a=0.55)["engine"] == "v2"
    assert tg.predict("Sebastian Baez", "Alexander Bublik", best_of=5, target_match_prob_a=0.55)["engine"] == "legacy"
    # no market anchor -> legacy: v2's sd was only validated with the level calibrated to the devigged ML
    assert tg.predict("Sebastian Baez", "Alexander Bublik")["engine"] == "legacy"


def test_v2_is_deterministic():
    a = tg.predict("Sebastian Baez", "Alexander Bublik", games_line=22.5, handicap_a=-2.5, target_match_prob_a=0.55)
    b = tg.predict("Sebastian Baez", "Alexander Bublik", games_line=22.5, handicap_a=-2.5, target_match_prob_a=0.55)
    assert a["games_total"] == b["games_total"] and a["game_handicap"] == b["game_handicap"] and a["match_prob"] == b["match_prob"]


def test_v2_anchors_the_match_probability():
    d = tg.predict("Sebastian Baez", "Alexander Bublik", target_match_prob_a=0.62)
    assert abs(list(d["match_prob"].values())[0] - 0.62) < 0.02


def test_v2_probabilities_are_coherent():
    d = tg.predict("Sebastian Baez", "Alexander Bublik", games_line=22.5, handicap_a=-1.5, target_match_prob_a=0.55)
    gt = d["games_total"]
    assert gt["p_over"] + gt["p_under"] + gt["p_push"] == pytest.approx(1.0, abs=1e-9)
    lad = d["game_handicap_ladder"]
    assert lad["-5.5"] < lad["-4.5"] < lad["-3.5"] < lad["-2.5"] < lad["-1.5"]       # a smaller handicap must cover more often


def test_v2_thin_serve_sample_gets_fatter_tails():
    wide = tg.predict("Sebastian Baez", "Thin X", target_match_prob_a=0.7)["game_handicap_ladder"]["-5.5"]
    solid = tg.predict("Sebastian Baez", "Alexander Bublik", target_match_prob_a=0.7)["game_handicap_ladder"]["-5.5"]
    assert wide >= solid - 0.01                                                      # more uncertainty never makes a big win LESS likely


def test_game_win_from_points_exacto():
    import tennis_games_model as tg
    p = 0.64
    assert abs(tg.game_win_from_points(p, 0, 0) - tg.hold_prob(p)) < 1e-9          # 0-0 = hold
    assert tg.game_win_from_points(p, 3, 1) > 0.95 and tg.game_win_from_points(p, 1, 3) < 0.35
    q = 1 - p; assert abs(tg.game_win_from_points(p, 3, 3) - p * p / (p * p + q * q)) < 1e-9     # deuce
    assert tg.pts_to_count("40") == 3 and tg.pts_to_count("A") == 4


def test_live_state_con_puntos_direccion():
    import tennis_games_model as tg
    base = tg.live_state_probs(0.66, 0.62, 1, 0, 5, 6, server=1, n_sims=6000)["match_prob_a"]
    up = tg.live_state_probs(0.66, 0.62, 1, 0, 5, 6, server=1, n_sims=6000, pts_a=3, pts_b=0)["match_prob_a"]      # A recibe y va 40-0
    dn = tg.live_state_probs(0.66, 0.62, 1, 0, 5, 6, server=1, n_sims=6000, pts_a=0, pts_b=3)["match_prob_a"]      # B saca y va 40-0
    assert up > base > dn
