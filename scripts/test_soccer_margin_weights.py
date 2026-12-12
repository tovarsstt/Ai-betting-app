"""One-goal margins were under-predicted: on 2,166 matches with real odds the anchored matrix gave 35.5% decided-by-one
vs 38.7% real, and overstated 'wins by 2+' by ~1.5 points. ANCHORED_MARGIN_W corrects it (docs/validacion_margenes)."""
import soccer_live as SL
import soccer_markets as sm
import soccer_total_anchor as ta

W = sm.ANCHORED_MARGIN_W


def _p(mat, cond):
    return sum(p for i, row in enumerate(mat) for j, p in enumerate(row) if cond(i, j))


def test_matrix_unchanged_without_margin_weights():
    old = sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO)
    assert sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO, margin_w=None) == old
    assert sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO, margin_w=(1, 1, 1, 1)) == old


def test_margin_weights_move_mass_from_big_wins_to_one_goal_wins_and_keep_a_valid_matrix():
    base = sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO)
    adj = sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO, margin_w=W)
    assert abs(sum(sum(r) for r in adj) - 1.0) < 1e-9
    assert _p(adj, lambda i, j: abs(i - j) == 1) > _p(base, lambda i, j: abs(i - j) == 1)
    assert _p(adj, lambda i, j: i - j >= 2) < _p(base, lambda i, j: i - j >= 2)


def test_anchored_fit_still_reproduces_the_market_with_margin_weights():
    ph, pa, line, po = 0.45, 0.28, 2.5, 0.52
    lh, la = ta.fit_anchored(ph, pa, line, po)
    m = sm.score_matrix(lh, la, rho=sm.ANCHORED_RHO, margin_w=W)
    assert abs(_p(m, lambda i, j: i > j) - ph) < 2e-3
    assert abs(_p(m, lambda i, j: i < j) - pa) < 2e-3
    assert abs(_p(m, lambda i, j: i + j > line) - po) < 2e-3


def test_live_probs_margin_weights_shrink_two_goal_wins_and_stay_normalised():
    base = SL.live_probs(1.5, 1.1, 0, 0, 0)
    adj = SL.live_probs(1.5, 1.1, 0, 0, 0, margin_w=W)
    assert adj["home_minus_1_5"] < base["home_minus_1_5"]
    assert adj["away_minus_1_5"] < base["away_minus_1_5"]
    assert abs(adj["home"] + adj["draw"] + adj["away"] - 1.0) < 1e-9
    assert SL.live_probs(1.5, 1.1, 0, 0, 0, margin_w=None) == base


def test_up_bet_probs_margin_weights_default_off_and_neutral_weights_change_nothing():
    base = SL.up_bet_probs(1.5, 1.1, by=2, n=20_000, seed=3)
    assert SL.up_bet_probs(1.5, 1.1, by=2, n=20_000, seed=3, margin_w=(1, 1, 1, 1)) == base
    adj = SL.up_bet_probs(1.5, 1.1, by=2, n=20_000, seed=3, margin_w=W)
    assert adj != base and 0.0 <= adj["home"] <= 1.0 and 0.0 <= adj["away"] <= 1.0


def test_live_probs_at_kickoff_reproduces_the_market_anchored_matrix():
    """With rho + margin_w the live path must agree with the validated pre-match matrix (no draw gap vs the market)."""
    lh, la = ta.fit_anchored(0.45, 0.28, 2.5, 0.52)
    m = sm.score_matrix(lh, la, rho=sm.ANCHORED_RHO, margin_w=W)
    r = SL.live_probs(lh, la, 0, 0, 0, margin_w=W, rho=sm.ANCHORED_RHO, stoppage_min=0)
    assert abs(r["home"] - _p(m, lambda i, j: i > j)) < 3e-3
    assert abs(r["draw"] - _p(m, lambda i, j: i == j)) < 3e-3
    assert abs(r["away"] - _p(m, lambda i, j: i < j)) < 3e-3
    assert abs(r["draw"] - (1 - 0.45 - 0.28)) < 8e-3   # draw sits on the market's draw, not 2 pts under it
