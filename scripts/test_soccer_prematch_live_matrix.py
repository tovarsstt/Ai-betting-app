"""Prematch markets from market-anchored lambdas use the live model's kickoff matrix (score effect) instead of Dixon-Coles -0.06.
16,856 matches 2019-26 anchored to the same Pinnacle close (home, away, over 2.5): both teams to score real 53.8%, live 54.0%, DC 51.9%;
home by 2+ real 21.7%, live 22.0%, DC 23.6%; sum of log-loss over 15 derived markets 6.9945 -> 6.9902 (2019-21, outside the fit: 7.0151 -> 7.0122)."""
import pytest
import soccer_markets as sm
import soccer_total_anchor as sat


def _p(m, c):
    return sum(m[i][j] for i in range(len(m)) for j in range(len(m[0])) if c(i, j))


def test_live_matrix_has_more_btts_and_fewer_wide_wins_than_dc():
    live, dc = sm.live_score_matrix(1.5, 1.1), sm.score_matrix(1.5, 1.1, rho=sm.ANCHORED_RHO)
    assert _p(live, lambda i, j: True) == pytest.approx(1.0)
    assert _p(live, lambda i, j: i > 0 and j > 0) > _p(dc, lambda i, j: i > 0 and j > 0) + 0.01
    assert _p(live, lambda i, j: i - j >= 2) < _p(dc, lambda i, j: i - j >= 2)


def test_anchoring_on_the_live_matrix_reproduces_the_prices():
    # three prices, two rates: least squares. The live matrix carries a touch more draw, so home/away land ~0.5 pt under;
    # on 16,856 closes that costs nothing (draw log-loss live 0.56067 vs DC 0.56071, home 0.61374 vs 0.61385).
    lh, la = sat.fit_anchored(0.45, 0.28, 2.5, 0.50, live=True)
    m = sm.live_score_matrix(lh, la)
    assert _p(m, lambda i, j: i > j) == pytest.approx(0.45, abs=0.01)
    assert _p(m, lambda i, j: i < j) == pytest.approx(0.28, abs=0.01)
    assert _p(m, lambda i, j: i + j > 2.5) == pytest.approx(0.50, abs=0.005)


def test_scan_game_prices_btts_off_the_live_matrix():
    import scan_slate as ss
    g = {"name": "A v B", "h2h": [2.0, 3.6, 3.9], "btts": [1.85, 1.95], "totals": [[2.5, 1.9, 1.95]]}
    r = ss.scan_game(g)
    lh, la, _ = sat.lambdas(r["devig"], 2.5, r["total_anchor"]["p_over"], live=True)
    bt = {e[0]: e[2] for e in r["edges"]}["BTTS Yes"]
    assert bt == pytest.approx(_p(sm.live_score_matrix(lh, la), lambda i, j: i > 0 and j > 0), abs=1e-4)   # p_over is reported rounded


def test_full_board_default_uses_the_live_matrix_and_custom_rho_keeps_dc():
    from fastapi.testclient import TestClient
    import edge_api
    c = TestClient(edge_api.app)
    req = {"home_team": "A", "away_team": "B", "home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9, "over_odds": 1.9, "under_odds": 1.95}
    live = c.post("/full-board", json=req).json()["markets_priced"]
    dc = c.post("/full-board", json={**req, "rho": -0.06}).json()["markets_priced"]
    assert live["btts"]["yes"] > dc["btts"]["yes"] + 0.01
    # the live matrix is already calibrated on 'wins by 2+': no Dixon-Coles ratio on top of it
    dv = sm.devig_3way(edge_api._d2a(2.0), edge_api._d2a(3.6), edge_api._d2a(3.9))
    lh, la, _ = sat.lambdas(dv, 2.5, (1 / 1.9) / (1 / 1.9 + 1 / 1.95), live=True)
    assert live["handicap"]["home_-1"] == pytest.approx(_p(sm.live_score_matrix(lh, la), lambda i, j: i - j > 1), abs=1e-4)


def test_predict_soccer_with_odds_prices_off_the_live_matrix():
    from fastapi.testclient import TestClient
    import edge_api
    c = TestClient(edge_api.app)
    req = {"home_team": "A", "away_team": "B", "home_odds": -110, "draw_odds": 240, "away_odds": 290}
    r = c.post("/predict-soccer", json=req).json()
    lh, la, _ = sat.lambdas(sm.devig_3way(-110, 240, 290), live=True)
    assert r["markets"]["btts"]["yes"] == pytest.approx(round(_p(sm.live_score_matrix(lh, la), lambda i, j: i > 0 and j > 0), 4), abs=1e-4)
    assert "LiveModel" in r["method"]
    dc = c.post("/predict-soccer", json={**req, "rho": -0.06}).json()     # an explicit rho still asks for Dixon-Coles
    assert "DixonColes(rho=-0.06)" in dc["method"]
