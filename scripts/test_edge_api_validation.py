"""Input validation on the betting-critical edge_api routes (audit 2026-11-22).

Before: /full-board with decimal odds <= 1 divided by zero (500) or priced garbage,
/soccer-live accepted minute=-5 / side='sideways' (ValueError -> 500), and n_sims was
unbounded so one request could pin the single API process.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient  # noqa: E402

import edge_api  # noqa: E402

client = TestClient(edge_api.app, raise_server_exceptions=False)
GOOD_BOARD = {"home_odds": 2.1, "draw_odds": 3.4, "away_odds": 3.6}


def test_full_board_valid_still_prices():
    r = client.post("/full-board", json=GOOD_BOARD)
    assert r.status_code == 200
    one = r.json()["markets_priced"]["1x2"]
    assert abs(one["home"] + one["draw"] + one["away"] - 1.0) < 1e-3


def test_full_board_rejects_non_decimal_odds():
    for bad in (1.0, 0.5, -110, 0, 5000):
        r = client.post("/full-board", json={**GOOD_BOARD, "home_odds": bad})
        assert r.status_code == 422, (bad, r.status_code)
    assert client.post("/full-board", json={**GOOD_BOARD, "over_odds": 1.0, "under_odds": 1.9}).status_code == 422


def test_soccer_live_rejects_impossible_state():
    base = {"league": "EPL", "home": "Arsenal", "away": "Chelsea", "minute": 60, "score_home": 1, "score_away": 0}
    for patch in ({"minute": -5}, {"minute": 400}, {"score_home": -1}, {"tempo_mult": 0.0},
                  {"lines": [{"market": "total", "line": 2.5, "price": 0.9, "side": "over"}]},
                  {"lines": [{"market": "total", "line": 2.5, "price": 1.9, "side": "sideways"}]},
                  {"lines": [{"market": "total", "line": 2.5, "price": 1.9}] * 21}):
        r = client.post("/soccer-live", json={**base, **patch})
        assert r.status_code == 422, (patch, r.status_code)


def test_n_sims_is_bounded():
    assert client.post("/simulate-match", json={"lambda_home": 1.5, "lambda_away": 1.1, "n_sims": 10**9}).status_code == 422
    assert client.post("/simulate-match", json={"lambda_home": -1, "lambda_away": 1.1}).status_code == 422
    assert client.post("/simulate-match", json={"lambda_home": 1.5, "lambda_away": 1.1, "n_sims": 2000}).status_code == 200
    assert client.post("/predict-soccer", json={"home_team": "A", "away_team": "B", "n_sims": 10**9}).status_code == 422
    assert client.post("/simulate-ticket", json={"legs": [{"prob": 0.6, "decimal": 1.8}], "n_sims": 10**9}).status_code == 422
    assert client.post("/simulate-ticket", json={"legs": []}).status_code == 422
    assert client.post("/simulate-ticket", json={"legs": [{"prob": 0.6, "decimal": 1.8}] * 31}).status_code == 422


def test_simulate_ticket_keeps_its_error_dict_for_bad_prob():
    r = client.post("/simulate-ticket", json={"legs": [{"prob": 1.7, "decimal": 2.0}], "n_sims": 1000})
    assert r.status_code == 200 and "error" in r.json()


def test_player_prop_line_and_odds_bounds():
    base = {"sport": "nba", "player": "X", "stat": "points"}
    assert client.post("/player-prop", json={**base, "line": 0}).status_code == 422
    assert client.post("/player-prop", json={**base, "line": 20.5, "odds_over": 0.9}).status_code == 422
