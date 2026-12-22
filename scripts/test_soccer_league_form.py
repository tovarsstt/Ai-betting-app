"""League form from football-data (cards: league rate, referee, teams; corners: team for/against vs expected) and the cards market.
Test 2025-27 (3,261 matches): total yellows over 2.5..5.5 summed log-loss 2.3862 with the league rate alone -> 2.3394 (-0.047 +/- 0.008);
corners with team form, test 2024-27: total lines -0.0127 +/- 0.0033, home -0.0103 +/- 0.0028, away -0.0054 +/- 0.0022. No network here."""
import math

import pandas as pd
import pytest

import soccer_league_form as lf
import soccer_markets as sm


def _frame(n_rounds=12):
    rows, teams = [], ["Arsenal", "Chelsea", "Liverpool", "Tottenham"]      # football-data names
    day = pd.Timestamp("2026-08-15")
    for r in range(n_rounds):
        for h, a in ((0, 1), (2, 3)) if r % 2 == 0 else ((1, 2), (3, 0)):
            rows.append({"Date": day + pd.Timedelta(days=7 * r), "HomeTeam": teams[h], "AwayTeam": teams[a],
                         "HY": 4.0 if teams[h] == "Arsenal" else 1.0, "AY": 2.0, "HC": 9.0 if teams[h] == "Liverpool" else 5.0, "AC": 4.0,
                         "Referee": "M Oliver" if r % 2 == 0 else "A Taylor", "PSCH": 2.0, "PSCD": 3.5, "PSCA": 4.0, "PC>2.5": 1.9, "PC<2.5": 1.95})
    return pd.DataFrame(rows)


def test_replay_never_looks_ahead():
    F, _ = lf.replay(_frame(), "E0")
    first = F.iloc[0]
    assert first["lg_hy"] == pytest.approx(math.log(lf.PRIOR_HY))
    assert first["ref"] == 0 and first["h_card_for"] == 0 and first["h_corner_for"] == 0


def test_replay_learns_a_card_heavy_team_and_a_corner_heavy_team():
    _, S = lf.replay(_frame(), "E0")
    f = lf._features(S, "Arsenal", "Liverpool", "M Oliver")
    g = lf._features(S, "Chelsea", "Tottenham", None)
    assert f["h_card_for"] > g["h_card_for"] + 0.1          # Arsenal gets 4 yellows at home
    assert f["a_corner_for"] > g["a_corner_for"] + 0.1      # Liverpool wins 9 corners at home


def test_prices_fall_back_row_by_row():
    d = pd.DataFrame({"PSCH": [2.0, None], "PSCD": [3.5, None], "PSCA": [4.0, None], "AvgCH": [2.1, 1.5], "AvgCD": [3.4, 4.0], "AvgCA": [3.9, 7.0],
                      "PC>2.5": [1.9, None], "PC<2.5": [1.95, None], "AvgC>2.5": [1.9, 1.7], "AvgC<2.5": [1.9, 2.1]})
    x1, x2 = lf.prices(d)
    assert x1[0] == pytest.approx(math.log(4.0 / 2.0)) and x1[1] == pytest.approx(math.log(7.0 / 1.5))
    assert x2[1] == pytest.approx(math.log(2.1 / 1.7))


def test_match_form_resolves_teams_and_referee(monkeypatch):
    monkeypatch.setattr(lf, "league_frame", lambda code, **k: _frame())
    f = lf.match_form("E0", "Arsenal", "Liverpool FC", referee="Michael Oliver")
    assert f is not None and f["home"] == "Arsenal" and f["away"] == "Liverpool" and f["referee"] == "M Oliver"
    assert lf.match_form("E0", "Arsenal", "Nobody") is None


def test_cards_need_the_league_rate_and_move_with_it():
    assert sm.estimate_cards(1.5, 1.1, None) is None
    base = {k: 0.0 for k in lf.FEATURES} | {"lg_hy": math.log(1.85), "lg_ay": math.log(2.1)}
    calm, hot = sm.estimate_cards(1.5, 1.1, base), sm.estimate_cards(1.5, 1.1, base | {"lg_hy": math.log(2.6), "lg_ay": math.log(2.8), "ref": 0.3})
    assert 3.4 < calm["expected_yellow_cards"] < 4.6
    assert hot["expected_yellow_cards"] > calm["expected_yellow_cards"] + 1
    overs = [calm["lines"][k]["over"] for k in ("2.5", "3.5", "4.5", "5.5")]
    assert overs == sorted(overs, reverse=True)
    lop = sm.estimate_cards(3.0, 0.4, base)          # one-sided match: fewer cards
    assert lop["expected_yellow_cards"] < calm["expected_yellow_cards"]


def test_corners_form_raises_a_corner_heavy_side():
    base = {k: 0.0 for k in lf.FEATURES}
    plain, heavy = sm.estimate_corners(1.5, 1.1, "E0", form=base), sm.estimate_corners(1.5, 1.1, "E0", form=base | {"h_corner_for": 0.25})
    assert heavy["team"]["home"]["expected"] > plain["team"]["home"]["expected"] * 1.08
    assert heavy["expected_total_corners"] > plain["expected_total_corners"]
    assert plain["form"] is True and sm.estimate_corners(1.5, 1.1, "E0")["form"] is False


def test_endpoints_use_league_form_when_available(monkeypatch):
    from fastapi.testclient import TestClient
    import edge_api
    form = {k: 0.0 for k in lf.FEATURES} | {"lg_hy": math.log(1.9), "lg_ay": math.log(2.1), "league": "E0", "home": "Arsenal", "away": "Chelsea",
                                            "referee": None, "matches_seen": 500}
    monkeypatch.setattr(lf, "match_form", lambda code, h, a, referee=None, fetch=True: form)
    c = TestClient(edge_api.app)
    fb = c.post("/full-board", json={"home_team": "Arsenal", "away_team": "Chelsea", "home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9, "league": "E0"}).json()
    assert fb["cards"]["expected_yellow_cards"] > 3 and fb["corners_proxy"]["form"] is True
    ps = c.post("/predict-soccer", json={"home_team": "Arsenal", "away_team": "Chelsea", "home_odds": -110, "draw_odds": 240, "away_odds": 290, "league": "E0"}).json()
    assert ps["markets"]["cards"]["expected_yellow_cards"] > 3
    monkeypatch.setattr(lf, "match_form", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    off = c.post("/full-board", json={"home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9, "league": "E0"}).json()
    assert off["cards"] is None and off["corners_proxy"]["form"] is False
    assert c.post("/full-board", json={"home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9}).json()["cards"] is None


def test_match_form_without_fetch_uses_only_the_cache_and_warms_it(monkeypatch):
    calls = []
    monkeypatch.setattr(lf, "_CACHE", {})
    monkeypatch.setattr(lf, "_download", lambda code: calls.append(code) or _frame())
    with pytest.raises(LookupError):                                             # nothing cached: no blocking download
        lf.match_form("E0", "Arsenal", "Chelsea", fetch=False)
    for t in list(lf._WARMING.values()):
        t.join(5)
    assert calls == ["E0"]
    f = lf.match_form("E0", "Arsenal", "Chelsea", fetch=False)                 # warmed in the background
    assert f is not None and f["home"] == "Arsenal"
    assert calls == ["E0"]


def test_predict_soccer_infers_the_club_league_and_never_blocks(monkeypatch):
    from fastapi.testclient import TestClient
    import edge_api
    seen = []
    monkeypatch.setattr(lf, "match_form", lambda code, h, a, referee=None, fetch=True: seen.append((code, fetch)) or None)
    with TestClient(edge_api.app) as c:
        r = c.post("/predict-soccer", json={"home_team": "Arsenal", "away_team": "Chelsea", "home_odds": -110, "draw_odds": 240, "away_odds": 290}).json()
    assert seen == [("E0", False)]                 # league inferred from the club ratings, cache only
    assert r["markets"]["corners"]["league"] == "E0"
