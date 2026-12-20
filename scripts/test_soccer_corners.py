"""Corners: negative binomial fit on 16,856 matches (football-data.co.uk 2019-27, six leagues), league + closing-price features.
The old proxy (total = 3.57 x goal lambdas, Poisson) was worse than a coin on totals: test 2024-27 log-loss over 9.5 0.7277 (coin 0.693),
fitted model 0.6853. Total corners barely move with the goal total (quintile where the proxy said 7.9 had 9.2, where it said 12.1 had 10.3)."""
import math

import numpy as np
import pandas as pd
import pytest

import soccer_markets as sm


def test_total_corners_barely_move_with_the_goal_total():
    lo, hi = sm.estimate_corners(1.0, 1.0), sm.estimate_corners(2.0, 2.0)
    # doubling the goal lambdas: the proxy said 2.0x corners; real quintiles 2.2 -> 3.4 expected goals went 9.21 -> 10.27 corners
    assert hi["expected_total_corners"] / lo["expected_total_corners"] < 1.35


def test_the_favourite_earns_more_corners():
    c = sm.estimate_corners(2.2, 0.8)
    assert c["team"]["home"]["expected"] > c["team"]["away"]["expected"] + 2


def test_lines_are_probabilities_and_monotonic():
    c = sm.estimate_corners(1.5, 1.1)
    overs = [c["lines"][k]["over"] for k in ("8.5", "9.5", "10.5", "11.5")]
    assert overs == sorted(overs, reverse=True)
    assert all(c["lines"][k]["over"] + c["lines"][k]["under"] == pytest.approx(1, abs=1e-3) for k in c["lines"])
    assert 0.4 < c["lines"]["9.5"]["over"] < 0.62
    for side in ("home", "away"):
        t = [c["team"][side][k]["over"] for k in ("3.5", "4.5", "5.5")]
        assert t == sorted(t, reverse=True)


def test_league_effect_and_aliases():
    e0, sp = sm.estimate_corners(1.5, 1.1, league="E0"), sm.estimate_corners(1.5, 1.1, league="SP1")
    assert e0["expected_total_corners"] > sp["expected_total_corners"]
    assert sm.estimate_corners(1.5, 1.1, league="soccer_epl") == e0
    pooled = sm.estimate_corners(1.5, 1.1, league="unknown league")
    assert pooled["league"] is None
    assert sp["expected_total_corners"] <= pooled["expected_total_corners"] <= e0["expected_total_corners"]


def test_negative_binomial_pmf():
    p = [sm._nb_pmf(k, 5.0, 10.0) for k in range(80)]
    assert sum(p) == pytest.approx(1.0)
    mean = sum(k * q for k, q in enumerate(p))
    var = sum((k - mean) ** 2 * q for k, q in enumerate(p))
    assert mean == pytest.approx(5.0, abs=1e-6)
    assert var == pytest.approx(5.0 + 25.0 / 10.0, abs=1e-4)


def test_builder_recovers_known_parameters(tmp_path):
    import build_soccer_corners_model as b
    rng = np.random.default_rng(0)
    n = 6000
    ph = rng.uniform(0.15, 0.75, n); pa = (1 - ph) * rng.uniform(0.35, 0.65, n); pd_ = 1 - ph - pa
    po = rng.uniform(0.35, 0.7, n)
    x1, x2 = np.log(ph / pa), np.log(po / (1 - po))
    def draw(a, bb, r):
        mu = np.exp(a + bb[0] * x1 + bb[1] * x2 + bb[2] * np.abs(x1))
        return rng.negative_binomial(r, r / (r + mu))
    hc, ac = draw(1.62, [0.17, 0.12, -0.05], 13.0), draw(1.42, [-0.16, 0.12, -0.05], 12.0)
    for lg in ("E0", "SP1"):
        pd.DataFrame({"Date": "01/01/2024", "HomeTeam": "A", "AwayTeam": "B", "HC": hc, "AC": ac,
                      "PSCH": 1 / ph, "PSCD": 1 / pd_, "PSCA": 1 / pa, "PC>2.5": 1 / po, "PC<2.5": 1 / (1 - po)}).to_csv(tmp_path / f"{lg}_2324.csv", index=False)
    P = b.build(str(tmp_path))
    assert P["home"]["b"] == pytest.approx([0.17, 0.12, -0.05], abs=0.03)
    assert P["away"]["b"] == pytest.approx([-0.16, 0.12, -0.05], abs=0.03)
    assert P["home"]["a"]["E0"] == pytest.approx(1.62, abs=0.03)
    assert math.log(P["home"]["r"]) == pytest.approx(math.log(13.0), abs=0.25)
    assert P["n"] == 2 * n


def test_endpoints_pass_the_league_to_the_corners_model(monkeypatch):
    from fastapi.testclient import TestClient
    import edge_api
    import soccer_league_form as lf
    monkeypatch.setattr(lf, "league_frame", lambda code, **k: (_ for _ in ()).throw(RuntimeError("no network in tests")))
    c = TestClient(edge_api.app)
    fb = c.post("/full-board", json={"home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9, "league": "soccer_epl"}).json()
    assert fb["corners_proxy"]["league"] == "E0"
    assert fb["corners_proxy"]["method"] == "negative_binomial_fit"
    ps = c.post("/predict-soccer", json={"home_team": "A", "away_team": "B", "home_odds": -110, "draw_odds": 240, "away_odds": 290, "league": "SP1"}).json()
    assert ps["markets"]["corners"]["league"] == "SP1"
    assert c.post("/full-board", json={"home_odds": 2.0, "draw_odds": 3.6, "away_odds": 3.9}).json()["corners_proxy"]["league"] is None
