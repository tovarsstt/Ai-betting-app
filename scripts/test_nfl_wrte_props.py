"""nfl_wrte_props: TD de WR/TE y recepcion larga desde play-by-play (sin red, datos sinteticos)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import nfl_wrte_props as w


def _play(game="G1", team="SF", rid="r1", name="A", yds=10, comp=1, td=0, home="SF", away="LAC", hs=24, as_=17):
    return dict(game_id=game, season=2025, week=1, season_type="REG", posteam=team, home_team=home, away_team=away,
                home_score=hs, away_score=as_, receiver_player_id=rid, receiver_player_name=name,
                pass_attempt=1, complete_pass=comp, receiving_yards=yds if comp else np.nan, pass_touchdown=td, two_point_attempt=0)


def test_build_games_aggregates_targets_catches_yards_long_and_td_per_player_game():
    pbp = pd.DataFrame([_play(yds=12), _play(yds=40, td=1), _play(comp=0), _play(rid="r2", name="B", yds=5)])
    g = w.build_games(pbp).set_index("player_id")
    a = g.loc["r1"]
    assert (a.tgt, a.rec, a.yds, a.long, a.td) == (3, 2, 52, 40, 1)
    assert g.loc["r2"].long == 5


def test_build_games_uses_final_score_of_the_receivers_own_team():
    pbp = pd.DataFrame([_play(team="SF", rid="r1"), _play(team="LAC", rid="r3", name="C")])
    g = w.build_games(pbp).set_index("player_id")
    assert g.loc["r1"].pts == 24 and g.loc["r3"].pts == 17


def test_build_games_ignores_playoffs_and_two_point_tries():
    p1 = _play(); p1["season_type"] = "POST"
    p2 = _play(rid="r9", name="Z"); p2["two_point_attempt"] = 1
    assert w.build_games(pd.DataFrame([p1, p2])).empty


def test_fit_logistic_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(40000), rng.normal(size=(40000, 2))]
    b = np.array([-1.0, 0.8, -0.5])
    y = (rng.random(40000) < 1 / (1 + np.exp(-X @ b))).astype(float)
    assert np.allclose(w.fit_logistic(X, y), b, atol=0.08)


def _games(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    pts = rng.integers(3, 45, n).astype(float); yds = np.clip(rng.gamma(3, 20, n), 0, 220)
    p = 1 / (1 + np.exp(-(-2.2 + 0.05 * (pts - 22) + 0.012 * (yds - 60))))
    td = (rng.random(n) < p).astype(float)
    return pd.DataFrame(dict(player_id="x", player="X", date=np.arange(n), pts=pts, yds=yds, tgt=6, td=td,
                             long=np.minimum(yds, rng.gamma(2, 12, n))))


def test_td_probability_rises_with_team_points_and_receiving_yards():
    m = w.fit_td(_games())
    lo = w.p_td(m, None, pts=np.array([10.0]), yds=np.array([30.0]))[0]
    hi = w.p_td(m, None, pts=np.array([34.0]), yds=np.array([110.0]))[0]
    assert hi > lo and 0 < lo < hi < 1


def test_td_ignores_player_history_by_default_because_it_did_not_help_out_of_sample():
    m = w.fit_td(_games())
    hist = pd.DataFrame(dict(pts=[24.0] * 16, yds=[70.0] * 16, td=[1.0] * 16))
    pts, yds = np.array([24.0]), np.array([70.0])
    assert w.p_td(m, hist, pts, yds)[0] == w.p_td(m, None, pts, yds)[0]


def test_player_history_shifts_td_probability_when_k_is_given_but_shrinks_small_samples():
    m = w.fit_td(_games())
    pts, yds = np.array([24.0]), np.array([70.0])
    base = w.p_td(m, None, pts, yds)[0]
    hist = lambda n: pd.DataFrame(dict(pts=[24.0] * n, yds=[70.0] * n, td=[1.0] * n))
    p2, p16 = w.p_td(m, hist(2), pts, yds, k=8)[0], w.p_td(m, hist(16), pts, yds, k=8)[0]
    assert base < p2 < p16 < 1.0


def test_long_reception_probability_is_zero_below_threshold_and_rises_with_yards():
    m = w.fit_long(_games(), 22)
    p = w.p_long(m, None, np.array([10.0, 21.0, 40.0, 150.0]))
    assert p[0] == 0 and p[1] == 0 and 0 < p[2] < p[3] <= 1


def test_long_reception_player_history_raises_probability_for_deep_threats():
    m = w.fit_long(_games(), 22)
    hist = pd.DataFrame(dict(yds=[60.0] * 12, long=[45.0] * 12))
    y = np.array([60.0])
    assert w.p_long(m, hist, y)[0] > w.p_long(m, None, y)[0]


def test_sample_draws_respect_the_probability_and_are_reproducible():
    p = np.full(200000, 0.3)
    a, b = w.draw(p, seed=5), w.draw(p, seed=5)
    assert (a == b).all() and abs(a.mean() - 0.3) < 0.005
