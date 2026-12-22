import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nfl_elo as NE, nfl_slate_props as sp


def test_tilt_margin_hits_target_and_keeps_rows():
    rng = np.random.default_rng(1); X = np.c_[rng.normal(24, 9, 20000), rng.normal(21, 9, 20000), np.zeros(20000)]
    Y = NE.tilt_margin(X, 6.0)
    assert abs((Y[:, 0] - Y[:, 1]).mean() - 6.0) < 0.3 and Y.shape == X.shape
    assert set(map(tuple, Y[:50].round(6))) <= set(map(tuple, X.round(6)))


def test_blend_uses_both_inputs():
    a, b = NE.blend_target(0.0, 0.0), NE.blend_target(0.0, 10.0)
    assert b > a + 5


def test_expected_margin_home_field_and_neutral():
    R = {"AAA": 1600.0, "BBB": 1600.0}
    assert NE.expected_margin(R, "AAA", "BBB") > 1.5 and abs(NE.expected_margin(R, "AAA", "BBB", neutral=True)) < 1e-9


def test_props_calibration_scales_rec_yards_and_keeps_others():
    P = {"X.Rec recY": np.array([0.0, 40.0, 80.0]), "X.Qb passTD": np.array([1.0, 2.0])}
    out = sp.calibrate_props(P)
    assert out["X.Rec recY"].max() < 80.0 and (out["X.Rec recY"] >= 0).all()
    assert (out["X.Qb passTD"] == P["X.Qb passTD"]).all()


def _frame(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["game_id", "season", "week", "date", "home", "away", "hs", "as_", "loc"])


def test_ratings_asof_excludes_the_game_itself_and_later_ones():
    g = _frame([("a", 2026, 1, "2026-09-10", "AAA", "BBB", 30, 10, "Home"), ("b", 2026, 2, "2026-09-17", "AAA", "CCC", 24, 20, "Home"), ("c", 2026, 3, "2026-09-24", "BBB", "AAA", 3, 40, "Home")])
    R_all, _, w_all = NE.ratings(g); R_pre, _, w_pre = NE.ratings(g, asof="2026-09-24")
    assert w_all == 3 and w_pre == 2
    assert R_pre["AAA"] < R_all["AAA"] and "CCC" in R_pre                      # game c (AAA +37) is not in the pregame rating of game c
    R_only_a, _, _ = NE.ratings(g, asof="2026-09-17"); assert set(R_only_a) == {"AAA", "BBB"}


def test_week1_does_not_read_last_seasons_weeks_as_current(monkeypatch):
    import pandas as pd
    old = _frame([("x", 2025, w, "2026-01-0%d" % min(w, 9), "AAA", "BBB", 20, 10, "Home") for w in range(1, 9)])      # newest game ~ 11 months before today
    monkeypatch.setattr(NE, "_games", lambda *a, **k: old)
    R, cur, weeks = NE.ratings()
    assert cur == 2025 and weeks == 0                                           # layer stays off (MIN_WEEKS) instead of switching on with unregressed ratings
    fresh = old.assign(season=2026, date=(pd.Timestamp.today() - pd.Timedelta(days=3)).strftime("%Y-%m-%d"))
    monkeypatch.setattr(NE, "_games", lambda *a, **k: fresh)
    assert NE.ratings()[2] == 8


def test_games_loader_is_cached_per_file_state(tmp_path, monkeypatch):
    import gzip, pandas as pd
    cols = "game_id,season,season_type,week,game_date,home_team,away_team,total_home_score,total_away_score,location\n"
    f = tmp_path / "pbp_2026.csv.gz"
    with gzip.open(f, "wt") as fh: fh.write(cols + "g1,2026,REG,1,2026-09-10,AAA,BBB,10,3,Home\ng1,2026,REG,1,2026-09-10,AAA,BBB,17,3,Home\n")
    monkeypatch.setattr(NE, "NFLV", tmp_path); NE._games_cached.cache_clear()
    calls = []; real = pd.read_csv; monkeypatch.setattr(pd, "read_csv", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    a = NE._games((2026,)); b = NE._games((2026,))
    assert a is b and len(calls) == 1 and int(a.hs.iloc[0]) == 17
    with gzip.open(f, "wt") as fh: fh.write(cols + "g1,2026,REG,1,2026-09-10,AAA,BBB,31,3,Home\n")      # file changed -> reloaded
    assert int(NE._games((2026,)).hs.iloc[0]) == 31 and len(calls) == 2


def test_props_calibration_pulls_atd_toward_base_rate_and_keeps_binary():
    rng = np.random.default_rng(3); n = 20000
    P = {"A.Low ATD": (rng.random(n) < 0.03).astype(float), "B.High ATD": (rng.random(n) < 0.60).astype(float)}
    out = sp.calibrate_props(P)
    assert out["A.Low ATD"].mean() > P["A.Low ATD"].mean() + 0.02            # longshots were under-priced
    assert out["B.High ATD"].mean() < P["B.High ATD"].mean() - 0.04          # favorites were over-priced
    assert set(np.unique(out["B.High ATD"])) <= {0.0, 1.0}


def test_props_calibration_scales_receptions_down():
    P = {"X.Rec rec": np.array([2.0, 4.0, 6.0, 8.0])}
    assert sp.calibrate_props(P)["X.Rec rec"].mean() < 5.0


def test_atd_recalibration_adds_no_artificial_correlation_between_players():
    rng = np.random.default_rng(5); n = 200000
    P = {"A.One ATD": (rng.random(n) < 0.03).astype(float), "B.Two ATD": (rng.random(n) < 0.03).astype(float)}
    out = sp.calibrate_props(P); a, b = out["A.One ATD"], out["B.Two ATD"]
    assert abs((a * b).mean() - a.mean() * b.mean()) < 0.003                 # independent inputs stay independent (shared noise made this ~0.04)
