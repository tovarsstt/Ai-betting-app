"""nfl_sgp.simulate con TD de WR/TE y recepcion larga (usa data/ del repo; sin red)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sgp as S
import nfl_sgp_ticket as T
import nfl_wrte_props as W

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not (W.GAMES_FILE.exists() and (ROOT / "data" / "nfl_player_logs.parquet").exists()), reason="faltan data/*.parquet")
H, A = "LAC", "SF"
N = 40000


@pytest.fixture(scope="module")
def run():
    logs = pd.read_parquet(ROOT / "data" / "nfl_player_logs.parquet")
    rng = np.random.default_rng(0)
    M = rng.normal(-6, 13, N).round(); Tt = (rng.normal(48, 10, N).round() // 2 * 2 + (M % 2))   # margen y total con la misma paridad -> puntos enteros
    def mk(name, col, hint, label=None):
        p, e = T.build_player(name, col, hint, H, A, logs); assert p, e
        p["name"] = label or name; p["_label"] = name; return p
    kit, dee, blk = mk("George Kittle", "receiving_yards", "WR"), mk("Deebo Samuel Sr.", "receiving_yards", "WR"), mk("Kaelon Black", "carries", "RB", "Black|car")
    byd = mk("Kaelon Black", "rushing_yards", "RB", "Black|rush")
    pl = [kit, dee, blk, byd,
          {"name": "Kittle|td", "_label": "George Kittle", "team": A, "role": "WR2", "stat": "wrte_td", "yds_key": kit["name"], "log": [], "log_exp": (0, 0), "n_log": 0, "pos": "TE", "_k": []},
          {"name": "Deebo|td", "_label": "Deebo", "team": A, "role": "WR2", "stat": "wrte_td", "yds_key": dee["name"], "log": [], "log_exp": (0, 0), "n_log": 0, "pos": "WR", "_k": []},
          {"name": "Black|td", "_label": "Kaelon Black", "team": A, "role": "RB", "stat": "td", "car_key": "Black|car", "log": [], "log_exp": (0, 0), "n_log": 0, "pos": "RB", "_k": []},
          {"name": "Kittle|long", "_label": "George Kittle", "team": A, "role": "WR2", "stat": "long", "yds_key": kit["name"], "L": 23, "pid": kit["pid"], "log": [], "log_exp": (0, 0), "n_log": 0, "pos": "TE", "_k": []}]
    return S.simulate(pl, script=(M, Tt), home_team=H, seed=3), pl


def test_wrte_td_and_long_legs_are_binary_and_long_needs_the_yards(run):
    r, _ = run
    st = r["stats"]
    assert set(np.unique(st["Kittle|td"])) <= {0.0, 1.0} and set(np.unique(st["Kittle|long"])) <= {0.0, 1.0}
    assert (st["Kittle|long"][st["George Kittle"] < 23] == 0).all()
    assert 0.15 < st["Kittle|td"].mean() < 0.6 and 0.2 < st["Kittle|long"].mean() < 0.6


def test_teammates_who_score_in_the_same_game_are_not_more_likely_than_the_independent_model_says(run):
    r, pl = run
    st = r["stats"]
    p_k, p_d = st["Kittle|td"].mean(), st["Deebo|td"].mean()
    both = float((st["Kittle|td"] * st["Deebo|td"]).mean())
    assert both <= min(p_k, p_d) and both < 1.6 * p_k * p_d      # comparten guion pero compiten por los mismos TD


def test_a_player_with_no_teammate_td_leg_keeps_the_marginal_of_the_independent_model():
    logs = pd.read_parquet(ROOT / "data" / "nfl_player_logs.parquet")
    rng = np.random.default_rng(1)
    M = rng.normal(-6, 13, N).round(); Tt = (rng.normal(48, 10, N).round() // 2 * 2 + (M % 2))
    kit, e = T.build_player("George Kittle", "receiving_yards", "WR", H, A, logs); assert kit, e
    kit["name"] = "Kittle"
    td = {"name": "K|td", "_label": "George Kittle", "team": A, "role": "WR2", "stat": "wrte_td", "yds_key": "Kittle", "log": [], "log_exp": (0, 0), "n_log": 0, "pos": "TE", "_k": []}
    r = S.simulate([kit, td], script=(M, Tt), home_team=H, seed=3)
    own = (Tt - M) / 2
    expect = float(W.p_td(W.load()["td"], None, own, r["stats"]["Kittle"]).mean())
    assert abs(r["stats"]["K|td"].mean() - expect) < 0.01
