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
