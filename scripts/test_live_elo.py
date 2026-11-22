import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import live_elo as LE, nfl_elo as NE

R = {"HOM": 1600.0, "AWY": 1500.0}          # Elo says home by ~(100+48)/25 = 5.9


def _sims(mean_rem, n=20000, seed=3):
    rng = np.random.default_rng(seed)
    h = rng.normal(12 + mean_rem / 2, 7, n).round() + 7; a = rng.normal(12 - mean_rem / 2, 7, n).round() + 7     # final points with +7 / +7 already banked
    return np.c_[h, a, np.zeros(n)]


def test_inactive_before_min_weeks_and_near_the_end():
    X = _sims(0.0)
    Y, i = LE.live_tilt(X, "HOM", "AWY", 0.0, 3000, R=R, weeks=NE.MIN_WEEKS - 1); assert Y is X and not i["active"]
    Y, i = LE.live_tilt(X, "HOM", "AWY", 0.0, 60, R=R, weeks=10); assert Y is X and not i["active"]


def test_pulls_toward_elo_when_sim_is_flat():
    X = _sims(0.0)                                   # bare sim: dead even from here
    Y, i = LE.live_tilt(X, "HOM", "AWY", 0.0, 3600, R=R, weeks=10)
    m0, m1 = (X[:, 0] - X[:, 1]).mean(), (Y[:, 0] - Y[:, 1]).mean()
    assert i["active"] and m1 > m0 + 1.5 and abs(m1 - i["target_final_margin"]) < 0.35
    assert ((Y[:, 0] - Y[:, 1]) > 0).mean() > ((X[:, 0] - X[:, 1]) > 0).mean()


def test_correction_shrinks_as_the_clock_runs():
    X = _sims(0.0); gaps = []
    for gsec in (3600, 1800, 600):
        Y, _ = LE.live_tilt(X, "HOM", "AWY", 0.0, gsec, R=R, weeks=10); gaps.append(abs((Y[:, 0] - Y[:, 1]).mean() - (X[:, 0] - X[:, 1]).mean()))
    assert gaps[0] > gaps[1] > gaps[2]


def test_current_margin_is_respected():
    X = _sims(-1.0)                                  # home trailing in the sim's remaining play
    Y, i = LE.live_tilt(X, "HOM", "AWY", 10.0, 900, R=R, weeks=10)
    assert i["target_final_margin"] > 5 and abs((Y[:, 0] - Y[:, 1]).mean() - i["target_final_margin"]) < 0.35


def test_rows_stay_consistent_with_the_original_sims():
    X = _sims(0.0); Y, _ = LE.live_tilt(X, "HOM", "AWY", 0.0, 3000, R=R, weeks=10)
    assert Y.shape == X.shape and set(map(tuple, Y[:40].round(6))) <= set(map(tuple, X.round(6)))
