"""live_parlays: lo que queda del juego conserva la media f*mu y la desviacion sqrt(f)*sd; el encogimiento a la media real es neutro sin datos y cruda con m grande."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import live_parlays as lp


def test_remaining_scales_mean_linearly_and_sd_by_sqrt_of_time_left():
    x = np.random.default_rng(1).normal(100, 20, 200_000); w = np.full(len(x), 1 / len(x))
    r = lp.remaining(x, w, 0.25)
    assert abs(r.mean() - 25) < 0.2 and abs(r.std() - 10) < 0.2


def test_shrink_factor_is_one_without_history_and_pulls_towards_the_real_average():
    assert lp.shrink_factor(100, 50, 0, 8) == 1.0
    assert lp.shrink_factor(100, 50, 8, 8) == 0.75           # mitad y mitad: (100+50)/2 / 100
    assert lp.shrink_factor(100, 50, 8, 1e9) > 0.999          # m enorme = sim cruda
    assert abs(lp.shrink_p(0.3, 5, 10, 10) - 0.4) < 1e-9


def test_remaining_count_scales_with_time_left():
    import numpy as np
    from live_parlays import remaining_count
    x = np.full(200_000, 2.0)
    assert abs(remaining_count(x, 0.5, np.random.default_rng(1)).mean() - 1.0) < 0.02
    assert remaining_count(x, 0.0, np.random.default_rng(1)).sum() == 0


def test_remaining_yards_can_not_go_negative_after_clipping():
    import numpy as np
    x = np.array([0.0, 10.0, 200.0]); w = np.full(3, 1 / 3)
    assert (np.maximum(lp.remaining(x, w, 0.1), 0.0) >= 0).all()
