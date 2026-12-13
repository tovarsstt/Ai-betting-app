"""feature_gate.form: the value BEFORE a game must not contain that game (no look-ahead) and starts at the league mean."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import feature_gate as fg


def _tg(vals):
    return pd.DataFrame({"team": "DET", "side": "off", "season": 2026, "week": range(1, len(vals) + 1), "epa_pass": vals})


def test_form_starts_at_league_mean_and_never_sees_the_current_game():
    f = fg.form(_tg([0.0, 10.0, -10.0]), ["epa_pass"]).sort_values("week")
    assert abs(f.epa_pass.iloc[0] - 0.0) < 1e-9   # before game 1: only the prior (first week's own mean = 0)
    assert abs(f.epa_pass.iloc[1] - 0.0) < 1e-9   # before game 2: game 1 (=0) seen, game 2 (=10) NOT seen
    changed = fg.form(_tg([0.0, 999.0, -10.0]), ["epa_pass"]).sort_values("week")
    assert abs(changed.epa_pass.iloc[1] - f.epa_pass.iloc[1]) < 1e-9   # changing game 2 does not move the pre-game 2 value


def test_hgb_does_not_invent_signal_on_pure_noise_and_reports_its_model():
    rng = np.random.default_rng(3)
    n = 900
    D = pd.DataFrame({"season": np.repeat([2022, 2023, 2024], n // 3), "div": rng.integers(0, 2, n), "d_rest": rng.normal(size=n), "err_margin": rng.normal(0, 13, n)})
    r = fg.evaluate(D, ["DESCANSO"], "err_margin", folds=((2023, (2024,)),), model="hgb")[0]
    assert r["modelo"] == "hgb"
    assert r["IC90"][0] <= 0 <= r["IC90"][1] or r["delta_mse"] >= 0   # ruido puro: no puede ganarle al mercado de forma significativa
