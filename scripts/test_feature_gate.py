"""feature_gate.form: the value BEFORE a game must not contain that game (no look-ahead) and starts at the league mean."""
import sys
from pathlib import Path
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
