"""nfl_prop_direct: P(over) por jugador desde su bitacora (media 17, media 5, juegos, guion del partido) con la distribucion real de y/pred."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_prop_direct as D


def _logs(seed=0, n_players=60):
    rng = np.random.default_rng(seed); rows = []
    for p in range(n_players):
        mu = rng.uniform(30, 90)
        for season in (2023, 2024, 2025):
            for week in range(1, 18):
                rows.append((f"p{p}", "WR", season, week, f"T{p % 8}", max(0.0, rng.gamma(4, mu / 4)), rng.integers(3, 12), 0, 0, 0, 0, 1.5, 44.0))
    return pd.DataFrame(rows, columns=["player_id", "position", "season", "week", "team", "receiving_yards", "targets", "carries", "rushing_yards", "attempts", "passing_yards", "exp_own", "total_line"])


@pytest.fixture(scope="module")
def model():
    return D.fit(_logs())


def test_p_over_falls_as_the_line_rises(model):
    vals = [70.0, 55, 80, 60, 75, 65, 90, 50]
    ps = [D.p_over(model, "recY", vals, L, 22.0, 44.0) for L in (30, 50, 70, 90, 120)]
    assert all(a > b for a, b in zip(ps, ps[1:])) and ps[0] > 0.8 and ps[-1] < 0.2


def test_a_line_at_the_players_typical_output_is_near_a_coin_flip(model):
    vals = [60.0] * 12
    assert 0.3 < D.p_over(model, "recY", vals, 60.0, 22.0, 44.0) < 0.6


def test_more_recent_form_moves_the_estimate(model):
    hot = D.p_over(model, "recY", [120.0, 110, 100, 40, 40, 40, 40, 40], 60.0, 22.0, 44.0)
    cold = D.p_over(model, "recY", [40.0, 40, 40, 40, 40, 120, 110, 100], 60.0, 22.0, 44.0)
    assert hot > cold


def test_model_roundtrips_through_json(model):
    assert D.p_over(json.loads(json.dumps(model)), "recY", [60.0] * 10, 55.0, 22.0, 44.0) == pytest.approx(D.p_over(model, "recY", [60.0] * 10, 55.0, 22.0, 44.0))


def test_too_few_games_gives_no_estimate(model):
    assert D.p_over(model, "recY", [60.0, 70.0], 55.0, 22.0, 44.0) is None
