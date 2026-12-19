"""analyze(): calibracion de props (data/nfl_props_calibration.json) y anclaje opcional al mercado (simulador mockeado, sin red)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sgp_ticket as T
import nfl_wrte_props as W

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not (W.GAMES_FILE.exists() and (ROOT / "data" / "nfl_player_logs.parquet").exists()), reason="faltan data/*.parquet")


@pytest.fixture(autouse=True)
def fake_sim(monkeypatch):
    rng = np.random.default_rng(0)
    H = rng.poisson(22, 30000).astype(float); A = rng.poisson(26, 30000).astype(float)
    monkeypatch.setattr(T.ns, "simulate_matchup", lambda *a, **k: {"status": "OK", "_arrays": (H - A, H + A), "ot_rate": 0.0})


def _slip(*legs):
    body = "\n".join(legs)
    return f"Multi apuesta del mismo partido ({len(legs)}\nLos Angeles Chargers - San Francisco 49ers\n{body}\nCuotas 10,00 Apuesta 10.00000000 Pago 0.00000000\n"


REC = "Sobre 60.5 Yardas de recepción\nQuentin Johnston"
SPREAD = "Los Angeles Chargers (-3.5)\nHándicap (incl. prórroga)"
TD = "Sobre 0.5 Touchdown en cualquier momento\nGeorge Kittle"


def test_props_calibration_shrinks_receiving_yards_overs(monkeypatch):
    monkeypatch.setenv("NFL_PROPS_CAL", "0")
    raw = T.analyze(_slip(REC))["piernas"][0]["p"]
    monkeypatch.setenv("NFL_PROPS_CAL", "1")
    cal = T.analyze(_slip(REC))["piernas"][0]["p"]
    assert cal < raw - 0.02


def test_props_calibration_moves_anytime_td_probability_toward_the_fitted_curve(monkeypatch):
    monkeypatch.setenv("NFL_PROPS_CAL", "0")
    raw = T.analyze(_slip(TD))["piernas"][0]["p"]
    monkeypatch.setenv("NFL_PROPS_CAL", "1")
    cal = T.analyze(_slip(TD))["piernas"][0]["p"]
    logit = lambda p: np.log(p / (1 - p))
    a, b = T._props_cal()["ATD"]["a"], T._props_cal()["ATD"]["b"]
    assert cal == pytest.approx(1 / (1 + np.exp(-(a + b * logit(raw)))), abs=0.03)


def test_props_calibration_is_not_applied_in_live_mode(monkeypatch):
    live = {"start": None, "f_rem": 0.5, "now": {"Quentin Johnston": {"receiving_yards": 0.0}}}
    monkeypatch.setenv("NFL_PROPS_CAL", "0")
    raw = T.analyze(_slip(REC), live=live)["piernas"][0]["p"]
    monkeypatch.setenv("NFL_PROPS_CAL", "1")
    assert T.analyze(_slip(REC), live=live)["piernas"][0]["p"] == raw


def test_market_anchor_sets_the_script_means_and_keeps_scores_integer():
    out = T.analyze(_slip(SPREAD), market={"home_spread": -3.0, "total": 44.5})
    assert out["sim"]["margen_local_medio"] == pytest.approx(3.0, abs=0.05)
    assert out["sim"]["total_medio"] == pytest.approx(44.5, abs=0.05)
    assert out["mercado"] == {"home_spread": -3.0, "total": 44.5}


def test_market_anchor_is_off_by_default():
    out = T.analyze(_slip(SPREAD))
    assert out["sim"]["margen_local_medio"] == pytest.approx(-4.0, abs=0.2) and "mercado" not in out
