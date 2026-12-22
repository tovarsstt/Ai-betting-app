"""analyze(): TD en cualquier momento de WR/TE y recepcion mas larga en boletos (simulador mockeado, sin red)."""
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
    M = rng.normal(-6, 13, 30000).round(); Tt = rng.normal(48, 10, 30000).round() // 2 * 2 + (M % 2)
    monkeypatch.setattr(T.ns, "simulate_matchup", lambda *a, **k: {"status": "OK", "_arrays": (M, Tt), "ot_rate": 0.0})


def _slip(*legs):
    body = "\n".join(legs)
    return f"Multi apuesta del mismo partido ({len(legs)}\nLos Angeles Chargers - San Francisco 49ers\n{body}\nCuotas 10,00 Apuesta 10.00000000 Pago 0.00000000\n"


def test_receiver_anytime_td_and_longest_reception_are_modelled_not_skipped():
    out = T.analyze(_slip("Sobre 0.5 Touchdown en cualquier momento\nGeorge Kittle", "Sobre 22.5 Recepción más larga\nQuentin Johnston"))
    assert out["status"] == "OK" and len(out["piernas"]) == 2 and not out["avisos"]
    labels = " ".join(r["leg"] for r in out["piernas"])
    assert "anota TD" in labels and "recepcion mas larga >=23" in labels


def test_receiver_td_leg_is_not_confused_with_the_running_back_path():
    out = T.analyze(_slip("Sobre 0.5 Touchdown en cualquier momento\nGeorge Kittle", "Sobre 0.5 Touchdown en cualquier momento\nKaelon Black"))
    assert out["status"] == "OK" and len(out["piernas"]) == 2


def test_longest_reception_is_skipped_with_a_note_in_live_mode():
    out = T.analyze(_slip("Sobre 22.5 Recepción más larga\nQuentin Johnston", "Sobre 0.5 Touchdown en cualquier momento\nGeorge Kittle"), live={"start": None, "f_rem": 0.5})
    assert any("mas larga" in a for a in out["avisos"])


def test_rush_plus_receiving_yards_leg_is_modelled_and_sums_both_workloads():
    comb = T.analyze(_slip("Sobre 79.5 Yardas de carrera y recepción\nChristian McCaffrey"))
    solo = T.analyze(_slip("Sobre 79.5 Yardas por acarreo\nChristian McCaffrey"))
    assert comb["status"] == "OK" and not comb["avisos"] and len(comb["piernas"]) == 1
    assert comb["piernas"][0]["p"] > solo["piernas"][0]["p"] + 0.1


def test_live_rush_plus_receiving_leg_starts_from_what_the_player_already_has():
    live = {"start": None, "f_rem": 0.5, "now": {"Christian McCaffrey": {"rush_rec": 70.0}}}
    out = T.analyze(_slip("Sobre 79.5 Yardas de carrera y recepción\nChristian McCaffrey"), live=live)
    assert out["piernas"][0]["p"] > 0.5


def test_analyze_does_not_crash_when_a_leg_combination_has_zero_probability():
    live = {"start": None, "f_rem": 0.02, "now": {"Keenan Allen": {"receiving_yards": 0.0}, "George Kittle": {"receiving_yards": 0.0, "tds": 0.0}}}
    out = T.analyze(_slip("Sobre 150.5 Yardas de recepción\nKeenan Allen", "Sobre 120.5 Yardas de recepción\nGeorge Kittle", "Sobre 0.5 Touchdown en cualquier momento\nGeorge Kittle"), live=live)
    assert out["status"] == "OK" and out["P_conjunta"] == 0.0
