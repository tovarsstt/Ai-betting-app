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
    monkeypatch.setenv("NFL_PROP_DIRECT", "0")
    monkeypatch.setenv("NFL_PROPS_CAL", "0")
    raw = T.analyze(_slip(REC))["piernas"][0]["p"]
    monkeypatch.setenv("NFL_PROPS_CAL", "1")
    cal = T.analyze(_slip(REC))["piernas"][0]["p"]
    assert cal < raw - 0.02


def test_props_calibration_moves_anytime_td_probability_toward_the_fitted_curve(monkeypatch):
    monkeypatch.setenv("NFL_PROP_DIRECT", "0")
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


def test_market_anchor_gives_the_script_the_market_distribution_with_key_numbers():
    M, Tt = np.random.default_rng(1).normal(-6, 13, 40000).round(), np.random.default_rng(2).normal(48, 10, 40000).round()
    M2, T2 = T.anchor_to_market(M, Tt, -3.0, 44.5)
    assert M2.mean() == pytest.approx(3.0, abs=0.3) and ((T2 > 44.5).mean() + 0.5 * (T2 == 44.5).mean()) == pytest.approx(0.5, abs=0.02)
    assert ((M2 > 3.0).mean() + 0.5 * (M2 == 3.0).mean()) == pytest.approx(0.5, abs=0.02)      # the home side covers its market line half the time
    assert (M2 == 3).mean() > 1.5 * (M2 == 2).mean()                                             # real NFL key number
    assert np.corrcoef(M, M2)[0, 1] > 0.95                                                        # rank order kept


def test_analyze_reports_the_market_it_was_anchored_to():
    out = T.analyze(_slip(SPREAD), market={"home_spread": -3.0, "total": 44.5})
    assert out["mercado"] == {"home_spread": -3.0, "total": 44.5} and out["sim"]["margen_local_medio"] == pytest.approx(3.0, abs=0.3)


def test_scale_to_prob_hits_the_target_marginal_and_keeps_order():
    x = np.random.default_rng(3).gamma(4, 15, 20000)
    for side, tgt in (("over", 0.35), ("under", 0.65)):
        y = T.scale_to_prob(x, 60.0, 0.35, side)
        assert ((y > 60).mean() if side == "over" else (y < 60).mean()) == pytest.approx(tgt, abs=0.002)
        assert np.corrcoef(x, y)[0, 1] > 0.999


def test_player_yardage_leg_takes_the_direct_per_player_probability(monkeypatch):
    import nfl_prop_direct as D
    monkeypatch.setattr(D, "p_over", lambda *a, **k: 0.20)
    out = T.analyze(_slip(REC))
    assert out["piernas"][0]["p"] == pytest.approx(0.20, abs=0.01) and list(out["p_directo_por_jugador"].values()) == [0.20]
    monkeypatch.setenv("NFL_PROP_DIRECT", "0")
    assert T.analyze(_slip(REC))["piernas"][0]["p"] != pytest.approx(0.20, abs=0.01)


def test_market_anchor_is_off_by_default():
    out = T.analyze(_slip(SPREAD))
    assert out["sim"]["margen_local_medio"] == pytest.approx(-4.0, abs=0.2) and "mercado" not in out


def _logs(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["player_id", "player_display_name", "team", "season", "week", "targets", "carries"])


def test_missing_volume_sums_recent_targets_of_out_teammates_only():
    rows = [("p1", "Ann Out", "LAC", 2026, w, 8, 0) for w in range(1, 9)] + [("p2", "Bob Quest", "LAC", 2026, w, 6, 0) for w in range(1, 9)] + [("p3", "Cy Other", "SF", 2026, w, 7, 0) for w in range(1, 9)]
    inj = [{"team": "LAC", "player": "Ann Out", "status": "Out"}, {"team": "LAC", "player": "Bob Quest", "status": "Questionable"}, {"team": "SF", "player": "Cy Other", "status": "Out"}]
    assert T.missing_volume(inj, "LAC", _logs(rows), "targets") == pytest.approx(8.0)
    assert T.missing_volume([], "LAC", _logs(rows), "targets") == 0.0


def test_absence_factor_is_one_without_absences_and_capped(monkeypatch):
    assert T.absence_factor("recY", 0.0) == 1.0
    f = T.absence_factor("recY", 8.0)
    assert 1.05 < f < 1.15 and T.absence_factor("recY", 500.0) == T._absence_cfg()["recY"]["cap"]


def test_out_teammates_raise_receiving_yards_overs(monkeypatch):
    monkeypatch.setenv("NFL_PROP_DIRECT", "0")
    base = T.analyze(_slip(REC))["piernas"][0]["p"]
    monkeypatch.setattr(T, "missing_volume", lambda inj, team, logs, col: 10.0)
    boosted = T.analyze(_slip(REC), injuries=[{"team": "LAC", "player": "Someone Else", "status": "Out"}])["piernas"][0]["p"]
    assert boosted > base + 0.01


def test_out_teammates_also_raise_the_direct_marginal(monkeypatch):
    seen = []
    import nfl_prop_direct as D
    monkeypatch.setattr(D, "p_over", lambda m, st, vals, line, imp, tot: seen.append(line) or 0.4)
    monkeypatch.setattr(T, "missing_volume", lambda inj, team, logs, col: 10.0)
    T.analyze(_slip(REC), injuries=[{"team": "LAC", "player": "Someone Else", "status": "Out"}])
    assert seen and seen[0] < 60.5                                  # P(f * yards > 60.5) is asked as P(yards > 60.5 / f)
