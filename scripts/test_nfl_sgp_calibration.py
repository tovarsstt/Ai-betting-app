"""analyze(): calibracion de props (data/nfl_props_calibration.json) y anclaje opcional al mercado (simulador mockeado, sin red)."""
import sys
import zlib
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
    monkeypatch.setattr(D, "p_over", lambda m, st, vals, line, imp, tot, **k: seen.append(line) or 0.4)
    monkeypatch.setattr(T, "missing_volume", lambda inj, team, logs, col: 10.0)
    T.analyze(_slip(REC), injuries=[{"team": "LAC", "player": "Someone Else", "status": "Out"}])
    assert seen and seen[0] < 60.5                                  # P(f * yards > 60.5) is asked as P(yards > 60.5 / f)


def test_set_binary_mean_hits_target_and_keeps_rows_binary_and_nested():
    a = (np.random.default_rng(1).random(40000) < 0.4).astype(float)
    for q in (0.25, 0.55):
        b = T.set_binary_mean(a, q)
        assert set(np.unique(b)) <= {0.0, 1.0} and abs(b.mean() - q) < 0.01
    assert T.set_binary_mean(a, 0.2)[a == 0].sum() == 0          # thinning never creates a TD where the script had none


def test_set_binary_mean_treats_multi_td_games_as_one_scored_game():
    a = np.random.default_rng(2).choice([0, 1, 2], size=40000, p=[0.6, 0.3, 0.1]).astype(float)
    b = T.set_binary_mean(a, 0.5)
    assert abs(b.mean() - 0.5) < 0.01 and set(np.unique(b)) <= {0.0, 1.0}


def test_anchor_td_reaches_the_direct_probability_even_after_calibrate_stats():
    # calibrate_stats thins/adds rows with the seed crc32(key); anchor_td must not reuse that stream or it would pick the very same rows and not move the mean
    key = "Jaxon Smith-Njigba|td"
    a = (np.random.default_rng(3).random(20000) < 0.60).astype(float)
    st = T.calibrate_stats({key: a}, {key: {"stat": "wrte_td"}})
    b = T.set_binary_mean(st[key], 0.40, zlib.crc32((key + "|direct").encode()))
    assert abs(b.mean() - 0.40) < 0.01


def test_anchor_live_margin_hits_the_state_distribution_and_keeps_ranks():
    rng = np.random.default_rng(4)
    M = rng.normal(2.0, 9.0, 30000).round()
    A = T.anchor_live_margin(M, -6.0, 10.0)
    assert abs(A.mean() + 6.0) < 0.3 and abs(A.std() - 10.0) < 0.4 and (A != 0).all()
    hi = M > np.quantile(M, 0.9)
    assert A[hi].min() >= np.quantile(A, 0.85)          # rows that were blow-outs stay blow-outs


def test_live_remaining_keeps_ranks_and_follows_the_fitted_mean():
    rng = np.random.default_rng(5)
    rem_sim = rng.gamma(2.0, 20.0, 20000)
    out = T.live_remaining(rem_sim, 0.5, 80.0, 30.0, "recY")
    P = T._LIVE_PROPS["recY"]["0.5"]
    m = P["coef"][0] * 0.5 * 80.0 + P["coef"][1] * 30.0
    assert out.mean() == pytest.approx(m * np.mean(P["z"]), rel=0.03)
    top = rem_sim > np.quantile(rem_sim, 0.95)
    assert out[top].min() >= np.quantile(out, 0.9)


def test_live_remaining_late_in_the_game_is_mostly_small():
    # with 1/8 of the game left a receiver projected for 80 rarely adds another 40 (pbp 2025-26: about 0.14)
    out = T.live_remaining(np.random.default_rng(6).gamma(2.0, 5.0, 20000), 0.125, 80.0, 40.0, "recY")
    assert (out > 40).mean() < 0.2 and (out > 10).mean() < 0.55


def test_live_remaining_follows_the_score_late_in_the_game():
    # pbp 2022-26: up 9+ with 1/8 left a receiver adds far less, a back up 4-8 runs more (clock killing)
    rem = np.random.default_rng(7).gamma(2.0, 5.0, 20000)
    rec_base = T.live_remaining(rem, 0.125, 80.0, 40.0, "recY")
    rec_up = T.live_remaining(rem, 0.125, 80.0, 40.0, "recY", lead=14)
    rec_down = T.live_remaining(rem, 0.125, 80.0, 40.0, "recY", lead=-6)
    assert rec_up.mean() < 0.6 * rec_base.mean() and rec_down.mean() > 1.2 * rec_base.mean()
    rush_up = T.live_remaining(rem, 0.125, 80.0, 40.0, "rushY", lead=5)
    assert rush_up.mean() > 1.2 * T.live_remaining(rem, 0.125, 80.0, 40.0, "rushY").mean()
    assert T.lead_bucket(-9) == 0 and T.lead_bucket(-8) == 1 and T.lead_bucket(0) == 3 and T.lead_bucket(3) == 4 and T.lead_bucket(9) == 6


def test_td_clock_runs_faster_late_in_the_game():
    assert T.td_time_factor(0.125) > T.td_time_factor(0.5) and 0.8 < T.td_time_factor(0.5) < 1.2


def test_anchor_live_margin_can_use_an_empirical_sample():
    rng = np.random.default_rng(3)
    M = rng.normal(0, 10, 5000)
    sample = np.array([-5.0] * 70 + [-12.0] * 20 + [2.0] * 10)
    A = T.anchor_live_margin(M, 0.0, 1.0, sample=sample)
    assert set(np.unique(A)) <= {-5.0, -12.0, 2.0}
    assert abs((A == -12.0).mean() - 0.2) < 0.01 and abs((A == 2.0).mean() - 0.1) < 0.01
    assert A[M < np.quantile(M, 0.15)].max() == -12.0                     # lowest sim margins map to the lowest sample values


def test_anchor_td_moves_rb_touchdown_legs_to_the_direct_model(monkeypatch):
    import pandas as pd
    import nfl_prop_direct as D
    rb = pd.DataFrame([("rb1", 2025, w, 18, 3, int(w % 2 == 0)) for w in range(1, 15)], columns=["player_id", "season", "week", "car", "tgt", "td"])
    monkeypatch.setattr(D, "load", lambda: {"tdRB": {"b": [-1.5, 0.25, 1.2, 0.26, 0.38]}})
    key = "Kenneth Walker III|td"
    st = {key: (np.random.default_rng(5).random(20000) < 0.7).astype(float)}
    pmap = {key: {"stat": "td", "team": "SEA", "car_key": "Kenneth Walker III|carries"}, "Kenneth Walker III|carries": {"pid": "rb1", "stat": "car"}}
    out, info = T.anchor_td(st, pmap, -3.0, 44.0, "PHI", pd.DataFrame(columns=["player_id", "season", "week", "tgt", "td"]), rb=rb)
    flags, car6, tgt6 = D.rb_td_history(rb, "rb1")
    p = D.p_rb_td(D.load()["tdRB"], flags, car6, tgt6, 44.0 / 2 + 3.0 / 2)
    assert info[key] == pytest.approx(p, abs=1e-4) and abs(out[key].mean() - p) < 0.01


def test_player_yardage_leg_gets_the_players_usage(monkeypatch):
    import nfl_prop_direct as D
    got = []
    monkeypatch.setattr(D, "p_over", lambda m, st, vals, line, imp, tot, usage=None: got.append(usage) or 0.4)
    T.analyze(_slip(REC))
    assert got and got[0] is not None and 0 < got[0]["snap_pct_last"] <= 1 and got[0]["tgt_share_p6"] > 0


def test_usage_kw_is_empty_when_the_logs_have_no_snap_counts():
    import pandas as pd
    import nfl_prop_direct as D
    logs = pd.DataFrame({"player_id": ["a"] * 3, "season": 2026, "week": [1, 2, 3], "targets": 5})
    assert T._usage_kw(D, logs, "a") == {} and T._usage_kw(D, None, "a") == {} and T._usage_kw(D, logs, None) == {}


def test_anchor_td_passes_usage_to_both_touchdown_models(monkeypatch):
    import pandas as pd
    import nfl_prop_direct as D
    seen = {}
    monkeypatch.setattr(D, "load", lambda: {"tdRB": {}, "tdWR": {}})
    monkeypatch.setattr(D, "p_rb_td", lambda m, f, c, t, imp, usage=None: seen.update(rb=usage) or 0.4)
    monkeypatch.setattr(D, "p_td", lambda m, f, t, imp, usage=None: seen.update(wr=usage) or 0.3)
    logs = pd.DataFrame([(pid, 2025, w, 0.8, 0.2, 0.5, 5.0) for pid in ("rb1", "wr1") for w in range(1, 9)], columns=["player_id", "season", "week", "snap_pct", "tgt_share", "car_share", "attempts"])
    rb = pd.DataFrame([("rb1", 2025, w, 18, 3, 0) for w in range(1, 9)], columns=["player_id", "season", "week", "car", "tgt", "td"])
    wr = pd.DataFrame([("wr1", 2025, w, 6, 0) for w in range(1, 9)], columns=["player_id", "season", "week", "tgt", "td"])
    st = {"A|td": np.ones(100), "B|td": np.ones(100)}
    pmap = {"A|td": {"stat": "td", "team": "SEA", "car_key": "A|carries"}, "A|carries": {"pid": "rb1", "stat": "car"}, "B|td": {"stat": "wrte_td", "team": "SEA", "yds_key": "B|yds"}, "B|yds": {"pid": "wr1", "stat": "val"}}
    T.anchor_td(st, pmap, 0.0, 44.0, "SEA", wr, rb=rb, logs=logs)
    assert seen["rb"]["snap_pct_p6"] == pytest.approx(0.8) and seen["wr"]["tgt_share_p6"] == pytest.approx(0.2)
