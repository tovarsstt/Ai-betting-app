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
    rng = np.random.default_rng(seed); extra = np.random.default_rng(seed + 100); rows = []        # extra columns draw from their own stream so the original columns stay as they were
    for p in range(n_players):
        mu = rng.uniform(30, 90)
        for season in (2023, 2024, 2025):
            for week in range(1, 18):
                yds = max(0.0, rng.gamma(4, mu / 4)); tg = rng.integers(3, 12)
                rows.append((f"p{p}", "WR", season, week, f"T{p % 8}", yds, tg, 0, 0, 0, 0, 1.5, 44.0, extra.binomial(int(tg), 0.65), extra.uniform(0.4, 1.0), tg / 30.0, 0.0))
    return pd.DataFrame(rows, columns=["player_id", "position", "season", "week", "team", "receiving_yards", "targets", "carries", "rushing_yards", "attempts", "passing_yards", "exp_own", "total_line", "receptions", "snap_pct", "tgt_share", "car_share"])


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


def test_player_history_is_recent_first_and_reports_prior_volume():
    logs = _logs(n_players=2)
    vals, vol6 = D.player_history(logs, "p0", "recY")
    g = logs[logs.player_id == "p0"].sort_values(["season", "week"], ascending=False)
    assert vals[0] == pytest.approx(g.receiving_yards.iloc[0]) and len(vals) == 17
    assert vol6 == pytest.approx(g.targets.head(6).mean())


def test_a_player_without_regular_volume_is_not_modelled():
    assert D.is_regular("recY", 6.0) and not D.is_regular("recY", 2.0)
    assert D.is_regular("rushY", 10.0) and not D.is_regular("rushY", 3.0)


def test_training_rows_never_use_the_predicted_games_own_volume():
    logs = _logs(n_players=5)
    base = D.build_base(logs, "recY")
    spiked = logs.copy(); spiked.loc[(spiked.season == 2025) & (spiked.week == 10), "targets"] = 0     # the game being predicted gets zero targets
    again = D.build_base(spiked, "recY")
    key = ["player_id", "season", "week"]
    m = base.merge(again, on=key, suffixes=("", "_b"))
    m = m[(m.season < 2025) | (m.week <= 10)]                                                  # later weeks legitimately see week 10 as history
    assert len(m) > 100 and (m.m17 == m.m17_b).all() and (m.v6 == m.v6_b).all()                 # features of week 10 are unchanged (only later weeks see it as history)


def _wrte(seed=0):
    rng = np.random.default_rng(seed); rows = []
    for p in range(80):
        rate = rng.uniform(0.05, 0.5)
        for season in (2023, 2024, 2025):
            for week in range(1, 18):
                rows.append((f"p{p}", season, week, rng.integers(2, 12), float(rng.random() < rate)))
    return pd.DataFrame(rows, columns=["player_id", "season", "week", "tgt", "td"])


def _ctx():
    return pd.DataFrame([(f"p{p}", s, w, 1.5, 44.0) for p in range(80) for s in (2023, 2024, 2025) for w in range(1, 18)], columns=["player_id", "season", "week", "exp_own", "total_line"])


def test_td_model_ranks_scorers_above_non_scorers_and_stays_a_probability():
    m = D.fit_td(_wrte(), _ctx())
    hot = D.p_td(m, [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1], 9.0, 25.0)
    cold = D.p_td(m, [0] * 12, 3.0, 19.0)
    assert 0.01 <= cold < hot <= 0.99


def test_td_history_returns_recent_games_first_and_tgt6():
    flags, tgt6 = D.td_history(_wrte(), "p3")
    w = _wrte(); w = w[w.player_id == "p3"].sort_values(["season", "week"], ascending=False)
    assert flags[0] == (w.td.iloc[0] >= 1) and len(flags) == 17 and tgt6 == pytest.approx(w.tgt.head(6).mean())


def test_td_needs_four_games_and_regular_targets():
    m = D.fit_td(_wrte(), _ctx())
    assert D.p_td(m, [1, 0], 9.0, 25.0) is None and D.p_td(m, [1, 0, 1, 0, 1], 1.0, 25.0) is None


def _rb(seed=1):
    rng = np.random.default_rng(seed); rows = []
    for p in range(80):
        rate, car = rng.uniform(0.15, 0.6), rng.uniform(6, 22)
        for season in (2023, 2024, 2025):
            for week in range(1, 18):
                rows.append((f"p{p}", season, week, rng.poisson(car), rng.poisson(2.5), int(rng.random() < rate)))
    return pd.DataFrame(rows, columns=["player_id", "season", "week", "car", "tgt", "td"])


def test_rb_td_model_ranks_workhorse_scorers_above_backups():
    m = D.fit_rb_td(_rb(), _ctx())
    hot = D.p_rb_td(m, [1, 1, 0, 1, 1, 0, 1, 1, 0, 1], 20.0, 3.0, 26.0)
    cold = D.p_rb_td(m, [0] * 10, 7.0, 1.0, 18.0)
    assert 0.01 <= cold < hot <= 0.99


def test_rb_td_needs_four_games_and_regular_carries():
    m = D.fit_rb_td(_rb(), _ctx())
    assert D.p_rb_td(m, [1, 0], 18.0, 3.0, 24.0) is None and D.p_rb_td(m, [1, 0, 1, 0, 1], 3.0, 3.0, 24.0) is None
    flags, car6, tgt6 = D.rb_td_history(_rb(), "p3")
    r = _rb(); r = r[r.player_id == "p3"].sort_values(["season", "week"], ascending=False)
    assert flags[0] == (r.td.iloc[0] >= 1) and len(flags) == 17 and car6 == pytest.approx(r.car.head(6).mean()) and tgt6 == pytest.approx(r.tgt.head(6).mean())


def _qb(attempts, yards):
    n = len(attempts)
    return pd.DataFrame({"player_id": "qb", "position": "QB", "season": 2026, "week": range(1, n + 1), "attempts": attempts, "passing_yards": yards})


def test_a_backup_turned_starter_is_projected_from_his_starts_not_his_relief_cameos():
    # oldest first: 5 starts of ~250 yards, then 6 relief cameos; his all-games volume says "not regular" and the cameos would drag the mean down
    logs = _qb([35, 33, 30, 34, 32, 2, 0, 3, 1, 0, 4], [260, 240, 250, 255, 245, 12, 0, 20, 5, 0, 30])
    vals, vol6 = D.player_history(logs, "qb", "passY")
    assert vals == [245.0, 255.0, 250.0, 240.0, 260.0]
    assert D.is_regular("passY", vol6)


def test_a_regular_starters_history_keeps_every_game():
    logs = _qb([35, 33, 30, 34, 32, 8, 31, 36], [260, 240, 250, 255, 245, 40, 230, 270])     # one early exit (8 attempts) inside a regular run
    vals, vol6 = D.player_history(logs, "qb", "passY")
    assert vals == [270.0, 230.0, 40.0, 245.0, 255.0, 250.0, 240.0, 260.0] and D.is_regular("passY", vol6)


def test_a_running_backs_receiving_yards_use_the_rb_model_not_the_wr_te_one():
    assert D.stat_for("receiving_yards", "RB") == "rbRecY"
    assert D.stat_for("receiving_yards", "WR") == "recY" and D.stat_for("receiving_yards", "TE") == "recY"
    assert D.stat_for("rushing_yards", "RB") == "rushY" and D.stat_for("passing_yards", "QB") == "passY"
    assert D.stat_for("receptions", "WR") is None


def test_the_rb_receiving_model_is_fitted_on_running_backs():
    logs = _logs(n_players=40)
    logs.loc[logs.player_id.isin([f"p{i}" for i in range(20)]), "position"] = "RB"
    m = D.fit(logs)
    assert m["rbRecY"]["n"] == len(D.build_base(logs, "rbRecY")) > 0 and m["recY"]["n"] == len(D.build_base(logs, "recY"))
    assert D.is_regular("rbRecY", 3.0) and not D.is_regular("rbRecY", 2.0)


# ---- 2026-12-22: recencia (ultimo juego, media de 3), uso (snaps, cuotas), dispersion por tramos de nivel, mercados de conteo ----------------------------------------------------------

def _usage_logs(seed=3):
    """yards de la semana t dependen del snap_pct de la semana t-1 (senal de uso real que el modelo debe aprender)."""
    rng = np.random.default_rng(seed); rows = []
    for p in range(80):
        snap = rng.uniform(0.4, 1.0)
        for season in (2023, 2024, 2025):
            for week in range(1, 18):
                prev = snap; snap = rng.uniform(0.4, 1.0)
                rows.append((f"p{p}", "WR", season, week, f"T{p % 8}", max(0.0, 20 + 90 * prev + rng.normal(0, 8)), 6, 0, 0, 0, 0, 1.5, 44.0, 4, snap, 0.2, 0.0))
    return pd.DataFrame(rows, columns=["player_id", "position", "season", "week", "team", "receiving_yards", "targets", "carries", "rushing_yards", "attempts", "passing_yards", "exp_own", "total_line", "receptions", "snap_pct", "tgt_share", "car_share"])


def test_recency_and_usage_features_only_use_games_before_the_predicted_one():
    logs = _logs(n_players=3)
    base = D.build_base(logs, "recY"); key = ["player_id", "season", "week"]
    spiked = logs.copy(); spiked.loc[(spiked.season == 2025) & (spiked.week == 10), ["receiving_yards", "snap_pct"]] = [500.0, 0.99]
    again = D.build_base(spiked, "recY")
    m = base.merge(again, on=key, suffixes=("", "_b")); m = m[(m.season < 2025) | (m.week <= 10)]
    for c in ("y_last", "y_m3", "snap_pct_last", "snap_pct_p6", "tgt_share_p6"):
        assert (m[c].fillna(-1) == m[c + "_b"].fillna(-1)).all(), c
    nxt = again[(again.player_id == "p0") & (again.season == 2025) & (again.week == 11)].iloc[0]       # week 11 sees week 10 as its last game
    assert nxt.y_last == pytest.approx(500.0) and nxt.snap_pct_last == pytest.approx(0.99)


def test_y_last_and_y_m3_are_the_previous_game_and_the_mean_of_the_previous_three():
    b = D.build_base(_logs(n_players=2), "recY"); g = _logs(n_players=2); g = g[g.player_id == "p0"].sort_values(["season", "week"]).reset_index(drop=True)
    r = b[(b.player_id == "p0") & (b.season == 2024) & (b.week == 9)].iloc[0]; i = g[(g.season == 2024) & (g.week == 9)].index[0]
    assert r.y_last == pytest.approx(g.receiving_yards[i - 1]) and r.y_m3 == pytest.approx(g.receiving_yards[i - 3:i].mean())


def test_new_count_and_td_markets_are_fitted_and_ordered():
    logs = _logs(); logs["attempts"] = 0
    m = D.fit(logs)
    assert "recN" in m and np.ndim(m["recN"]["z"]) == 2
    lo, hi = D.p_over(m, "recN", [3.0] * 12, 5.5, 22.0, 44.0), D.p_over(m, "recN", [3.0] * 12, 1.5, 22.0, 44.0)
    assert hi > lo


def test_dispersion_is_conditioned_on_the_predicted_level():
    m = D.fit(_logs())["recY"]
    assert np.ndim(m["z"]) == 2 and len(m["z"]) == D.Z_BINS and len(m["edges"]) == D.Z_BINS - 1 and list(m["edges"]) == sorted(m["edges"])


def test_usage_moves_the_estimate_when_it_carries_signal():
    m = D.fit(_usage_logs()); vals = [60.0] * 12
    hi = D.predict(m, "recY", vals, 22.0, 44.0, usage={"snap_pct_last": 0.95, "snap_pct_p6": 0.7, "tgt_share_p6": 0.2})
    lo = D.predict(m, "recY", vals, 22.0, 44.0, usage={"snap_pct_last": 0.45, "snap_pct_p6": 0.7, "tgt_share_p6": 0.2})
    assert hi > lo + 15


def test_missing_usage_is_neutral_not_an_error():
    m = D.fit(_usage_logs()); vals = [60.0] * 12
    none = D.predict(m, "recY", vals, 22.0, 44.0)
    nan = D.predict(m, "recY", vals, 22.0, 44.0, usage={"snap_pct_last": float("nan"), "snap_pct_p6": float("nan"), "tgt_share_p6": float("nan")})
    assert none == pytest.approx(nan) and none is not None


def test_a_model_saved_before_these_features_still_predicts():
    old = {"recY": {"b": [3.0, 0.5, 0.2, 0.1, 0.5, 0.1], "z": list(np.linspace(0.2, 2.2, 199)), "n": 10, "seasons": [2022, 2025]}}
    assert 0.0 < D.p_over(old, "recY", [60.0] * 10, 50.0, 22.0, 44.0) < 1.0 and D.predict(old, "recY", [60.0] * 10, 22.0, 44.0) > 1.0


def test_player_usage_reads_the_last_game_and_the_mean_of_the_last_six():
    logs = _logs(n_players=2); g = logs[logs.player_id == "p1"].sort_values(["season", "week"], ascending=False)
    u = D.player_usage(logs, "p1")
    assert u["snap_pct_last"] == pytest.approx(g.snap_pct.iloc[0]) and u["snap_pct_p6"] == pytest.approx(g.snap_pct.head(6).mean()) and u["tgt_share_p6"] == pytest.approx(g.tgt_share.head(6).mean())
    assert D.player_usage(logs.drop(columns=["snap_pct"]), "p1") is None and D.player_usage(logs, "nobody") is None


def test_wr_td_model_takes_usage_and_neutral_usage_matches_no_usage():
    ctx = _ctx().assign(snap_pct=np.random.default_rng(0).uniform(0.4, 1.0, 80 * 51), tgt_share=0.2)
    m = D.fit_td(_wrte(), ctx); assert m["uso"] == list(D.TD_USAGE) and len(m["uso_mu"]) == len(D.TD_USAGE)
    flags = [1, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    neutral = dict(zip(m["uso"], m["uso_mu"]))
    assert D.p_td(m, flags, 8.0, 24.0, usage=neutral) == pytest.approx(D.p_td(m, flags, 8.0, 24.0))
    assert D.p_td(m, flags, 8.0, 24.0, usage={"snap_pct_p6": 0.9, "snap_pct_last": 0.95, "tgt_share_p6": 0.3}) != pytest.approx(D.p_td(m, flags, 8.0, 24.0))


def test_rb_td_model_takes_usage_and_a_model_without_it_still_works():
    ctx = _ctx().assign(snap_pct=np.random.default_rng(1).uniform(0.3, 1.0, 80 * 51), tgt_share=0.1, car_share=0.5, attempts=0)
    m = D.fit_rb_td(_rb(), ctx); assert m["uso"] == list(D.RB_TD_USAGE)
    flags = [1, 0, 1, 0, 0, 1, 0, 1, 0, 0]; neutral = dict(zip(m["uso"], m["uso_mu"]))
    assert D.p_rb_td(m, flags, 15.0, 3.0, 24.0, usage=neutral) == pytest.approx(D.p_rb_td(m, flags, 15.0, 3.0, 24.0))
    old = {"b": [-1.5, 0.25, 1.2, 0.26, 0.38]}
    assert 0.01 <= D.p_rb_td(old, flags, 15.0, 3.0, 24.0, usage={"snap_pct_last": 0.9}) <= 0.99
