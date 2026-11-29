"""Guards against the two ways a backtest like this lies: seeing the future, and mixing up signs."""
import json

import numpy as np
import pandas as pd

import nfl_epa_lab as lab


def _season(n_weeks=14):
    teams = ["A", "B", "C", "D"]
    games, tg, qb = [], [], []
    rng = np.random.default_rng(1)
    for w in range(1, n_weeks + 1):
        for i, (h, a) in enumerate([(teams[w % 4], teams[(w + 1) % 4]), (teams[(w + 2) % 4], teams[(w + 3) % 4])]):
            gid = f"{w}_{i}"
            games.append({"game_id": gid, "season": 2020, "week": w, "home_team": h, "away_team": a, "location": "Home", "home_rest": 7, "away_rest": 7,
                          "roof": "outdoors", "home_qb_id": f"q{h}", "away_qb_id": f"q{a}", "result": 3.0})
            for off, d in ((h, a), (a, h)):
                tg.append({"game_id": gid, "posteam": off, "defteam": d, "mean": rng.normal(0, .1), "size": 60})
                qb.append({"game_id": gid, "posteam": off, "id": f"q{off}", "sum": rng.normal(0, 3), "size": 35})
    return lab.week_index(pd.DataFrame(games)), pd.DataFrame(tg), pd.DataFrame(qb)


def test_changing_a_game_never_changes_that_weeks_or_earlier_features():
    games, tg, qb = _season()
    base = lab.features(games, tg, qb, 10, 6.0)
    future = tg.copy()
    future.loc[future.game_id.isin(["12_0", "12_1", "13_0", "14_0"]), "mean"] += 5.0
    changed = lab.features(games, future, qb, 10, 6.0)
    early = base.week <= 12
    assert np.allclose(base[early].epa_margin, changed[early].epa_margin)
    assert not np.allclose(base[~early].epa_margin, changed[~early].epa_margin)


def test_lag_two_hides_the_previous_week():
    games, tg, qb = _season()
    last_week = tg.copy()
    last_week.loc[last_week.game_id.isin(["13_0", "13_1"]), "mean"] += 5.0
    a, b = lab.features(games, tg, qb, 10, 6.0, lag=2), lab.features(games, last_week, qb, 10, 6.0, lag=2)
    assert np.allclose(a[a.week == 14].epa_margin, b[b.week == 14].epa_margin)


def test_openers_are_converted_to_home_expected_margin(tmp_path):
    odds = {"provider": "X", "open_home_spread": "-3.5", "close_home_spread": "+1", "open_home_spread_price": 1.9, "open_away_spread_price": 1.9,
            "open_total": "44.5", "close_total": "45"}
    f = tmp_path / "o.jsonl"
    f.write_text(json.dumps({"game_id": "g", "odds": [odds]}))
    row = lab.parse_openers(str(f)).iloc[0]
    assert (row.open, row.espn_close) == (3.5, -1.0)       # home favoured by 3.5 at open, home underdog by 1 at close


def test_timing_signal_needs_two_points_and_points_the_right_way():
    assert lab.timing_signal(4.0, 3.0) == "sin señal"
    assert "LOCAL" in lab.timing_signal(6.0, 3.0) and "VISITA" in lab.timing_signal(0.0, 3.0)
