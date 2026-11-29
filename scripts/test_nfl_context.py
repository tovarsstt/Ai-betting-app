import pandas as pd

import nfl_context as nc
import nfl_trend_tests as nt


def test_tail_odds_use_only_games_with_a_similar_line():
    h = pd.DataFrame({"spread_line": [-4.5, -4.0, -5.0, 7.0], "result": [22, -3, -10, 30]})
    o = nc.tail_odds(h, -4.5)
    assert o["n"] == 3 and o["home_by_14"] == 1 / 3 and o["away_by_7"] == 1 / 3


def test_unplayed_game_gets_features_but_does_not_become_history():
    rows = [{"game_id": f"g{i}", "season": 2026, "week": i, "gameday": f"2026-09-{i:02d}", "home_team": "PIT", "away_team": "DEN", "location": "Home",
             "result": 7.0, "spread_line": 1.0, "home_qb_id": "h", "away_qb_id": "a", "home_rest": 7, "away_rest": 7} for i in range(1, 5)]
    rows += [{**rows[0], "game_id": "next", "week": 5, "gameday": "2026-09-20", "result": float("nan")},
             {**rows[0], "game_id": "later", "week": 6, "gameday": "2026-09-27", "result": float("nan")}]
    d = nt.build(pd.DataFrame(rows), {}, {})
    nxt, later = d[d.game_id == "next"].iloc[0], d[d.game_id == "later"].iloc[0]
    assert nxt.h_streak == 6.0 and later.h_streak == 6.0 and nxt.T1_home_hot == 6.0
