"""The live prediction log mixes spread sign conventions between weeks, so grading must use the official line, never the logged one."""
import pandas as pd

import grade_live_preds as glp


def _games():
    return pd.DataFrame([{"game_id": "g1", "home_score": 28, "away_score": 20, "spread_line": 6.5, "total_line": 47.5},
                         {"game_id": "g2", "home_score": None, "away_score": None, "spread_line": 3.0, "total_line": 40.0}])


def test_grades_against_the_official_line_and_skips_unplayed_games():
    log = [{"game_id": "g1", "week": 11, "spread": -6.5, "sim_margin": 9.0, "sim_total": 45.0, "sim_p_home": 0.7},   # logged with flipped sign
           {"game_id": "g2", "week": 12, "sim_margin": 1.0, "sim_total": 41.0, "sim_p_home": 0.5}]
    d = glp.join(log, _games())
    assert list(d.id) == ["g1"] and d.line.iloc[0] == 6.5 and d.margin.iloc[0] == 8
    s = glp.summary(d)
    assert (s["n"], s["ats"], s["ou"]) == (1, (1, 0), (0, 1))   # sim above line and home covered; sim under the total and 48 > 47.5 is a miss
