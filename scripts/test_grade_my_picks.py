"""grade_my_picks: grades logged picks (ml, spread, total, player props, parlays) against an ESPN summary."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import grade_my_picks as G

BOX = {"header": {"competitions": [{"status": {"type": {"name": "STATUS_FINAL"}}, "competitors": [
          {"homeAway": "home", "team": {"abbreviation": "GB"}, "score": "31"}, {"homeAway": "away", "team": {"abbreviation": "MIA"}, "score": "13"}]}]},
       "boxscore": {"players": [{"team": {"abbreviation": "GB"}, "statistics": [
           {"name": "rushing", "labels": ["CAR", "YDS", "AVG", "TD", "LONG"], "athletes": [{"athlete": {"displayName": "Josh Jacobs"}, "stats": ["18", "76", "4.2", "1", "20"]}]},
           {"name": "receiving", "labels": ["REC", "YDS", "AVG", "TD", "LONG", "TGTS"], "athletes": [{"athlete": {"displayName": "Josh Jacobs"}, "stats": ["3", "15", "5", "0", "9", "4"]}]},
           {"name": "passing", "labels": ["C/ATT", "YDS", "AVG", "TD", "INT", "SACKS", "QBR", "RTG"], "athletes": [{"athlete": {"displayName": "Jordan Love"}, "stats": ["20/30", "250", "8.3", "2", "0", "1-5", "90", "100"]}]}]}]}}


def test_final_game_is_parsed_into_scores_and_player_lines():
    g = G.parse_game(BOX)
    assert g["final"] and g["score"] == {"GB": 31, "MIA": 13}
    assert g["players"]["josh jacobs"] == {"rush_yds": 76.0, "rec_yds": 15.0, "rec": 3.0, "pass_yds": 0.0, "td": 1.0}
    assert g["players"]["jordan love"]["pass_yds"] == 250.0


def test_team_and_total_picks_are_graded_from_the_final_score():
    g = G.parse_game(BOX)
    assert G.grade({"market": "ml", "team": "GB"}, g) == "W" and G.grade({"market": "ml", "team": "MIA"}, g) == "L"
    assert G.grade({"market": "spread", "pick": "GB -13.5"}, g) == "W" and G.grade({"market": "spread", "pick": "MIA +18.5"}, g) == "W" and G.grade({"market": "spread", "pick": "GB -19.5"}, g) == "L"
    assert G.grade({"market": "spread", "pick": "GB -18"}, g) == "PUSH"


def test_total_over_under_and_push():
    g = G.parse_game(BOX)                                   # 44 points
    assert G.grade({"market": "total", "pick": "Over 43.5"}, g) == "W" and G.grade({"market": "total", "pick": "Under 43.5"}, g) == "L"
    assert G.grade({"market": "total", "pick": "Over 44"}, g) == "PUSH"


def test_player_props_and_void_when_the_player_has_no_stats():
    g = G.parse_game(BOX)
    assert G.grade({"market": "rush_yds", "player": "Josh Jacobs", "side": "over", "line": 49.5}, g) == "W"
    assert G.grade({"market": "rec", "player": "Josh Jacobs", "side": "over", "line": 3.5}, g) == "L"
    assert G.grade({"market": "anytime_td", "player": "Josh Jacobs"}, g) == "W"
    assert G.grade({"market": "rush_yds", "player": "Nobody Here", "side": "over", "line": 10.5}, g) == "VOID"


def test_espn_abbreviations_are_normalized_to_nflverse_codes():
    """ESPN's summary endpoint names Washington WSH, not the WAS used everywhere else in picks/odds data."""
    box = {"header": {"competitions": [{"status": {"type": {"name": "STATUS_FINAL"}}, "competitors": [
               {"homeAway": "home", "team": {"abbreviation": "WSH"}, "score": "21"}, {"homeAway": "away", "team": {"abbreviation": "ATL"}, "score": "22"}]}]},
           "boxscore": {"players": []}}
    g = G.parse_game(box)
    assert g["score"] == {"WAS": 21, "ATL": 22}
    assert G.grade({"market": "ml", "team": "WAS"}, g) == "L"
    assert G.grade({"market": "ml", "team": "ATL"}, g) == "W"


def test_unfinished_games_stay_pending_and_parlays_need_every_leg():
    pre = {"final": False, "score": {}, "players": {}}
    assert G.grade({"market": "ml", "team": "GB"}, pre) == "PENDING"
    assert G.parlay(["W", "W"]) == "W" and G.parlay(["W", "L"]) == "L" and G.parlay(["W", "PENDING"]) == "PENDING" and G.parlay(["W", "VOID"]) == "W" and G.parlay(["VOID", "VOID"]) == "VOID"
