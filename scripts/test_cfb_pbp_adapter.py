"""Tests for cfb_pbp_adapter.py — pure mapping, synthetic cfbfastR-shaped rows."""
from cfb_pbp_adapter import normalize_cfb_row


def _cfb_row(**overrides):
    base = {
        "pass_attempt": 0, "pass": 0, "sack": 0, "rush": 0, "fg_attempt": 0,
        "punt_play": 0, "kickoff_play": 0, "down": 1, "start.yardsToEndzone": 60,
        "EPA": 0.2, "EPA_success": 1, "statYardage": 8, "pos_team": "UGA", "def_pos_team": "OKLA",
        "homeTeamName": "Georgia Bulldogs", "awayTeamName": "Oklahoma Sooners",
        "touchdown": 0, "field_goal_result": None, "xp_attempt": 0, "extra_point_result": None,
        "two_point_conv_result": None, "game_id": "401770001", "week": 4,
    }
    base.update(overrides)
    return base


def test_play_type_pass_from_pass_attempt():
    assert normalize_cfb_row(_cfb_row(pass_attempt=1))["play_type"] == "pass"


def test_play_type_pass_includes_sacks():
    assert normalize_cfb_row(_cfb_row(sack=1))["play_type"] == "pass"


def test_play_type_run():
    assert normalize_cfb_row(_cfb_row(rush=1))["play_type"] == "run"


def test_play_type_field_goal():
    assert normalize_cfb_row(_cfb_row(fg_attempt=1))["play_type"] == "field_goal"


def test_play_type_none_when_no_flag_set():
    assert normalize_cfb_row(_cfb_row())["play_type"] is None


def test_field_renames_are_correct():
    row = normalize_cfb_row(_cfb_row(pass_attempt=1))
    assert row["epa"] == 0.2
    assert row["success"] == 1
    assert row["yards_gained"] == 8
    assert row["yardline_100"] == 60
    assert row["posteam"] == "UGA"
    assert row["defteam"] == "OKLA"
    assert row["home_team"] == "Georgia Bulldogs"
    assert row["away_team"] == "Oklahoma Sooners"


def test_coach_and_shotgun_are_honestly_absent_not_fabricated():
    row = normalize_cfb_row(_cfb_row())
    assert row["home_coach"] is None
    assert row["away_coach"] is None
    assert row["shotgun"] == 0


def test_play_type_none_for_nan_flagged_administrative_rows():
    # Real cfbfastR "END QUARTER"/"END GAME" marker rows carry NaN, not 0, in
    # every flag column. bool(float('nan')) is True in Python, so a plain
    # truthiness check would misclassify these as pass plays.
    nan = float("nan")
    row = _cfb_row(**{"pass_attempt": nan, "pass": nan, "sack": nan, "rush": nan,
                       "fg_attempt": nan, "punt_play": nan, "kickoff_play": nan})
    assert normalize_cfb_row(row)["play_type"] is None


def test_two_point_attempt_inferred_from_result_presence():
    with_attempt = normalize_cfb_row(_cfb_row(two_point_conv_result="success"))
    without_attempt = normalize_cfb_row(_cfb_row(two_point_conv_result=None))
    assert with_attempt["two_point_attempt"] == 1
    assert without_attempt["two_point_attempt"] == 0
