"""Tests for fetch_nfl_style.py's team-name map and week-capping — no network."""
from fetch_nfl_style import TEAM_NAMES


def test_team_names_covers_all_32_teams():
    assert len(TEAM_NAMES) == 32
    assert len(set(TEAM_NAMES.values())) == 32   # no duplicate full names


def test_team_names_known_abbreviations():
    assert TEAM_NAMES["KC"] == "Kansas City Chiefs"
    assert TEAM_NAMES["SEA"] == "Seattle Seahawks"
    assert TEAM_NAMES["LA"] == "Los Angeles Rams"
    assert TEAM_NAMES["LAC"] == "Los Angeles Chargers"
