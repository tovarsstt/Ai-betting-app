"""Tests for fetch_nfl_venues.py's pure event-parsing — no network.

Same precedent as fetch_mlb_venues.py: ESPN's own per-game indoor flag is used
as-is for retractable-roof stadiums (Cowboys/AT&T Stadium, Cardinals/State
Farm, Texans/NRG) rather than a static per-team guess.
"""
from fetch_nfl_venues import parse_event


def _event(home="Dallas Cowboys", away="Philadelphia Eagles", indoor=True, venue_name="AT&T Stadium"):
    return {
        "date": "2026-10-05T17:00Z",
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"displayName": home}},
                {"homeAway": "away", "team": {"displayName": away}},
            ],
            "venue": {
                "fullName": venue_name,
                "address": {"city": "Arlington", "state": "TX"},
                "indoor": indoor,
            },
        }],
    }


def test_parses_home_away_and_venue():
    g = parse_event(_event())
    assert g["home"] == "Dallas Cowboys"
    assert g["away"] == "Philadelphia Eagles"
    assert g["venue"] == {"name": "AT&T Stadium", "city": "Arlington", "state": "TX", "indoor": True}
    assert g["date"] == "2026-10-05T17:00Z"


def test_retractable_roof_reflects_actual_game_state():
    g_open = parse_event(_event(indoor=False))
    g_closed = parse_event(_event(indoor=True))
    assert g_open["venue"]["indoor"] is False
    assert g_closed["venue"]["indoor"] is True


def test_returns_none_on_missing_home_or_away():
    bad = {"date": "2026-10-05T17:00Z", "competitions": [{
        "competitors": [{"homeAway": "home", "team": {"displayName": "Dallas Cowboys"}}],
        "venue": {"fullName": "AT&T Stadium", "address": {"city": "Arlington", "state": "TX"}, "indoor": True},
    }]}
    assert parse_event(bad) is None


def test_returns_none_venue_on_missing_venue_fullname():
    ev = _event()
    ev["competitions"][0]["venue"] = {"address": {"city": "Arlington", "state": "TX"}}
    g = parse_event(ev)
    assert g is not None
    assert g["venue"] is None
