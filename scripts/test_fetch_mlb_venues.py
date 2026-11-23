"""Tests for fetch_mlb_venues.py's pure event-parsing — no network.

Same shape/precedent as fetch_cfb_data.py's parse_event: ESPN's own scoreboard
`indoor` flag is used as-is for retractable-roof parks (Astros/Rangers/Blue
Jays/Marlins/D-backs/Mariners) — ESPN reports the ACTUAL roof state for that
game, not a static per-team guess, which is the whole reason to fetch per-game
instead of hardcoding a team->dome table.
"""
from fetch_mlb_venues import parse_event


def _event(home="Houston Astros", away="Texas Rangers", indoor=True, venue_name="Daikin Park"):
    return {
        "date": "2026-09-30T23:05Z",
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"displayName": home}},
                {"homeAway": "away", "team": {"displayName": away}},
            ],
            "venue": {
                "fullName": venue_name,
                "address": {"city": "Houston", "state": "TX"},
                "indoor": indoor,
            },
        }],
    }


def test_parses_home_away_and_venue():
    g = parse_event(_event())
    assert g["home"] == "Houston Astros"
    assert g["away"] == "Texas Rangers"
    assert g["venue"] == {"name": "Daikin Park", "city": "Houston", "state": "TX", "indoor": True}
    assert g["date"] == "2026-09-30T23:05Z"


def test_retractable_roof_reflects_actual_game_state_not_a_static_guess():
    # Same park (Astros home), roof reported OPEN for this specific game.
    g_open = parse_event(_event(indoor=False))
    g_closed = parse_event(_event(indoor=True))
    assert g_open["venue"]["indoor"] is False
    assert g_closed["venue"]["indoor"] is True


def test_returns_none_on_missing_home_or_away():
    bad = {"date": "2026-09-30T23:05Z", "competitions": [{
        "competitors": [{"homeAway": "home", "team": {"displayName": "Houston Astros"}}],
        "venue": {"fullName": "Daikin Park", "address": {"city": "Houston", "state": "TX"}, "indoor": True},
    }]}
    assert parse_event(bad) is None


def test_returns_none_on_missing_venue_fullname():
    ev = _event()
    ev["competitions"][0]["venue"] = {"address": {"city": "Houston", "state": "TX"}}
    g = parse_event(ev)
    assert g is not None
    assert g["venue"] is None   # game still parses, venue just unknown — no guessing
