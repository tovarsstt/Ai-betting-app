"""soccer_day: live matches must be priced from the PRE-KICKOFF close, not the in-play line (ESPN 'current' moves with the score)."""
from soccer_day import parse_minute, pick_odds

LEG = {"open": {"odds": "+300"}, "close": {"odds": "+475"}, "current": {"odds": "+2500"}}


def test_pregame_match_uses_current_line():
    assert pick_odds(LEG, "pre") == 2500.0


def test_live_and_finished_matches_use_close_not_current():
    assert pick_odds(LEG, "in") == 475.0 and pick_odds(LEG, "post") == 475.0


def test_falls_back_to_open_then_none():
    assert pick_odds({"open": {"odds": "-130"}}, "in") == -130.0
    assert pick_odds({}, "pre") is None


def test_parse_minute_takes_clock_digits_before_stoppage_marker():
    assert parse_minute("45'+2'") == 45 and parse_minute("14'") == 14 and parse_minute("0'") == 0
    assert parse_minute("") == 0 and parse_minute(None) == 0


def _event(state="in", clock="45'+1'"):
    leg = lambda c, cur: {"open": {"odds": c}, "close": {"odds": c}, "current": {"odds": cur}}
    return {"date": "2026-12-09T17:45Z", "status": {"type": {"state": state}, "displayClock": clock},
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "0"},
                {"homeAway": "away", "team": {"displayName": "Como"}, "score": "0"}],
                "odds": [{"moneyline": {"home": leg("+180", "+210"), "away": leg("+145", "+185")}, "drawOdds": {"moneyLine": 255},
                          "total": {"over": {"close": {"line": "o2.5", "odds": "-165"}, "current": {"line": "o1.5", "odds": "-108"}},
                                    "under": {"close": {"line": "u2.5", "odds": "+135"}, "current": {"line": "u1.5", "odds": "-110"}}}}]}]}


def test_analyze_keeps_team_names_and_prices_from_close_when_live():
    from soccer_day import analyze
    r = analyze(_event())
    assert (r["home_team"], r["away_team"]) == ("Real Betis", "Como")
    assert r["minute"] == 45 and abs(r["lh"] + r["la"] - 3.0) < 0.6     # close total o2.5 -165 -> ~2.8 goals, not the in-play 1.5 line
    assert abs(r["home"] + r["draw"] + r["away"] - 1) < 1e-6
