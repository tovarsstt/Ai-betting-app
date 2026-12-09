"""parse_summary: pull DraftKings 1X2/total and the starting XIs out of an ESPN soccer summary."""
from fetch_uefa_odds_lineups import parse_summary

SUMMARY = {
    "header": {"competitions": [{"competitors": [
        {"homeAway": "home", "team": {"displayName": "Bodo/Glimt"}, "score": "4"},
        {"homeAway": "away", "team": {"displayName": "LASK Linz"}, "score": "1"}]}]},
    "odds": [{"overUnder": 3.5, "overOdds": -160.0, "underOdds": 130.0, "spread": -1.5,
              "homeTeamOdds": {"moneyLine": -290}, "awayTeamOdds": {"moneyLine": 650},
              "drawOdds": {"moneyLine": 500.0}}],
    "rosters": [
        {"homeAway": "home", "formation": "4-3-3", "roster": [
            {"starter": True, "athlete": {"displayName": "A"}}, {"starter": False, "athlete": {"displayName": "Sub"}}]},
        {"homeAway": "away", "formation": "4-4-2", "roster": [{"starter": True, "athlete": {"displayName": "B"}}]}],
}


def test_parses_odds_score_and_starters():
    r = parse_summary(SUMMARY)
    assert (r["home"], r["away"], r["hg"], r["ag"]) == ("Bodo/Glimt", "LASK Linz", 4, 1)
    assert (r["ml_home"], r["ml_draw"], r["ml_away"]) == (-290.0, 500.0, 650.0)
    assert (r["total"], r["over"], r["under"]) == (3.5, -160.0, 130.0)
    assert r["home_xi"] == ["A"] and r["away_xi"] == ["B"] and r["home_formation"] == "4-3-3"


def test_returns_none_without_full_moneyline():
    s = {**SUMMARY, "odds": [{"overUnder": 2.5}]}
    assert parse_summary(s) is None


def test_returns_none_without_odds_block():
    assert parse_summary({**SUMMARY, "odds": []}) is None


def test_dates_covers_every_day_between_since_and_until_inclusive():
    from fetch_uefa_odds_lineups import _dates
    assert _dates("2026-12-07", "2026-12-09") == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert _dates("2026-12-09", "2026-12-09") == ["2026-12-09"]


def test_league_sets_cover_uefa_and_big5_with_separate_files():
    from fetch_uefa_odds_lineups import LEAGUE_SETS
    assert set(LEAGUE_SETS) == {"uefa", "domestic"}
    uefa, dom = LEAGUE_SETS["uefa"], LEAGUE_SETS["domestic"]
    assert set(uefa["slugs"].values()) == {"Champions League", "Europa League"}
    assert set(dom["slugs"]) == {"eng.1", "esp.1", "ita.1", "ger.1", "fra.1"}
    assert uefa["odds"] != dom["odds"] and uefa["lineups"] != dom["lineups"]
