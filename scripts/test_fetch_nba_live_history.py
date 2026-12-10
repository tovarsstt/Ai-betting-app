from fetch_nba_live_history import clock_secs, elapsed, parse_game


def _play(period, clock, home, away, scoring=False, pid="1"):
    return {"id": pid, "period": {"number": period}, "clock": {"displayValue": clock}, "homeScore": home, "awayScore": away, "scoringPlay": scoring}


def test_clock_and_elapsed_seconds_cover_quarters_and_overtime():
    assert clock_secs("12:00") == 720 and clock_secs("0:45") == 45 and clock_secs("34.5") == 34.5
    assert elapsed(1, "12:00") == 0 and elapsed(2, "6:00") == 720 + 360 and elapsed(4, "0:00") == 2880
    assert elapsed(5, "5:00") == 2880 and elapsed(5, "0:00") == 3180


def test_parse_game_keeps_close_line_final_score_and_scoring_snapshots():
    s = {"header": {"competitions": [{"status": {"type": {"name": "STATUS_FINAL"}}, "date": "2026-01-15T00:00Z",
                                       "competitors": [{"homeAway": "home", "team": {"id": "19", "abbreviation": "ORL"}, "score": "118"},
                                                       {"homeAway": "away", "team": {"id": "29", "abbreviation": "MEM"}, "score": "111"}]}]},
         "pickcenter": [{"spread": -5.5, "overUnder": 227.5, "homeTeamOdds": {"moneyLine": -230, "teamId": "19"}, "awayTeamOdds": {"moneyLine": 190}}],
         "plays": [_play(1, "12:00", 0, 0), _play(1, "10:00", 2, 0, True, "2"), _play(4, "0:00", 118, 111, True, "3")],
         "winprobability": [{"homeWinPercentage": 0.55, "playId": "2"}]}
    g = parse_game(s, "401810433")
    assert (g["spread"], g["total"], g["ml_home"], g["ml_away"]) == (-5.5, 227.5, -230, 190)
    assert (g["hs"], g["as"]) == (118, 111)
    assert g["snaps"][0] == [0, 0, 0, None] and g["snaps"][1] == [120, 2, 0, 0.55] and g["snaps"][-1][:3] == [2880, 118, 111]


def test_parse_game_returns_none_without_a_closing_line():
    s = {"header": {"competitions": [{"status": {"type": {"name": "STATUS_FINAL"}}, "competitors": []}]}, "pickcenter": [], "plays": []}
    assert parse_game(s, "1") is None
