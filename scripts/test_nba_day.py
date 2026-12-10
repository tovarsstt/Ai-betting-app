from nba_day import analyze, elapsed_from_status


def _ev(state="pre", clock="12:00", period=0, hs="0", as_="0"):
    leg = lambda line, odds: {"close": {"line": line, "odds": odds}, "open": {"line": line, "odds": odds}}
    ml = lambda o: {"close": {"odds": o}, "open": {"odds": o}}
    return {"date": "2026-12-10T00:00Z", "status": {"type": {"state": state}, "displayClock": clock, "period": period},
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"displayName": "Orlando Magic"}, "score": hs},
                {"homeAway": "away", "team": {"displayName": "Chicago Bulls"}, "score": as_}],
                "odds": [{"moneyline": {"home": ml("-344"), "away": ml("+276")},
                          "pointSpread": {"home": leg("-8.5", "-105"), "away": leg("+8.5", "-115")},
                          "total": {"over": leg("o221.5", "-112"), "under": leg("u221.5", "-108")}}]}]}


def test_elapsed_seconds_from_period_and_clock():
    assert elapsed_from_status("pre", 0, "12:00") == 0
    assert elapsed_from_status("in", 2, "6:00") == 720 + 360
    assert elapsed_from_status("in", 5, "2:30") == 2880 + 150
    assert elapsed_from_status("post", 4, "0:00") == 2880


def test_pregame_uses_the_closing_moneyline_devig_and_spread_total():
    r = analyze(_ev())
    assert (r["home_team"], r["away_team"], r["spread"], r["total"]) == ("Orlando Magic", "Chicago Bulls", -8.5, 221.5)
    assert 0.72 < r["p_home"] < 0.78 and abs(r["p_home"] + r["p_away"] - 1) < 1e-9
    assert 0.40 < r["p_home_cover"] < 0.55 and 0.40 < r["p_over"] < 0.60


def test_live_game_moves_with_the_score_and_the_clock():
    pre = analyze(_ev())
    up = analyze(_ev("in", "4:00", 4, "100", "88"))
    down = analyze(_ev("in", "4:00", 4, "88", "100"))
    assert up["p_home"] > pre["p_home"] > down["p_home"]
    assert up["p_over"] != pre["p_over"]
