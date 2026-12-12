from fetch_goal_events import parse_events


def _ke(text, clock, team, scoring=False):
    return {"type": {"text": text}, "clock": {"displayValue": clock}, "team": {"id": team}, "scoringPlay": scoring}


SUMMARY = {"header": {"competitions": [{"competitors": [{"homeAway": "home", "team": {"id": "10"}}, {"homeAway": "away", "team": {"id": "20"}}]}]},
           "keyEvents": [_ke("Goal", "7'", "10", True), _ke("Own Goal", "45'+2'", "20", True), _ke("Yellow Card", "30'", "10"),
                         _ke("Red Card", "57'", "20"), _ke("Start Delay", "4'", "10"), _ke("Kickoff", "", "10")]}


def test_goals_and_reds_are_split_by_side_with_stoppage_minutes():
    goals, reds = parse_events(SUMMARY)
    assert goals == [[7, 0, "h", ""], [45, 2, "a", "og"]]
    assert reds == [[57, 0, "a"]]


def test_events_without_a_clock_are_ignored():
    goals, reds = parse_events({"header": SUMMARY["header"], "keyEvents": [_ke("Goal", "", "10", True)]})
    assert goals == [] and reds == []
