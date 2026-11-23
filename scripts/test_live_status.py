"""live_status.situation() replayed against REAL ESPN drive data of 3 finished games (event 401873071/72/76; compact fixture espn_finished_plays.json.gz).
Every posted play is treated as 'the last one ESPN has published' and the predicted ball carrier is compared with who really snaps next
(next scrimmage play's start.team; for a kickoff, its receiving end.team). Old logic (start.team + text regex) scored 91.5%: all 30 kickoffs, missed FGs,
own-team fumble recoveries and turnovers on downs were wrong."""
import copy, functools, gzip, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import live_status as LS

FIX = json.load(gzip.open(Path(__file__).parent / "fixtures" / "espn_finished_plays.json.gz", "rt"))
NONSNAP = ("Timeout", "Official Timeout", "End Period", "End of Half", "End of Game", "Two-minute warning")


@functools.lru_cache(maxsize=1)
def _replay():
    res = []
    for ev, g in FIX.items():
        ids = {c["team"]["id"]: c["team"]["abbreviation"] for c in g["competitors"]}
        drives = g["drives"]
        flat = [(di, pi, p) for di, dr in enumerate(drives) for pi, p in enumerate(dr["plays"])]
        for k, (di, pi, p) in enumerate(flat):
            nxt = next((q for (_, _, q) in flat[k + 1:] if q["type"]["text"] not in NONSNAP), None)
            if nxt is None:
                continue
            truth = ids[nxt["end"]["team"]["id"] if nxt["type"]["text"] == "Kickoff" else nxt["start"]["team"]["id"]]
            clk = p.get("clock", {}).get("displayValue") or "15:00"; mm, ss = clk.split(":")
            if p["period"]["number"] == 2 and int(mm) * 60 + int(ss) < 60:
                continue                                                  # last snaps of the half: whether the next snap is the halftime kickoff is not knowable from the feed
            cur = dict(drives[di]); cur["plays"] = drives[di]["plays"][:pi + 1]
            s = {"header": {"competitions": [{"competitors": g["competitors"]}]}, "drives": {"previous": drives[:di], "current": cur}}
            ball, dd, pos, plays, rz, sit = LS.situation(s, ev)
            b = ball or ""
            if b.startswith("recibe el rival de "):                       # 'the rival of X receives'
                b = next(v for v in ids.values() if v != b.split()[-1])
            res.append((p["type"]["text"], p["text"], b == truth, p.get("period", {}).get("number"), p.get("clock", {}).get("displayValue")))
    return res


def test_possession_after_every_kind_of_play_matches_the_real_next_snap():
    res = _replay(); acc = sum(r[2] for r in res) / len(res)
    assert len(res) > 450 and acc >= 0.99
    by = Counter((r[0], r[2]) for r in res)
    for kind in ("Kickoff", "Punt", "Field Goal Missed", "Fumble Recovery (Own)", "Fumble Recovery (Opponent)", "Pass Interception Return", "Passing Touchdown", "Rushing Touchdown", "Safety"):
        assert by[(kind, False)] == 0, kind


def test_turnover_on_downs_and_kickoff_return_flip_the_ball():
    res = _replay()
    tod = [r for r in res if r[0] in ("Pass Incompletion", "Rush", "Sack") and not r[2]]
    assert not tod                                                     # 4th-down stops hand the ball over: end.team says so, the text never does
    assert all(r[2] for r in res if r[0] == "Kickoff")


def test_halftime_row_gives_the_kickoff_to_the_team_that_did_not_open():
    g = FIX["401873071"]; ids = {c["team"]["id"]: c["team"]["abbreviation"] for c in g["competitors"]}
    drives = copy.deepcopy(g["drives"]); flat = [p for dr in drives for p in dr["plays"]]
    k = next(i for i, p in enumerate(flat) if p["type"]["text"] == "End of Half")
    n = 0; cut = []
    for dr in drives:
        take = dr["plays"][:max(k + 1 - n, 0)]; n += len(dr["plays"])
        if take: cut.append(dict(dr, plays=take))
    s = {"header": {"competitions": [{"competitors": g["competitors"]}]}, "drives": {"previous": cut[:-1], "current": cut[-1]}}
    ball, dd, *_ = LS.situation(s, "401873071")
    assert ball == "recibe el rival de CHI" and "medio tiempo" in dd      # CHI received the opening kickoff, so NO gets the 2nd-half one


def test_summary_situation_possession_is_trusted_without_double_flip():
    g = FIX["401873071"]
    flat = [(di, p) for di, dr in enumerate(g["drives"]) for p in dr["plays"]]
    di, p = next((di, p) for di, p in flat if p["type"]["text"] == "Punt")
    cur = dict(g["drives"][di]); cur["plays"] = [p]
    s = {"header": {"competitions": [{"competitors": g["competitors"]}]}, "drives": {"previous": [], "current": cur}, "situation": {"possession": "3", "downDistanceText": "1st & 10 at CHI 20", "possessionText": "CHI 20"}}
    ball, dd, pos, *_ = LS.situation(s, "x")
    assert ball == "CHI" and dd == "1st & 10 at CHI 20"                # ESPN's own situation already says CHI has it after NO's punt
