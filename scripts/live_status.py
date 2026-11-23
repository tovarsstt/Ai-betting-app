#!/usr/bin/env python3
"""live_status.py — where is each game RIGHT NOW: score, quarter + clock, who has the ball, down & distance, field position, timeouts, last plays, scoring plays.

  python3 scripts/live_status.py              # every in-progress NFL game today
  python3 scripts/live_status.py JAX@NYG LV@DEN   # specific games (AWAY@HOME, ESPN abbreviations)
  python3 scripts/live_status.py --plays 12   # more plays

Source order (ESPN is the only free feed; DraftKings live lags, never use it for the situation):
 1. summary.situation (when ESPN fills it)  2. the last play's `end` block in drives.current (down/distance/possession text — always there)
 3. core API /competitions/{id}/situation   4. pure play text if all else fails.
Possession = team id on the last play's `end` block (who snaps NEXT: right after punts, kickoffs, interceptions, fumbles, missed FGs and turnovers on downs; validated by replaying 3 finished games, test_live_status.py);
'LAC 12' is the YARD LINE (which side of the field), not the team with the ball. After a score / at halftime the next snap is a kickoff: the output says which side receives.
"""
import json, re, sys, urllib.request, time

SB = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
def g(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(u, timeout=20))
        except Exception:
            time.sleep(1.5)
    return {}

def games_today():
    d = g(f"{SB}/scoreboard"); out = {}
    for e in d.get("events", []):
        c = e["competitions"][0]; t = {x["homeAway"]: x for x in c["competitors"]}
        key = f'{t["away"]["team"]["abbreviation"]}@{t["home"]["team"]["abbreviation"]}'
        out[key] = (e["id"], e["status"]["type"]["state"])
    return out

def _other(ids, abbr):
    o = [v for v in ids.values() if v != abbr]
    return o[0] if o else None


def situation(s, ev):
    """(ball, down&distance, field text, plays, red zone, summary.situation).
    ESPN tags every play with start.team (offense when the snap began) and end.team (who has the ball for the NEXT snap: after punts, kickoffs, interceptions,
    fumbles, missed field goals and turnovers on downs the two differ). Validated on the 3 finished games 401873071/72/76 by replaying every play as 'the last posted one'
    (scripts/test_live_status.py): the old start.team + text-regex logic got every kickoff, missed FG, own-team fumble recovery and turnover on downs wrong."""
    comp = s["header"]["competitions"][0]
    ids = {x["team"]["id"]: x["team"]["abbreviation"] for x in comp["competitors"]}
    side_abbr = {x["homeAway"]: x["team"]["abbreviation"] for x in comp["competitors"]}
    sit = s.get("situation") or {}
    dr = s.get("drives", {})
    plays = []
    for k in ("previous", "current"):
        x = dr.get(k)
        for y in ([x] if isinstance(x, dict) else x or []): plays += [dict(p, _drv=y) for p in y.get("plays", [])]
    seen, uniq = set(), []                            # ESPN repeats plays across drive blocks
    for p_ in plays:
        k_ = (p_.get("period", {}).get("number"), p_.get("clock", {}).get("displayValue"), p_.get("text"))
        if k_ not in seen: seen.add(k_); uniq.append(p_)
    plays = uniq
    real = [p_ for p_ in plays if "Timeout" not in p_.get("text", "") and not p_.get("text", "").startswith("END ")]   # timeouts / end-of-quarter rows hide the real last snap
    last = real[-1] if real else (plays[-1] if plays else {})
    end = last.get("end") or {}; start = last.get("start") or {}
    dd = sit.get("downDistanceText") or end.get("downDistanceText")
    pos_txt = sit.get("possessionText") or end.get("possessionText")
    sit_ball = sit.get("possession") if isinstance(sit.get("possession"), str) else None
    end_id = (end.get("team") or {}).get("id") if end.get("downDistanceText") else None      # live ball: end.team has it next
    team_id = sit_ball or end_id or (start.get("team") or {}).get("id") or ((last.get("_drv") or {}).get("team") or {}).get("id")
    ball = ids.get(str(team_id)) if team_id else None
    if not sit_ball and not end_id:                    # no end block: only the pre-snap offense is known; fall back to the play text for a change of possession
        turnover = bool(re.search(r" punts |INTERCEPTED|turnover on downs|field goal is No Good|FUMBLES.*RECOVERED by [A-Z]{2,3}-", last.get("text", ""), re.I))
        if turnover and ball:
            ball = _other(ids, ball) or ball; dd = (dd or "") + "  (cambio de posesion por turnover)"
    if not dd:                                        # last resort: the core API
        c = g(f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{ev}/competitions/{ev}/situation")
        dd = c.get("downDistanceText"); pos_txt = pos_txt or c.get("possessionText")
    halftime = bool(plays) and ((plays[-1].get("type") or {}).get("text") == "End of Half" or plays[-1].get("text", "").startswith("END QUARTER 2"))
    if halftime:                                      # the 2nd-half kickoff goes to whoever did NOT receive the opening one
        ko = next((p_ for p_ in plays if (p_.get("type") or {}).get("text") == "Kickoff"), None)
        first_recv = ids.get(str((((ko or {}).get("end") or {}).get("team") or {}).get("id")))
        dd = "medio tiempo -> patada de salida del 2o tiempo"; pos_txt = "-"; ball = f"recibe el rival de {first_recv}" if first_recv and _other(ids, first_recv) else None
    elif last.get("scoringPlay"):                     # points just went up: the next snap is a kickoff, no down&distance; the scorer's rival receives (except after a safety)
        i_ = plays.index(last); prev = plays[i_ - 1] if i_ > 0 else {}
        dh, da = (last.get("homeScore") or 0) - (prev.get("homeScore") or 0), (last.get("awayScore") or 0) - (prev.get("awayScore") or 0)
        scorer = side_abbr.get("home") if dh > 0 and da <= 0 else side_abbr.get("away") if da > 0 and dh <= 0 else (ids.get(str(((last.get("end") or {}).get("team") or {}).get("id"))) or ball)
        recv = scorer if "safety" in (last.get("text", "") + (last.get("type") or {}).get("text", "")).lower() else _other(ids, scorer) if scorer else None
        dd = "anotacion reciente -> patada de salida (el balon cambia de equipo)"; pos_txt = "-"; ball = f"recibe el rival de {_other(ids, recv)}" if recv and _other(ids, recv) else None
    rz = bool(not last.get("scoringPlay") and ((sit.get("isRedZone") if sit else None) or (end.get("yardsToEndzone") or 99) <= 20))
    return ball, dd, pos_txt, plays, rz, sit

def show(key, ev, nplays):
    s = g(f"{SB}/summary?event={ev}")
    if not (s.get("header") or {}).get("competitions"):            # g() returns {} after 3 failed tries
        print(f"\n== {key}: ESPN no respondio (summary vacio), reintenta"); return
    c = s["header"]["competitions"][0]; st = c["status"]["type"]
    sc = {x["homeAway"]: (x["team"]["abbreviation"], x.get("score")) for x in c["competitors"]}
    print(f'\n== {key}  {sc["away"][0]} {sc["away"][1]} - {sc["home"][0]} {sc["home"][1]}  |  {st["shortDetail"]}  [{st["state"]}]')
    if st["state"] != "in":
        return
    ball, dd, pos_txt, plays, rz, sit = situation(s, ev)
    print(f'   BALON: {ball or "?"}  |  {dd or "sin down&distance"}  |  campo: {pos_txt or "?"}{"  | RED ZONE" if rz else ""}')
    to = (sit or {}).get("homeTimeouts"), (sit or {}).get("awayTimeouts")
    if any(v is not None for v in to): print(f'   timeouts local {to[0]} / visita {to[1]}')
    print("   ultimas jugadas:")
    for p in plays[-nplays:]:
        print(f'     Q{p.get("period", {}).get("number")} {p.get("clock", {}).get("displayValue", "")}  {p.get("text", "")[:150]}')
    sp = [p for p in plays if p.get("scoringPlay")]
    if sp: print("   anotaciones:", " | ".join(f'Q{p.get("period", {}).get("number")} {p.get("text", "")[:70]}' for p in sp[-4:]))

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = 6
    if "--plays" in sys.argv:
        i_ = sys.argv.index("--plays")
        if i_ + 1 < len(sys.argv) and sys.argv[i_ + 1].isdigit(): n = int(sys.argv[i_ + 1]); args = [a for a in args if a != sys.argv[i_ + 1]]
    today = games_today()
    keys = args or [k for k, (_, stt) in today.items() if stt == "in"]
    if not keys: print("no hay juegos en curso"); return
    for k in keys:
        if k not in today: print(f"{k}: no esta en el scoreboard de hoy"); continue
        show(k, today[k][0], n)

if __name__ == "__main__":
    main()
