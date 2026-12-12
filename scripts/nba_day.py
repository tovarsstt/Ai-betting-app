#!/usr/bin/env python3
"""NBA day slate from the DraftKings CLOSE (ESPN scoreboard, free), live-aware (nba_wp.py).

Pregame win probability = devigged closing moneyline (the market beats any model we have); cover/over at the close from the
normal margin/total model; in-play = nba_wp calibrated on 1,405 games. Fair odds = 1/p: enter only above them.
Run: python3 scripts/nba_day.py [YYYYMMDD]
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import nba_wp as W
import nfl_sim_service as ns

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"


def _american(x) -> float | None:
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return None


def _imp(a: float) -> float:
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def _clock_secs(c: str) -> float:
    m = re.match(r"\s*(\d+):(\d+)", c or "")
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = re.match(r"\s*(\d+(?:\.\d+)?)", c or "")
    return float(m.group(1)) if m else 0.0


def elapsed_from_status(state: str, period: int, clock: str) -> float:
    if state == "pre":
        return 0.0
    if state == "post":
        return max(W.GAME, 2880.0)
    left = _clock_secs(clock)
    return (period - 1) * 720 + (720 - left) if period <= 4 else 2880 + (period - 5) * 300 + (300 - left)


def analyze(ev: dict) -> dict:
    c, st = ev["competitions"][0], ev["status"]
    state = st["type"]["state"]
    side = {x["homeAway"]: x for x in c["competitors"]}
    out = {"ko": ev["date"][11:16] + "Z", "state": state, "home_team": side["home"]["team"]["displayName"],
           "away_team": side["away"]["team"]["displayName"], "sh": int(side["home"]["score"] or 0), "sa": int(side["away"]["score"] or 0),
           "period": int(st.get("period") or 0), "clock": st.get("displayClock")}
    o = (c.get("odds") or [None])[0]
    if not o:
        return {**out, "error": "sin cuotas en ESPN"}
    try:
        close = lambda leg: (leg or {}).get("close") or (leg or {}).get("open") or {}
        spread = float(close(o["pointSpread"]["home"])["line"])
        total = float(str(close(o["total"]["over"])["line"]).lstrip("o"))
        mh, ma = _american(close(o["moneyline"]["home"]).get("odds")), _american(close(o["moneyline"]["away"]).get("odds"))
        ph, pa = _imp(mh), _imp(ma)
    except (KeyError, TypeError, ValueError):
        return {**out, "error": "cuotas incompletas"}
    el = elapsed_from_status(state, out["period"], out["clock"])
    diff = out["sh"] - out["sa"]
    if state == "pre":
        p_home = ph / (ph + pa)
    else:
        p_home = W.win_prob(diff, el, spread)
    out.update(spread=spread, total=total, vig=ph + pa - 1, elapsed=el, p_home=p_home, p_away=1 - p_home,
               p_home_cover=W.cover_prob(diff, el, spread, spread), p_over=W.over_prob(out["sh"] + out["sa"], el, total))
    return out


def run(day: str) -> list[dict]:
    evs = ns._fetch(URL.format(d=day))["events"]
    return sorted((analyze(e) for e in evs), key=lambda r: r["ko"])


def _fmt(r: dict) -> str:
    head = f"{r['ko']} {r['away_team']} {r['sa']}-{r['sh']} {r['home_team']}"
    if r["state"] == "in":
        head += f"  [P{r['period']} {r['clock']}]"
    elif r["state"] == "post":
        head += "  [final]"
    if "error" in r:
        return f"{head}\n   {r['error']}"
    pc, fo = (lambda x: f"{x:.0%}"), (lambda x: f"{1 / x:.2f}" if x > 0.001 else "-")
    return (f"{head}\n   gana local {pc(r['p_home'])} ({fo(r['p_home'])}) visita {pc(r['p_away'])} ({fo(r['p_away'])})"
            f" | local {r['spread']:+g}: cubre {pc(r['p_home_cover'])} ({fo(r['p_home_cover'])})"
            f" | total {r['total']:g}: over {pc(r['p_over'])} ({fo(r['p_over'])}) | vig ML {r['vig']:.1%}")


if __name__ == "__main__":
    day = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).strftime("%Y%m%d")
    for r in run(day):
        print(_fmt(r))
