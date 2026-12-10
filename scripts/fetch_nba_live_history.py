#!/usr/bin/env python3
"""NBA games with DraftKings closing line + scoring timeline (ESPN scoreboard/summary, free).

data/nba_live_history.jsonl, one line per finished game: spread (home), total, moneylines, final score, and `snaps` =
[[elapsed_sec, home, away, espn_home_wp|None]] at tip-off and after each scoring play. Used to calibrate in-play win/cover/total
probabilities (docs/validacion_uefa_20261209.md). Idempotent by event_id.
Run: python3 scripts/fetch_nba_live_history.py [--since 2023-10-01]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "nba_live_history.jsonl"
BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
WORKERS = 8


def clock_secs(c: str) -> float:
    if ":" in c:
        m, s = c.split(":")
        return int(m) * 60 + float(s)
    return float(c)


def elapsed(period: int, clock: str) -> float:
    left = clock_secs(clock)
    return (period - 1) * 720 + (720 - left) if period <= 4 else 2880 + (period - 5) * 300 + (300 - left)


def parse_game(s: dict, event_id: str) -> dict | None:
    comp = s["header"]["competitions"][0]
    if comp["status"]["type"]["name"] != "STATUS_FINAL":
        return None
    pc = (s.get("pickcenter") or [None])[0]
    if not pc or pc.get("spread") is None or pc.get("overUnder") is None:
        return None
    side = {c["homeAway"]: c for c in comp["competitors"]}
    wp = {w["playId"]: w["homeWinPercentage"] for w in s.get("winprobability", []) if "playId" in w}
    snaps, last = [], None
    for p in s.get("plays", []):
        cur = (p["homeScore"], p["awayScore"])
        if not snaps:
            snaps.append([0, 0, 0, None])
        if p.get("scoringPlay") and cur != last:
            snaps.append([int(elapsed(p["period"]["number"], p["clock"]["displayValue"])), cur[0], cur[1], wp.get(p["id"])])
        last = cur
    return {"event_id": event_id, "date": (comp.get("date") or "")[:10], "home": side["home"]["team"]["abbreviation"],
            "away": side["away"]["team"]["abbreviation"], "spread": pc["spread"], "total": pc["overUnder"],
            "ml_home": (pc.get("homeTeamOdds") or {}).get("moneyLine"), "ml_away": (pc.get("awayTeamOdds") or {}).get("moneyLine"),
            "hs": int(side["home"]["score"]), "as": int(side["away"]["score"]), "snaps": snaps}


def _get(url: str) -> dict:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=25) as r:
                return json.load(r)
        except Exception:
            time.sleep(1 + attempt)
    return {}


def _events(day: str) -> list[str]:
    return [e["id"] for e in _get(f"{BASE}/scoreboard?dates={day}").get("events", [])
            if e.get("season", {}).get("type") in (2, 3) and e["status"]["type"]["name"] == "STATUS_FINAL"]


def _job(eid: str) -> dict | None:
    s = _get(f"{BASE}/summary?event={eid}")
    return parse_game(s, eid) if s else None


def run(since: str) -> int:
    done = {json.loads(line)["event_id"] for line in OUT.open()} if OUT.exists() else set()
    d0, d1 = date.fromisoformat(since), date.today()
    days = [(d0 + timedelta(i)).strftime("%Y%m%d") for i in range((d1 - d0).days + 1)]
    n = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        ids = [i for ids in ex.map(_events, days) for i in ids if i not in done]
        with OUT.open("a") as f:
            for g in ex.map(_job, ids):
                if g:
                    f.write(json.dumps(g, separators=(",", ":")) + "\n")
                    n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2023-10-01")
    print(json.dumps({"written": run(ap.parse_args().since)}))
