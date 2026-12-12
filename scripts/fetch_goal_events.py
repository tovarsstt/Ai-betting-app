#!/usr/bin/env python3
"""Goal and red-card minutes for every match in data/soccer/{domestic,uefa}_odds.csv (ESPN summary keyEvents, free).

Output data/soccer/goal_events.jsonl, one line per match: goals [[minute, stoppage, 'h'|'a', 'og'|'']], reds [[minute, stoppage, side]].
Used to measure red-card / score effects on scoring rates (docs/validacion_uefa_20261209.md). Idempotent by event_id.
Run: python3 scripts/fetch_goal_events.py
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).parent.parent / "data" / "soccer"
OUT = DATA / "goal_events.jsonl"
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SLUG = {"Premier League": "eng.1", "La Liga": "esp.1", "Serie A": "ita.1", "Bundesliga": "ger.1", "Ligue 1": "fra.1",
        "Champions League": "uefa.champions", "Europa League": "uefa.europa"}
WORKERS = 8
_CLOCK = re.compile(r"(\d+)'(?:\+(\d+)')?")


def parse_events(summary: dict) -> tuple[list, list]:
    comp = summary["header"]["competitions"][0]["competitors"]
    home = next(c["team"]["id"] for c in comp if c["homeAway"] == "home")
    goals, reds = [], []
    for k in summary.get("keyEvents", []):
        m = _CLOCK.match((k.get("clock") or {}).get("displayValue") or "")
        if not m:
            continue
        base, extra = int(m.group(1)), int(m.group(2) or 0)
        side = "h" if (k.get("team") or {}).get("id") == home else "a"
        text = ((k.get("type") or {}).get("text") or "").lower()
        if k.get("scoringPlay"):
            goals.append([base, extra, side, "og" if "own" in text else ""])
        elif "red card" in text or "yellow red" in text or "second yellow" in text:
            reds.append([base, extra, side])
    return goals, reds


def _job(r: dict) -> dict | None:
    url = f"{BASE}/{SLUG[r['league']]}/summary?event={r['event_id']}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=25) as resp:
                goals, reds = parse_events(json.load(resp))
            return {"event_id": r["event_id"], "league": r["league"], "date": r["date"], "hg": int(r["hg"]), "ag": int(r["ag"]),
                    "goals": goals, "reds": reds}
        except Exception:
            time.sleep(1 + attempt)
    return None


def run() -> int:
    rows = [r for f in ("domestic_odds.csv", "uefa_odds.csv") if (DATA / f).exists() for r in csv.DictReader((DATA / f).open())]
    done = {json.loads(line)["event_id"] for line in OUT.open()} if OUT.exists() else set()
    todo = [r for r in rows if r["event_id"] not in done]
    n = 0
    with ThreadPoolExecutor(WORKERS) as ex, OUT.open("a") as f:
        for res in ex.map(_job, todo):
            if res:
                f.write(json.dumps(res) + "\n")
                n += 1
    return n


if __name__ == "__main__":
    print(json.dumps({"written": run()}))
