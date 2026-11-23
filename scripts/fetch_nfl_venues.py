#!/usr/bin/env python3
"""
fetch_nfl_venues.py — per-game NFL venue block from ESPN (free, no key), for
game_weather.py's context flag (see edge_api.py's /game-weather).

Same precedent as fetch_mlb_venues.py: several NFL stadiums have retractable
roofs (Cowboys/AT&T Stadium, Cardinals/State Farm Stadium, Texans/NRG
Stadium) whose indoor/outdoor state varies GAME BY GAME, not by team. ESPN's
own scoreboard reports the actual roof state for that specific game, so this
fetches per-game instead of hardcoding a static dome/no-dome table.

Writes data/nfl_board.json: {generated_at, source, games: [{home, away, date,
venue: {name, city, state, indoor} | None}]}.

Run: python3 scripts/fetch_nfl_venues.py [--weeks N]   (default: 2 weeks ahead)
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "nfl_board.json"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={d}"
TIMEOUT = 25


def _get(url: str) -> dict:
    req = urllib.request.Request(url)  # default UA — ESPN 403s Mozilla UAs
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.load(r)


def parse_event(ev: dict) -> dict | None:
    """One scoreboard event -> {home, away, date, venue|None}. None on a
    malformed event (missing a side) — no guessing at a team name."""
    comp = (ev.get("competitions") or [{}])[0]
    sides: dict[str, str] = {}
    for c in comp.get("competitors", []):
        team = (c.get("team") or {}).get("displayName")
        if not team:
            return None
        sides[c.get("homeAway", "?")] = team
    if "home" not in sides or "away" not in sides:
        return None

    venue_raw = comp.get("venue") or {}
    venue = None
    if venue_raw.get("fullName"):
        addr = venue_raw.get("address") or {}
        venue = {
            "name": venue_raw["fullName"],
            "city": addr.get("city"),
            "state": addr.get("state"),
            "indoor": bool(venue_raw.get("indoor", False)),
        }
    return {"home": sides["home"], "away": sides["away"], "date": ev.get("date"), "venue": venue}


def fetch(weeks: int = 2) -> dict:
    """ESPN's `dates=` param rejects a range (confirmed: HTTP 400) — query
    day-by-day like fetch_mlb_venues.py, over `weeks` worth of days. NFL games
    only fall on Thu/Sun/Mon but the empty days just return zero events."""
    today = datetime.now(timezone.utc).date()
    games = []
    seen_ids = set()
    for i in range(weeks * 7 + 1):
        d = today + timedelta(days=i)
        board = _get(SCOREBOARD.format(d=d.strftime("%Y%m%d")))
        for e in board.get("events", []):
            eid = e.get("id")
            if eid in seen_ids:
                continue
            g = parse_event(e)
            if g:
                seen_ids.add(eid)
                games.append(g)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "ESPN NFL scoreboard (free)",
        "n_games": len(games),
        "games": games,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=2, help="weeks ahead of today to include")
    args = ap.parse_args()
    result = fetch(args.weeks)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"{result['n_games']} NFL games (next {args.weeks}w) -> {OUT.name}")
