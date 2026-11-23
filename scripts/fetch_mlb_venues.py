#!/usr/bin/env python3
"""
fetch_mlb_venues.py — per-game MLB venue block from ESPN (free, no key), for
game_weather.py's context flag (see edge_api.py's /game-weather).

Same pattern as fetch_cfb_data.py, and for the same reason MLB specifically
needs it (not a soccer/CFB copy-paste): six MLB parks have RETRACTABLE roofs
(Astros, Rangers, Blue Jays, Marlins, D-backs, Mariners) whose indoor/outdoor
state varies GAME BY GAME, not by team. A static team->dome table would be
wrong on the days those roofs are open. ESPN's own scoreboard reports the
actual roof state for that specific game, so this fetches per-game instead of
hardcoding a guess.

Writes data/mlb_board.json: {generated_at, source, games: [{home, away, date,
venue: {name, city, state, indoor} | None}]}.

Run: python3 scripts/fetch_mlb_venues.py [--days N]   (default: today + 3 days)
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "mlb_board.json"
SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/scoreboard?dates={d}"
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


def fetch(days: int = 3) -> dict:
    today = datetime.now(timezone.utc).date()
    games = []
    for i in range(days + 1):
        d = today + timedelta(days=i)
        board = _get(SCOREBOARD.format(d=d.strftime("%Y%m%d")))
        games.extend(g for g in (parse_event(e) for e in board.get("events", [])) if g)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "ESPN MLB scoreboard (free)",
        "n_games": len(games),
        "games": games,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3, help="days ahead of today to include")
    args = ap.parse_args()
    result = fetch(args.days)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"{result['n_games']} MLB games (today + {args.days}d) -> {OUT.name}")
