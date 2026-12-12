#!/usr/bin/env python3
"""
fetch_uefa_odds_lineups.py — historical Champions/Europa League prices + starting XIs from ESPN.

ESPN's soccer summary keeps the DraftKings line (1X2 moneyline, total, spread) and the starting XI
for FINISHED matches. That gives UEFA games a market price to validate against — until now only the
5 domestic leagues had closing odds (match_stats.csv). Free, no key.

Output (idempotent, keyed on ESPN event id):
    data/soccer/uefa_odds.csv      one row per match: names as club_results.csv, scores, DK 1X2/total
    data/soccer/uefa_lineups.jsonl one line per match: starting XIs + formations

Run: python3 scripts/fetch_uefa_odds_lineups.py [--since 2024-08-01]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

DATA = Path(__file__).parent.parent / "data" / "soccer"
ODDS_CSV = DATA / "uefa_odds.csv"
LINEUPS = DATA / "uefa_lineups.jsonl"
SLUGS = {"uefa.champions": "Champions League", "uefa.europa": "Europa League"}
LEAGUE_SETS = {
    "uefa": {"slugs": SLUGS, "odds": ODDS_CSV, "lineups": LINEUPS},
    "domestic": {"slugs": {"eng.1": "Premier League", "esp.1": "La Liga", "ita.1": "Serie A", "ger.1": "Bundesliga", "fra.1": "Ligue 1"},
                 "odds": DATA / "domestic_odds.csv", "lineups": DATA / "domestic_lineups.jsonl"},
}
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
FIELDS = ["event_id", "date", "league", "home_team", "away_team", "hg", "ag",
          "ml_home", "ml_draw", "ml_away", "total", "over", "under", "spread"]
WORKERS = 8


def _get(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=25) as r:  # no UA: ESPN refuses spoofed ones
        return json.load(r)


def parse_summary(s: dict) -> dict | None:
    """Odds + score + XI from one ESPN summary; None when the full 1X2 moneyline is missing."""
    odds = (s.get("odds") or [None])[0]
    if not odds:
        return None
    try:
        ml = (float(odds["homeTeamOdds"]["moneyLine"]), float(odds["drawOdds"]["moneyLine"]),
              float(odds["awayTeamOdds"]["moneyLine"]))
    except (KeyError, TypeError, ValueError):
        return None
    sides = {c.get("homeAway"): c for c in s["header"]["competitions"][0]["competitors"]}
    if "home" not in sides or "away" not in sides:
        return None
    ros = {r.get("homeAway"): r for r in s.get("rosters") or []}

    def xi(side: str) -> list[str]:
        return [p["athlete"]["displayName"] for p in (ros.get(side) or {}).get("roster", []) if p.get("starter")]

    return {
        "home": sides["home"]["team"]["displayName"], "away": sides["away"]["team"]["displayName"],
        "hg": int(sides["home"]["score"]), "ag": int(sides["away"]["score"]),
        "ml_home": ml[0], "ml_draw": ml[1], "ml_away": ml[2],
        "total": odds.get("overUnder"), "over": odds.get("overOdds"), "under": odds.get("underOdds"),
        "spread": odds.get("spread"),
        "home_xi": xi("home"), "away_xi": xi("away"),
        "home_formation": (ros.get("home") or {}).get("formation"), "away_formation": (ros.get("away") or {}).get("formation"),
    }


def _dates(since: str, until: str | None = None) -> list[str]:
    """Every day from `since` to `until` (default today): scans ESPN scoreboards directly, no dependency on club_results.csv."""
    d, end = date.fromisoformat(since), date.fromisoformat(until) if until else date.today()
    return [(d + timedelta(days=i)).isoformat() for i in range((end - d).days + 1)]


def _done_ids(odds_csv: Path = ODDS_CSV) -> set[str]:
    if not odds_csv.exists():
        return set()
    with odds_csv.open() as f:
        return {r["event_id"] for r in csv.DictReader(f)}


def _job(task: tuple[str, str, str, str]) -> dict | None:
    slug, day, eid, league = task
    try:
        p = parse_summary(_get(f"{BASE}/{slug}/summary?event={eid}"))
    except (OSError, ValueError, KeyError):
        return None
    return {**p, "event_id": eid, "date": day, "league": league} if p else None


def _events(task: tuple[str, str, str]) -> list[tuple[str, str, str, str]]:
    slug, day, league = task
    try:
        sb = _get(f"{BASE}/{slug}/scoreboard?dates={day.replace('-', '')}")
    except (OSError, ValueError):
        return []
    return [(slug, day, e["id"], league) for e in sb.get("events", [])
            if (e.get("status") or {}).get("type", {}).get("completed")]


def run(since: str, which: str = "uefa") -> dict:
    import edge_api as e
    from fetch_club_results_espn import _rating_pool
    cfg = LEAGUE_SETS[which]
    odds_csv, lineups, slugs = cfg["odds"], cfg["lineups"], cfg["slugs"]
    pool = _rating_pool()
    done = _done_ids(odds_csv)
    with ThreadPoolExecutor(WORKERS) as ex:
        tasks = [t for ts in ex.map(_events, [(sl, d, slugs[sl]) for d in _dates(since) for sl in slugs]) for t in ts
                 if t[2] not in done]
        got = [r for r in ex.map(_job, tasks) if r]
    new_file = not odds_csv.exists()
    with odds_csv.open("a", newline="") as f, lineups.open("a") as lf:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for r in got:
            hk = (e.resolve_club(r["home"], pool) if pool else None) or r["home"]   # same naming rule as club_results
            ak = (e.resolve_club(r["away"], pool) if pool else None) or r["away"]
            w.writerow({**{k: r[k] for k in FIELDS if k in r}, "home_team": hk, "away_team": ak})
            lf.write(json.dumps({"event_id": r["event_id"], "date": r["date"], "home": hk, "away": ak,
                                 "home_xi": r["home_xi"], "away_xi": r["away_xi"],
                                 "home_formation": r["home_formation"], "away_formation": r["away_formation"]}) + "\n")
    return {"events_seen": len(tasks), "with_odds": len(got), "already_have": len(done)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2024-08-01")
    ap.add_argument("--set", dest="which", choices=sorted(LEAGUE_SETS), default="uefa")
    a = ap.parse_args()
    print(json.dumps(run(a.since, a.which)))
