#!/usr/bin/env python3
"""
fetch_nfl_style.py — real per-team NFL offense/defense style + current coach,
from nflverse play-by-play (sportsdataverse.nfl.load_nfl_pbp).

Writes data/nfl_style.json:
    { "teams": { "Arizona Cardinals": {
          "offense": {...offense_profile...}, "defense": {...defense_profile...},
          "coach": "Jonathan Gannon" } },
      "season": 2026, "weeks_included": 3, "generated_at": ... }

Run: python3 scripts/fetch_nfl_style.py [--season 2026] [--weeks 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nfl_style import defense_profile, latest_coach, offense_profile

OUT = Path(__file__).parent.parent / "data" / "nfl_style.json"

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}


def build(season: int, weeks: int | None = None) -> dict:
    import sportsdataverse.nfl as nfl   # imported lazily — network/package dependency

    pbp = nfl.load_nfl_pbp(seasons=[season], return_as_pandas=True)
    if weeks is not None:
        pbp = pbp[pbp["week"] <= weeks]
    rows = pbp.to_dict("records")
    if not rows:
        raise SystemExit(f"no NFL play-by-play for {season} — nothing to build from")

    by_offense: dict[str, list[dict]] = {}
    by_defense: dict[str, list[dict]] = {}
    coach_rows: dict[str, list[dict]] = {}
    for r in rows:
        pt = r.get("posteam")
        dt = r.get("defteam")
        if pt:
            by_offense.setdefault(pt, []).append(r)
        if dt:
            by_defense.setdefault(dt, []).append(r)
        for side, team in (("home", r.get("home_team")), ("away", r.get("away_team"))):
            if team:
                coach_rows.setdefault(team, []).append(r)

    teams = {}
    for abbr, name in TEAM_NAMES.items():
        off = offense_profile(by_offense.get(abbr, []))
        dfn = defense_profile(by_defense.get(abbr, []))
        if off is None and dfn is None:
            continue
        entry = {}
        if off is not None:
            entry["offense"] = off
        if dfn is not None:
            entry["defense"] = dfn
        coach = latest_coach(abbr, coach_rows.get(abbr, []))
        if coach:
            entry["coach"] = coach
        teams[name] = entry

    return {
        "teams": teams,
        "season": season,
        "weeks_included": weeks,
        "n_teams": len(teams),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "nflverse play-by-play (sportsdataverse.nfl.load_nfl_pbp)",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--weeks", type=int, default=None, help="cap to weeks <= N (avoids leaking future games)")
    args = ap.parse_args()
    result = build(args.season, args.weeks)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"style profiles for {result['n_teams']} NFL teams ({args.season}, weeks<= {args.weeks}) -> {OUT.name}")
