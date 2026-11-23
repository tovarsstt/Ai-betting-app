#!/usr/bin/env python3
"""
fetch_nfl_score_events.py — real per-team TD/FG/XP/2pt rates from nflverse
play-by-play, for nfl_score_events.py's discrete Monte Carlo engine.

Writes data/nfl_score_events.json:
    { "teams": { "Buffalo Bills": {
          "offense": {games, td_per_game, fg_per_game, xp_pct,
                       two_pt_attempt_rate, two_pt_pct},
          "defense": {games, td_allowed_per_game, fg_allowed_per_game} } },
      "season": 2026, "weeks_included": 3, "generated_at": ... }

Run: python3 scripts/fetch_nfl_score_events.py [--season 2026] [--weeks 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_nfl_style import TEAM_NAMES
from nfl_score_events import opponent_allowed_rates, team_score_rates

OUT = Path(__file__).parent.parent / "data" / "nfl_score_events.json"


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
    for r in rows:
        pt, dt = r.get("posteam"), r.get("defteam")
        if pt:
            by_offense.setdefault(pt, []).append(r)
        if dt:
            by_defense.setdefault(dt, []).append(r)

    teams = {}
    for abbr, name in TEAM_NAMES.items():
        off = team_score_rates(by_offense.get(abbr, []))
        dfn = opponent_allowed_rates(by_defense.get(abbr, []))
        if off is None and dfn is None:
            continue
        entry = {}
        if off is not None:
            entry["offense"] = off
        if dfn is not None:
            entry["defense"] = dfn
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
    print(f"score-event rates for {result['n_teams']} NFL teams ({args.season}, weeks<= {args.weeks}) -> {OUT.name}")
