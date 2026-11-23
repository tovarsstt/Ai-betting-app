#!/usr/bin/env python3
"""
fetch_cfb_ratings.py — real per-team CFB offense/defense/score-event rates
PLUS the talent-composite correction that makes this a genuine CFB model
instead of an NFL-model copy-paste (see cfb_talent_adjust.py's docstring for
why that correction is necessary here and not in the NFL version).

Reuses nfl_style.py / nfl_score_events.py's functions directly — CFB's
play-by-play (sportsdataverse.cfb.load_cfb_pbp) shares the exact same schema
(nflverse-family), so the offense/defense/coach/TD-FG-rate math is identical
sport-agnostic code, not a rewrite.

Writes data/cfb_ratings.json:
    { "teams": { "Georgia Bulldogs": {
          "offense": {...}, "defense": {...}, "score_offense": {...},
          "score_defense": {...}, "coach": "...",
          "talent_composite": float, "talent_z": float } },
      "season": 2026, "weeks_included": N, "generated_at": ... }

Run: python3 scripts/fetch_cfb_ratings.py [--season 2026] [--weeks 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cfb_pbp_adapter import normalize_cfb_row
from cfb_talent_adjust import talent_percentiles
from nfl_score_events import opponent_allowed_rates, team_score_rates
from nfl_style import defense_profile, offense_profile

OUT = Path(__file__).parent.parent / "data" / "cfb_ratings.json"


def build(season: int, weeks: int | None = None) -> dict:
    import sportsdataverse.cfb as cfb   # imported lazily — network/package dependency

    pbp = cfb.load_cfb_pbp(seasons=[season], return_as_pandas=True)
    raw_rows = pbp.to_dict("records")
    if not raw_rows:
        raise SystemExit(f"no CFB play-by-play for {season} — nothing to build from")
    rows = [normalize_cfb_row(r) for r in raw_rows]
    if weeks is not None:
        rows = [r for r in rows if r.get("week") is not None and r["week"] <= weeks]

    talent_df = cfb.load_cfb_team_talent(seasons=[season], return_as_pandas=True)
    talent_raw = {r["team"]: r["talent_composite"] for r in talent_df.to_dict("records")
                  if r.get("team") and r.get("talent_composite") is not None}
    talent_z = talent_percentiles(talent_raw)

    by_offense: dict[str, list[dict]] = {}
    by_defense: dict[str, list[dict]] = {}
    for r in rows:
        pt, dt = r.get("posteam"), r.get("defteam")
        if pt:
            by_offense.setdefault(pt, []).append(r)
        if dt:
            by_defense.setdefault(dt, []).append(r)

    all_teams = set(by_offense) | set(by_defense) | set(talent_raw)
    teams = {}
    for team in all_teams:
        off_plays = by_offense.get(team, [])
        def_plays = by_defense.get(team, [])
        off = offense_profile(off_plays)
        if off is not None:
            off.pop("shotgun_rate", None)   # not tracked by this data source — never a real 0%
        dfn = defense_profile(def_plays)
        score_off = team_score_rates(off_plays)
        score_def = opponent_allowed_rates(def_plays)
        if off is None and dfn is None and team not in talent_raw:
            continue
        entry = {}
        if off is not None:
            entry["offense"] = off
        if dfn is not None:
            entry["defense"] = dfn
        if score_off is not None:
            entry["score_offense"] = score_off
        if score_def is not None:
            entry["score_defense"] = score_def
        # no coach field: cfbfastR's play-by-play doesn't carry it (real gap,
        # not fabricated — see cfb_pbp_adapter.py's docstring)
        if team in talent_raw:
            entry["talent_composite"] = talent_raw[team]
            entry["talent_z"] = round(talent_z[team], 3)
        teams[team] = entry

    return {
        "teams": teams,
        "season": season,
        "weeks_included": weeks,
        "n_teams": len(teams),
        "n_teams_with_talent": len(talent_raw),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "cfbfastR play-by-play + 247/On3 talent composite (sportsdataverse.cfb)",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--weeks", type=int, default=None, help="cap to weeks <= N (avoids leaking future games)")
    args = ap.parse_args()
    result = build(args.season, args.weeks)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"CFB ratings for {result['n_teams']} teams "
          f"({result['n_teams_with_talent']} with talent data) -> {OUT.name}")
