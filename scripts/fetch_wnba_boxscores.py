#!/usr/bin/env python3
"""
fetch_wnba_boxscores.py — pulls real WNBA team box scores (sportsdataverse,
ESPN's official feed) and writes season efficiency stats per team.

Additive to fetch_wnba_form.py, not a replacement: that script counts wins/
margins from final scores only; this adds shooting efficiency, rebounding,
and ball-control numbers from the actual box score — a team can win by
out-rebounding a cold shooting night, this tells them apart. See
wnba_boxscore_stats.py for the pure math (independently unit-tested).

DISPLAY-ONLY for now: edge_api.py's real 1X2/spread pricing keeps using
WNBA_FORM (avg_margin / recent_margin) exactly as before. There is no
walk-forward backtest harness for WNBA pricing today (unlike soccer's
soccer_backtest.py), so this does NOT get wired into a probability number —
that would repeat the exact mistake soccer_stacking.py was built to catch
(see model_gate.py precedent: no unproven signal touches a real price).

Output (data/wnba_boxscore_form.json):
    { "teams": { name: {gp, efg_pct, efg_pct_allowed, reb_diff_pg,
                         ast_to_tov, pace_proxy} },
      "built": "YYYY-MM-DD", "source": "sportsdataverse (ESPN box scores)" }

Run: python3 scripts/fetch_wnba_boxscores.py [season_year]
"""
from __future__ import annotations

import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wnba_boxscore_stats import TeamGameBox, aggregate_team_box

OUT = Path(__file__).parent.parent / "data" / "wnba_boxscore_form.json"


def _rows_to_team_games(rows: list[dict]) -> dict[str, list[TeamGameBox]]:
    """One TeamGameBox per (team, game) — each raw row already carries both
    the team's own box score and enough of the opponent's for the "allowed"
    metrics IF the opponent's own row for that game_id is looked up too."""
    by_game: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_game[r["game_id"]][r["team_display_name"]] = r

    out: dict[str, list[TeamGameBox]] = defaultdict(list)
    for game_id, teams in by_game.items():
        if len(teams) != 2:
            continue   # incomplete game record — skip rather than guess
        (name_a, row_a), (name_b, row_b) = teams.items()
        for name, own, opp in ((name_a, row_a, row_b), (name_b, row_b, row_a)):
            out[name].append(TeamGameBox(
                fgm=own["field_goals_made"], fga=own["field_goals_attempted"],
                fg3m=own["three_point_field_goals_made"],
                fta=own["free_throws_attempted"], tov=own["turnovers"],
                ast=own["assists"], reb=own["total_rebounds"],
                opp_fgm=opp["field_goals_made"], opp_fga=opp["field_goals_attempted"],
                opp_fg3m=opp["three_point_field_goals_made"],
                opp_reb=opp["total_rebounds"],
            ))
    return out


def build(season: int) -> dict:
    import sportsdataverse.wnba as wnba   # imported lazily — network/package dependency

    box = wnba.load_wnba_team_boxscore(seasons=[season], return_as_pandas=True)
    rows = box.to_dict("records")
    if not rows:
        raise SystemExit(f"no WNBA box scores for {season} — sportsdataverse returned nothing")

    team_games = _rows_to_team_games(rows)
    teams = {}
    for name, games in team_games.items():
        # gp < 3 drops one-off exhibitions (WNBA All-Star "Team Coop"/"Team
        # Spoon" style rosters) — same floor fetch_wnba_form.py already uses.
        if len(games) < 3:
            continue
        agg = aggregate_team_box(games)
        if agg:
            teams[name] = agg

    return {
        "teams": teams,
        "built": datetime.date.today().isoformat(),
        "source": "sportsdataverse (ESPN box scores)",
        "season": season,
        "n_teams": len(teams),
    }


if __name__ == "__main__":
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else datetime.date.today().year
    result = build(yr)
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"box-score efficiency for {result['n_teams']} WNBA teams ({yr}) -> {OUT.name}")
