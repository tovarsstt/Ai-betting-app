"""
cfb_pbp_adapter.py — normalizes cfbfastR's play-by-play schema (via
sportsdataverse.cfb.load_cfb_pbp) into the field names nfl_style.py /
nfl_score_events.py already expect.

Real, structural schema difference (confirmed 2026-09-25, not assumed): CFB's
source is cfbfastR/ESPN, not nflverse — different column names for the same
facts (EPA vs epa, pos_team vs posteam, statYardage vs yards_gained), a
missing play_type field (constructed here from boolean flags instead), and
no coach data or shotgun-formation flag at all — both are real gaps in this
data source, not something to fabricate a number for.
"""
from __future__ import annotations

from typing import Optional


def _play_type(row: dict) -> Optional[str]:
    """cfbfastR has no single play_type column — derive it from the same
    boolean flags a human would use to classify the play. A sack counts as a
    pass play (matches nfl_qb_advanced.py's ANY/A convention: sacks belong in
    the pass-attempt denominator, not treated as a separate category).

    Non-play marker rows ("END QUARTER", "END GAME") carry NaN, not 0, in
    every one of these flag columns — and bool(float('nan')) is True in
    Python, so a plain truthiness check here would misclassify them as pass
    plays (the exact bug confirmed on the NFL side in
    nfl_score_events.team_score_rates — see that fix's docstring). `== 1` is
    NaN-safe (NaN == 1 is False)."""
    if row.get("pass_attempt") == 1 or row.get("pass") == 1 or row.get("sack") == 1:
        return "pass"
    if row.get("rush") == 1:
        return "run"
    if row.get("fg_attempt") == 1:
        return "field_goal"
    if row.get("punt_play") == 1 or row.get("punt") == 1:
        return "punt"
    if row.get("kickoff_play") == 1:
        return "kickoff"
    return None


def normalize_cfb_row(row: dict) -> dict:
    """One cfbfastR play -> the nflverse-shaped dict nfl_style.py /
    nfl_score_events.py already consume. shotgun and home_coach/away_coach
    are genuinely absent from this source — left as None/0 rather than
    invented, and callers should not report a coach or shotgun_rate for CFB
    teams built from this adapter."""
    return {
        "play_type": _play_type(row),
        "down": row.get("down"),
        "yardline_100": row.get("start.yardsToEndzone"),
        "shotgun": 0,   # not tracked by this source — never a real 0%, just absent
        "epa": row.get("EPA"),
        "success": row.get("EPA_success"),
        "yards_gained": row.get("statYardage"),
        "posteam": row.get("pos_team"),
        "defteam": row.get("def_pos_team"),
        "home_team": row.get("homeTeamName"),
        "away_team": row.get("awayTeamName"),
        "home_coach": None,   # not available from this source
        "away_coach": None,
        "touchdown": row.get("touchdown"),
        "field_goal_attempt": row.get("fg_attempt"),
        "field_goal_result": row.get("field_goal_result"),
        "extra_point_attempt": row.get("xp_attempt"),
        "extra_point_result": row.get("extra_point_result"),
        "two_point_attempt": 1 if row.get("two_point_conv_result") is not None else 0,
        "two_point_conv_result": row.get("two_point_conv_result"),
        "game_id": row.get("game_id"),
        "week": row.get("week"),
    }
