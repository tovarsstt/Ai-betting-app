"""
nfl_style.py — real offense/defense style profile from play-by-play, per team.

Caveman Locks' NFL model priced points scored/allowed but had no read on HOW a
team scores them — a run-first, ball-control offense and a shotgun-spam,
explosive-play offense can post the same ppg and play completely differently
against a given defense. Everything here is COUNTED from real nflverse
play-by-play rows (sportsdataverse.nfl.load_nfl_pbp) — no invented tendency.

Offense profile, per scrimmage play (pass/run only — kicks/kneels excluded):
    pass_rate / rush_rate       how often they choose to throw vs run
    shotgun_rate                shotgun snaps / scrimmage plays
    epa_per_play                expected-points-added per play (nflverse's own
                                 metric) — the standard single-number offense
                                 efficiency stat, not something invented here
    success_rate                nflverse's own play-success flag, per play
    explosive_pass_rate         pass plays gaining 20+ yards, of all passes
    explosive_rush_rate         run plays gaining 10+ yards, of all runs
    third_down_conv_rate        success rate on 3rd down specifically
    red_zone_pass_rate          pass rate inside the opponent 20 (yardline_100<=20)

Defense profile is the same shape from the OTHER side: what this defense
ALLOWS/FACES (grouped by defteam instead of posteam) — pass_rate_faced,
epa_allowed_per_play, success_rate_allowed.
"""
from __future__ import annotations

from typing import Optional

EXPLOSIVE_PASS_YARDS = 20
EXPLOSIVE_RUSH_YARDS = 10
RED_ZONE_YARDLINE = 20


def _scrimmage_plays(plays: list[dict]) -> list[dict]:
    return [p for p in plays if p.get("play_type") in ("pass", "run")]


def offense_profile(plays: list[dict]) -> Optional[dict]:
    """None on no scrimmage plays — a team with no snaps on file gets no
    number, not a fabricated league-average guess."""
    scrimmage = _scrimmage_plays(plays)
    if not scrimmage:
        return None
    n = len(scrimmage)
    passes = [p for p in scrimmage if p["play_type"] == "pass"]
    runs = [p for p in scrimmage if p["play_type"] == "run"]
    n_pass, n_run = len(passes), len(runs)

    epa_sum = sum(p.get("epa") or 0.0 for p in scrimmage)
    success_n = sum(1 for p in scrimmage if p.get("success"))
    shotgun_n = sum(1 for p in scrimmage if p.get("shotgun"))
    explosive_pass = sum(1 for p in passes if (p.get("yards_gained") or 0) >= EXPLOSIVE_PASS_YARDS)
    explosive_rush = sum(1 for p in runs if (p.get("yards_gained") or 0) >= EXPLOSIVE_RUSH_YARDS)

    third_downs = [p for p in scrimmage if p.get("down") == 3]
    third_conv = sum(1 for p in third_downs if p.get("success"))

    red_zone = [p for p in scrimmage if (p.get("yardline_100") if p.get("yardline_100") is not None else 100) <= RED_ZONE_YARDLINE]
    rz_pass = sum(1 for p in red_zone if p["play_type"] == "pass")

    return {
        "plays": n,
        "pass_rate": round(n_pass / n, 3),
        "rush_rate": round(n_run / n, 3),
        "shotgun_rate": round(shotgun_n / n, 3),
        "epa_per_play": round(epa_sum / n, 4),
        "success_rate": round(success_n / n, 3),
        "explosive_pass_rate": round(explosive_pass / n_pass, 3) if n_pass else None,
        "explosive_rush_rate": round(explosive_rush / n_run, 3) if n_run else None,
        "third_down_conv_rate": round(third_conv / len(third_downs), 3) if third_downs else None,
        "red_zone_pass_rate": round(rz_pass / len(red_zone), 3) if red_zone else None,
    }


def defense_profile(plays: list[dict]) -> Optional[dict]:
    """Same math, grouped by the plays this team DEFENDED (caller passes rows
    filtered to defteam == this team) — what they allow, not what they run."""
    scrimmage = _scrimmage_plays(plays)
    if not scrimmage:
        return None
    n = len(scrimmage)
    n_pass = sum(1 for p in scrimmage if p["play_type"] == "pass")
    epa_sum = sum(p.get("epa") or 0.0 for p in scrimmage)
    success_n = sum(1 for p in scrimmage if p.get("success"))

    return {
        "plays": n,
        "pass_rate_faced": round(n_pass / n, 3),
        "rush_rate_faced": round((n - n_pass) / n, 3),
        "epa_allowed_per_play": round(epa_sum / n, 4),
        "success_rate_allowed": round(success_n / n, 3),
    }


def latest_coach(team: str, plays: list[dict]) -> Optional[str]:
    """Most recent non-null coach name for `team` across its own rows —
    coach names ride along on every play row in nflverse's PBP, but a row's
    home_coach/away_coach only names THIS team's coach when this team was
    actually on that side of THAT SPECIFIC row (a team is home some weeks,
    away others — reading whichever field happened to be populated in the
    latest row, regardless of side, returns the OPPONENT's coach on any week
    this team played away)."""
    for p in reversed(plays):
        if p.get("home_team") == team and p.get("home_coach"):
            return p["home_coach"]
        if p.get("away_team") == team and p.get("away_coach"):
            return p["away_coach"]
    return None
