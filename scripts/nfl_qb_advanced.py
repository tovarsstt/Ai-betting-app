"""
nfl_qb_advanced.py — real QB advanced efficiency metrics, computed from
nflverse play-by-play. This is what PFR's and ESPN's advanced-stats pages
show; rather than scrape either site (fragile, ToS-risk, and both are HTML
pages, not APIs), the same real per-play data (sportsdataverse.nfl.load_nfl_pbp)
already flowing through nfl_style.py is enough to compute the metrics
ourselves — same math, real inputs, no scraping.

ANY/A (Adjusted Net Yards per Attempt) — Pro-Football-Reference's own
standard formula, the single number their advanced passing table leads with:
    (pass_yards + 20*pass_TD - 45*INT - sack_yards_lost) / (attempts + sacks)

A sack in nflverse PBP is logged as its own play_type=="pass" row with
yards_gained already negative (the yardage lost) — so summing yards_gained
across every play_type=="pass" row for a passer gives (pass_yards -
sack_yards_lost) directly, and counting those same rows gives
(attempts + sacks) directly. No separate sack-yardage field needed.

aDOT (average depth of target) — air_yards per target, ESPN's own "how far
down the field" advanced metric.
"""
from __future__ import annotations

import math
from typing import Optional


def _is_real_number(v) -> bool:
    """True for a usable numeric value — filters out both None and pandas'
    NaN floats (`to_dict("records")` on a DataFrame leaves NaN as a float
    object, not None, so `is not None` alone lets it through and poisons any
    sum() it touches)."""
    return isinstance(v, (int, float)) and not math.isnan(v)

TD_BONUS = 20.0
INT_PENALTY = 45.0


def qb_advanced_stats(plays: list[dict]) -> Optional[dict]:
    """plays = every play_type=='pass' row for ONE passer (sacks included,
    per the module docstring). None on no pass plays — no fabricated 0-for-0
    stat line."""
    pass_plays = [p for p in plays if p.get("play_type") == "pass"]
    if not pass_plays:
        return None
    n = len(pass_plays)   # attempts + sacks, by construction

    net_yards = sum(p.get("yards_gained") or 0.0 for p in pass_plays)
    n_td = sum(1 for p in pass_plays if p.get("pass_touchdown"))
    n_int = sum(1 for p in pass_plays if p.get("interception"))
    n_complete = sum(1 for p in pass_plays if p.get("complete_pass"))
    n_sacks = sum(1 for p in pass_plays if p.get("sack"))
    n_attempts = n - n_sacks

    targets = [p for p in pass_plays if _is_real_number(p.get("air_yards"))]
    epa_sum = sum(p.get("epa") or 0.0 for p in pass_plays)

    any_a = (net_yards + TD_BONUS * n_td - INT_PENALTY * n_int) / n

    return {
        "plays": n,
        "attempts": n_attempts,
        "sacks": n_sacks,
        "completions": n_complete,
        "completion_pct": round(n_complete / n_attempts, 3) if n_attempts else None,
        "pass_tds": n_td,
        "interceptions": n_int,
        "any_a": round(any_a, 2),
        "epa_per_dropback": round(epa_sum / n, 4),
        "adot": round(sum(p["air_yards"] for p in targets) / len(targets), 2) if targets else None,
        "sack_rate": round(n_sacks / n, 3),
    }
