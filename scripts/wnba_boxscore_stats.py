"""
wnba_boxscore_stats.py — pure box-score efficiency math for WNBA teams.

fetch_wnba_form.py only ever sees the final score of a game. A team can win
by out-rebounding a cold shooting night, or lose despite elite shooting —
these stats separate "were they actually the better team" from "did the ball
go in that night", using real per-game box-score totals (no invented number).

Aggregates are computed on SEASON TOTALS, not an average of per-game ratios —
averaging a handful of single-game percentages is noisy in a way the standard
box-score-stats convention (NBA/WNBA advanced stats included) avoids by
summing makes/attempts first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


def effective_fg_pct(fgm: float, fg3m: float, fga: float) -> Optional[float]:
    """eFG% — a made 3 counts 1.5x a made 2, since it's worth 1.5x the points.
    None on zero attempts rather than a fake 0%."""
    if not fga:
        return None
    return round((fgm + 0.5 * fg3m) / fga, 4)


def ast_to_tov(ast: float, tov: float) -> Optional[float]:
    """None on zero turnovers (undefined ratio, not infinite)."""
    if not tov:
        return None
    return round(ast / tov, 3)


def pace_proxy(fga: float, fta: float, tov: float) -> float:
    """Standard per-game possessions ESTIMATE (FGA + 0.44*FTA + TOV) — the
    real box score has no possession count, this is the accepted proxy."""
    return round(fga + 0.44 * fta + tov, 2)


@dataclass(frozen=True)
class TeamGameBox:
    """One team's raw box-score totals for one game, plus what the OPPONENT
    shot in that same game (from the opponent's own box-score row) — needed
    for the "allowed" side of each metric."""
    fgm: float
    fga: float
    fg3m: float
    fta: float
    tov: float
    ast: float
    reb: float
    opp_fgm: float
    opp_fga: float
    opp_fg3m: float
    opp_reb: float


def aggregate_team_box(games: list[TeamGameBox]) -> Optional[dict]:
    """Season aggregate from real per-game box scores. None on an empty
    schedule — no games on file means no number, not a zero."""
    if not games:
        return None
    n = len(games)
    fgm = sum(g.fgm for g in games)
    fga = sum(g.fga for g in games)
    fg3m = sum(g.fg3m for g in games)
    fta = sum(g.fta for g in games)
    tov = sum(g.tov for g in games)
    ast = sum(g.ast for g in games)
    reb = sum(g.reb for g in games)
    opp_fgm = sum(g.opp_fgm for g in games)
    opp_fga = sum(g.opp_fga for g in games)
    opp_fg3m = sum(g.opp_fg3m for g in games)
    opp_reb = sum(g.opp_reb for g in games)

    return {
        "gp": n,
        "efg_pct": effective_fg_pct(fgm, fg3m, fga),
        "efg_pct_allowed": effective_fg_pct(opp_fgm, opp_fg3m, opp_fga),
        "reb_diff_pg": round((reb - opp_reb) / n, 2),
        "ast_to_tov": ast_to_tov(ast, tov),
        "pace_proxy": round(pace_proxy(fga, fta, tov) / n, 2),
    }
