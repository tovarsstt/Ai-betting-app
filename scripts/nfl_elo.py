#!/usr/bin/env python3
"""nfl_elo.py — score-only NFL Elo + the sim/Elo margin blend (2026-11-13).

Why: walk-forward 2026 (136 games, params refit each week with no look-ahead), the drive sim's margin MAE was 10.01 (market 9.49) and its
margins are ~0.5x the market's. A plain Elo on final scores (538-style MOV multiplier, home field, 1/3 regression between seasons) adds what the
sim misses. Blend weights were fitted on the 2024-25 walk-forward (388 games, weeks 6-18) and only then tested on 2026 weeks 5-9:
margin MAE sim 10.31 -> blend 9.46 (market 9.35), win-prob logloss .674 -> .620 (market .602). Weeks 1-4 the Elo still carries last season and the
blend was WORSE (10.36 vs 9.68), so the layer only switches on once the current season has >= MIN_WEEKS weeks played.

  python3 scripts/nfl_elo.py ratings            current ratings (from /tmp/kg/nflverse pbp 2023..now)
  python3 scripts/nfl_elo.py game AWAY@HOME      Elo expected home margin
"""
from __future__ import annotations
import functools, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NFLV = Path("/tmp/kg/nflverse")
BLEND = ROOT / "data" / "nfl_elo_blend.json"
K, HFA, REV, PPE, BASE = 20.0, 48.0, 0.33, 25.0, 1505.0
MIN_WEEKS = 4


@functools.lru_cache(maxsize=4)
def _games_cached(years: tuple, stamp: tuple) -> pd.DataFrame:
    fr = []
    for y in years:
        f = NFLV / f"pbp_{y}.csv.gz"
        if not f.exists(): continue
        d = pd.read_csv(f, usecols=["game_id", "season", "season_type", "week", "game_date", "home_team", "away_team", "total_home_score", "total_away_score", "location"], low_memory=False, compression="gzip")
        d = d[d.season_type.isin(["REG", "POST"])]
        fr.append(d.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), date=("game_date", "first"), home=("home_team", "first"), away=("away_team", "first"),
                                           hs=("total_home_score", "max"), as_=("total_away_score", "max"), loc=("location", "first")).reset_index())
    return pd.concat(fr).sort_values(["date", "game_id"]).reset_index(drop=True)


def _games(years=(2023, 2024, 2025, 2026)) -> pd.DataFrame:
    """Final score of every game. Cached per process, keyed by the pbp files' mtime/size (reading + grouping 4 seasons took ~5 s and was repeated for EVERY game of a slate and every live tick).
    Treat the returned frame as read-only."""
    files = [NFLV / f"pbp_{y}.csv.gz" for y in years]
    stamp = tuple((f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else None for f in files)
    return _games_cached(tuple(years), stamp)


STALE_DAYS = 120     # newest game older than this -> the "current season" in the data is last season's: no weeks played yet in the new one


def ratings(games: pd.DataFrame | None = None, asof: str | None = None) -> tuple[dict, int, int]:
    """(ratings, current season, weeks played in it), applying every game in order.
    asof='YYYY-MM-DD': only games BEFORE that date (point-in-time ratings: a pregame number for a game that is already in the pbp must not contain its own result).
    With the default data (games=None) and no games yet in the new season (newest game > STALE_DAYS old) weeks is 0, so the Elo layer stays off in week 1 (it used to read last
    season's 22 weeks and switch ON with ratings that had not been regressed to the mean)."""
    g = _games() if games is None else games
    if asof is not None: g = g[g.date < asof]
    R, season = {}, None
    for r in g.itertuples():
        if r.season != season:
            season = r.season; R = {t: BASE + (1 - REV) * (v - BASE) for t, v in R.items()}
        rh, ra = R.get(r.home, BASE), R.get(r.away, BASE); hfa = 0.0 if str(r.loc).lower() == "neutral" else HFA
        diff = rh + hfa - ra; m = r.hs - r.as_; res = 1.0 if m > 0 else 0.0 if m < 0 else 0.5; exp = 1 / (1 + 10 ** (-diff / 400))
        mult = np.log(abs(m) + 1) * 2.2 / (abs(diff if m > 0 else -diff) * 0.001 + 2.2)
        R[r.home] = rh + K * mult * (res - exp); R[r.away] = ra - K * mult * (res - exp)
    cur = int(g.season.max()); weeks = int(g[(g.season == cur)].week.nunique())
    if games is None:
        ref = pd.Timestamp(asof) if asof else pd.Timestamp.today()
        if (ref - pd.Timestamp(g.date.max())).days > STALE_DAYS: weeks = 0
    return R, cur, weeks


def expected_margin(R: dict, home: str, away: str, neutral: bool = False) -> float:
    return (R.get(home, BASE) + (0.0 if neutral else HFA) - R.get(away, BASE)) / PPE


def blend_target(sim_mean_margin: float, elo_margin: float) -> float:
    w = json.loads(BLEND.read_text())["late_weights"]
    return float(w[0] + w[1] * sim_mean_margin + w[2] * elo_margin)


def tilt_margin(X: np.ndarray, target: float, seed: int = 779) -> np.ndarray:
    """Re-weight simulated games (exponential tilt on home-away margin) so the mean margin hits `target`; rows resampled, every stat column stays consistent."""
    M = X[:, 0] - X[:, 1]; shift = target - M.mean()
    if abs(shift) < 0.05: return X
    Mc = M - M.mean(); lo, hi = -0.5, 0.5
    for _ in range(60):
        lam = (lo + hi) / 2; w = np.exp(lam * Mc); m = float((w * Mc).sum() / w.sum()); lo, hi = (lam, hi) if m < shift else (lo, lam)
    w = np.exp(lam * Mc); w /= w.sum()
    return X[np.random.default_rng(seed).choice(len(X), size=len(X), p=w)]


def apply(X: np.ndarray, home: str, away: str, neutral: bool = False, asof: str | None = None) -> tuple[np.ndarray, dict]:
    """Engine hook: returns (X, info). No-op until the current season has MIN_WEEKS weeks of results. asof = kickoff date: ratings use only earlier games (no look-ahead when re-running a played slate)."""
    R, cur, weeks = ratings(asof=asof)
    info = {"season": cur, "weeks_played": weeks, "active": weeks >= MIN_WEEKS}
    if not info["active"]: return X, info
    em = expected_margin(R, home, away, neutral); sm = float((X[:, 0] - X[:, 1]).mean()); tgt = blend_target(sm, em)
    info.update({"elo_margin": round(em, 2), "sim_margin": round(sm, 2), "target_margin": round(tgt, 2)})
    return tilt_margin(X, tgt), info


if __name__ == "__main__":
    R, cur, weeks = ratings()
    if len(sys.argv) > 2 and sys.argv[1] == "game":
        a, h = sys.argv[2].split("@"); print(f"{sys.argv[2]}: Elo home margin {expected_margin(R, h, a):+.1f} (season {cur}, {weeks} weeks played)")
    else:
        for t, v in sorted(R.items(), key=lambda kv: -kv[1]): print(f"{t:4s} {v:7.1f}")
