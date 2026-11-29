#!/usr/bin/env python3
"""nfl_props_fair.py — player-prop probabilities for ANY line from the book's main line.

The main line is the best single estimate of a player's day (our own prop models do not beat it). What it does not say is how likely
an alternate line is. That depends on the shape: how often a receiver gets zero, how fat the big-game tail is. The shape is learned from
2015-2025 play-by-play, using the player's median of his last 8 games as a stand-in line; nothing is fitted on 2026.
Pre-registered and tested on the 2026 posted lines (docs/prereg_nfl_20261129.md).

  python3 scripts/nfl_props_fair.py build                                   # writes data/nfl_props_fair.json
  python3 scripts/nfl_props_fair.py price --stat receiving_yards --line 55.5 [--alt 39.5 69.5]
  python3 scripts/nfl_props_fair.py backtest --lines data/prop_lines.jsonl --players players.csv --games games.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, poisson

from nfl_prop_line_study import STATS, actuals, last_pregame

ROOT = Path(__file__).resolve().parent.parent
SHAPES = ROOT / "data" / "nfl_props_fair.json"
CACHE = Path.home() / ".cache" / "nflverse"
YARDS = ("receiving_yards", "rushing_yards", "passing_yards")
COUNTS = ("receptions", "carries", "completions", "attempts", "passing_tds", "interceptions")
MIN_PROXY = {"receiving_yards": 8.0, "rushing_yards": 8.0, "passing_yards": 100.0, "receptions": 1.0, "carries": 3.0, "completions": 8.0,
             "attempts": 14.0, "passing_tds": 0.5, "interceptions": 0.0}
WINDOW, MIN_GAMES = 8, 4
N_QUANTILES = 200
PBP_COLS = ["game_id", "pass_attempt", "sack", "two_point_attempt", "complete_pass", "rush_attempt", "pass_touchdown", "interception",
            "receiver_player_id", "rusher_player_id", "passer_player_id", "receiving_yards", "rushing_yards", "passing_yards"]
ID_COL = {s: STATS[s][0] for s in STATS}


def player_history(pbp_dir: Path, seasons) -> pd.DataFrame:
    """One row per (stat, player, game) for games where the player had the relevant role, in date order."""
    frames = []
    for y in seasons:
        pbp = pd.read_csv(pbp_dir / f"pbp_{y}.csv.gz", usecols=PBP_COLS, low_memory=False)
        values = actuals(pbp)
        # a player "appeared" in a role if the ball went his way: targets count even when incomplete
        for role in ("receiver_player_id", "rusher_player_id", "passer_player_id"):
            seen = pbp[["game_id", role]].dropna().drop_duplicates()
            for stat, idc in ID_COL.items():
                if idc != role:
                    continue
                frames.append(pd.DataFrame({"stat": stat, "player": seen[role].values, "game_id": seen.game_id.values,
                                            "value": [float(values[stat].get((g, p), 0.0)) for g, p in seen.values]}))
    d = pd.concat(frames, ignore_index=True)
    key = d.game_id.str.split("_", expand=True)
    d["season"], d["week"] = key[0].astype(int), key[1].astype(int)
    return d.sort_values(["stat", "player", "season", "week"], kind="stable").reset_index(drop=True)


def with_proxy_line(h: pd.DataFrame) -> pd.DataFrame:
    """proxy = median of the player's previous WINDOW games (never including the game itself)."""
    prev = h.groupby(["stat", "player"]).value.transform(lambda v: v.shift(1).rolling(WINDOW, min_periods=MIN_GAMES).median())
    out = h.assign(proxy=prev).dropna(subset=["proxy"])
    return out[out.proxy >= out.stat.map(MIN_PROXY)]


def _window(proxy: np.ndarray, line: float, stat: str) -> np.ndarray:
    """Mask of history with a similar line; widens until there are enough games."""
    width = max(4.0 if stat in YARDS else 0.6, 0.15 * line)
    for _ in range(12):
        mask = np.abs(proxy - line) <= width
        if mask.sum() >= 800:
            return mask
        width *= 1.35
    return np.abs(proxy - line) <= width


def build_shapes(h: pd.DataFrame) -> dict:
    """For a grid of lines per stat: yards -> quantiles of actual/proxy; counts -> negative-binomial dispersion k."""
    out: dict = {"trained_on": [int(h.season.min()), int(h.season.max())], "stats": {}}
    for stat, part in h.groupby("stat"):
        proxy, value = part.proxy.values.astype(float), part.value.values.astype(float)
        grid = np.unique(np.round(np.quantile(proxy, np.linspace(0.02, 0.98, 25)) * 2) / 2)
        rows = []
        for line in grid:
            m = _window(proxy, line, stat)
            if stat in YARDS:
                ratio = np.clip(value[m], 0, None) / proxy[m]
                rows.append({"line": float(line), "n": int(m.sum()), "q": np.quantile(ratio, (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES).round(4).tolist()})
            else:
                mean, var = value[m].mean(), value[m].var()
                k = mean ** 2 / (var - mean) if var > mean * 1.02 else 200.0           # var <= mean means Poisson-like
                rows.append({"line": float(line), "n": int(m.sum()), "k": float(round(min(max(k, 0.3), 200.0), 3))})
        out["stats"][stat] = rows
    return out


def _nearest(rows: list[dict], line: float) -> dict:
    return min(rows, key=lambda r: abs(r["line"] - line))


def _count_mean(line: float, k: float, q_over: float) -> float:
    """Negative-binomial mean such that P(X > line | no push) = q_over."""
    lo, hi = 0.01, max(4 * line + 4, 8.0)
    k_floor = int(np.floor(line))
    for _ in range(50):
        mid = (lo + hi) / 2
        p = k / (k + mid)
        over = nbinom.sf(k_floor, k, p)
        push = nbinom.pmf(int(line), k, p) if float(line).is_integer() else 0.0
        lo, hi = (mid, hi) if over / max(1 - push, 1e-9) < q_over else (lo, mid)
    return (lo + hi) / 2


def over_probability(shapes: dict, stat: str, main_line: float, alt_line: float | None = None, q_over: float = 0.5) -> float:
    """P(Over alt_line | no push) given the book's main line and its no-vig Over probability (0.5 if unknown)."""
    if stat not in shapes["stats"]:
        raise KeyError(f"unknown stat {stat!r}; known: {', '.join(sorted(shapes['stats']))}")
    alt = main_line if alt_line is None else alt_line
    row = _nearest(shapes["stats"][stat], main_line)
    if stat in YARDS:
        ratio = np.asarray(row["q"])
        centre = np.quantile(ratio, 1 - q_over)                                         # the ratio the main line must sit at
        samples = main_line * ratio / max(centre, 1e-6)
        over = float(np.mean(samples > alt))
        return min(max(over, 0.005), 0.995)
    k = row["k"]
    mean = _count_mean(main_line, k, q_over)
    p = k / (k + mean)
    over = float(nbinom.sf(int(np.floor(alt)), k, p))
    push = float(nbinom.pmf(int(alt), k, p)) if float(alt).is_integer() else 0.0
    return min(max(over / max(1 - push, 1e-9), 0.005), 0.995)


# ── backtest on the posted 2026 lines ─────────────────────────────────────────
def alt_lines(stat: str, line: float) -> list[float]:
    if stat in YARDS:
        return sorted({np.floor(line * m) + 0.5 for m in (0.5, 0.75, 1.0, 1.25, 1.5)})
    return [x for x in (line - 2, line - 1, line, line + 1, line + 2) if x > 0]


def naive_over(stat: str, line: float, alt: float, sd: float) -> float:
    """The simple shape: bell curve for yards, Poisson for counts, centred so the main line is 50/50."""
    if stat in YARDS:
        return float(norm.sf((alt - line) / sd))
    lam = max(line + 1 / 6, 0.05)                                                     # Poisson median ~ mean - 1/6
    over = float(poisson.sf(int(np.floor(alt)), lam))
    push = float(poisson.pmf(int(alt), lam)) if float(alt).is_integer() else 0.0
    return over / max(1 - push, 1e-9)


def app_current(history: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The app's line_model_service.prop_price at the main line: player's EWMA (half-life 5 games, 0.6 carry across seasons) + game script.
    Opponent defence and absences stay at the function's default of 0. NaN where it has no model for the stat/position."""
    import line_model_service as lm
    kind = {("passing_yards", "QB"): ("pase_yds_QB", "attempts"), ("rushing_yards", "RB"): ("carrera_yds_RB", "carries"),
            ("receiving_yards", "WR"): ("recepcion_yds_WR", "receptions"), ("receiving_yards", "TE"): ("recepcion_yds_TE", "receptions"),
            ("receptions", "WR"): ("recepciones_WR", "receptions"), ("receptions", "RB"): ("recepciones_RB", "receptions")}
    out = np.full(len(rows), np.nan)
    series = {k: v for k, v in history.groupby(["stat", "player"])}
    for i, r in enumerate(rows.itertuples()):
        if (r.stat, r.pos) not in kind:
            continue
        model, volume = kind[(r.stat, r.pos)]

        def ewma(stat: str) -> float:
            s = series.get((stat, r.player))
            if s is None:
                return np.nan
            s = s[(s.season < 2026) | (s.week < r.week)]
            if len(s) < 4:
                return np.nan
            total = weight = 0.0
            season = None
            for x in s.itertuples():
                if season is not None and x.season != season:
                    total, weight = total * 0.6, weight * 0.6
                season = x.season
                total, weight = total * 0.5 ** (1 / 5) + x.value, weight * 0.5 ** (1 / 5) + 1
            return total / weight

        e_stat, e_vol = ewma(r.stat), ewma(volume)
        if np.isfinite(e_stat) and np.isfinite(e_vol):
            res = lm.prop_price(model, e_stat, e_vol, r.line, implied_pts=r.implied_pts, spread_team=r.spread_team, is_home=r.is_home)
            if res.get("status") == "OK":
                out[i] = res["p_over"] / max(1 - res.get("p_push", 0.0), 1e-9)
    return out


def graded_lines(lines_path: str, players_path: str, games_path: str, pbp_2026: Path) -> pd.DataFrame:
    props = last_pregame(lines_path)
    pl = pd.read_csv(players_path, usecols=["gsis_id", "espn_id", "position"], low_memory=False).dropna(subset=["gsis_id", "espn_id"])
    by_espn = {str(int(float(e))): (g, p) for g, e, p in zip(pl.gsis_id, pl.espn_id, pl.position)}
    gm = pd.read_csv(games_path, usecols=["game_id", "espn", "week", "home_team", "away_team", "spread_line", "total_line"])
    by_event = {str(int(r.espn)): r for r in gm.itertuples() if pd.notna(r.espn)}
    pbp = pd.read_csv(pbp_2026, usecols=PBP_COLS + ["posteam"], low_memory=False)
    values = actuals(pbp)
    team_of = {}
    for role in ("receiver_player_id", "rusher_player_id", "passer_player_id"):
        for g, p, t in pbp[["game_id", role, "posteam"]].dropna().values:
            team_of[(g, p)] = t
    rows = []
    for r in props.itertuples():
        who, game = by_espn.get(str(r.athlete)), by_event.get(str(r.event))
        if not who or game is None or (game.game_id, who[0]) not in team_of:
            continue
        home = team_of[(game.game_id, who[0])] == game.home_team
        spread_team = game.spread_line if home else -game.spread_line
        rows.append({"game_id": game.game_id, "week": game.week, "stat": r.stat, "player": who[0], "pos": who[1], "line": float(r.line),
                     "actual": float(values[r.stat].get((game.game_id, who[0]), 0.0)), "spread_team": spread_team,
                     "implied_pts": game.total_line / 2 + spread_team / 2, "is_home": float(home)})
    return pd.DataFrame(rows)


def clustered(new: np.ndarray, old: np.ndarray, games: np.ndarray, seed: int = 5) -> str:
    """Mean improvement with a 95% interval that resamples whole games (props of one game move together)."""
    d = pd.DataFrame({"d": old - new, "g": games}).dropna()
    per_game = d.groupby("g").d.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_game), (5000, len(per_game)))
    boot = per_game["sum"].values[idx].sum(axis=1) / per_game["size"].values[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = "MEJORA" if lo > 0 else "EMPEORA" if hi < 0 else "igual"
    return f"{np.nanmean(old[np.isfinite(new)]):.5f} -> {np.nanmean(new[np.isfinite(old)]):.5f} | mejora {d.d.mean():+.5f} IC95 [{lo:+.5f}, {hi:+.5f}] {verdict}"


def backtest(args) -> None:
    history = player_history(Path(args.pbp_dir), range(2015, 2027))
    train = with_proxy_line(history[history.season <= 2025])
    shapes = build_shapes(train)
    sd_ratio = {s: float((p.value / p.proxy).clip(0, 5).std()) for s, p in train.groupby("stat") if s in YARDS}
    graded = graded_lines(args.lines, args.players, args.games, Path(args.pbp_dir) / "pbp_2026.csv.gz")
    print(f"formas aprendidas con {len(train)} jugador-juegos 2015-2025 | examen: {len(graded)} líneas reales 2026, semanas {graded.week.min()}-{graded.week.max()}")
    recs = []
    for r in graded.itertuples():
        for alt in alt_lines(r.stat, r.line):
            if r.actual == alt:
                continue
            recs.append({"game_id": r.game_id, "stat": r.stat, "main": alt == r.line or (r.stat in YARDS and alt == np.floor(r.line) + 0.5),
                         "y": float(r.actual > alt), "new": over_probability(shapes, r.stat, r.line, alt),
                         "naive": naive_over(r.stat, r.line, alt, r.line * sd_ratio.get(r.stat, 0.6))})
    d = pd.DataFrame(recs)
    brier = lambda p: ((p - d.y) ** 2).values
    alts = ~d["main"]
    print("\nBrier, menor es mejor  ('old' -> 'new')")
    print(f"  líneas ALTERNAS  vs curva simple   {clustered(brier(d['new'])[alts], brier(d.naive)[alts], d.game_id.values[alts])}")
    print(f"  TODAS las líneas vs curva simple   {clustered(brier(d['new']), brier(d.naive), d.game_id.values)}")
    for stat, idx in d.groupby("stat").groups.items():
        m = d.index.isin(idx) & alts.values
        if m.sum() > 100:
            print(f"    {stat:16s} alternas n={m.sum():5d} {clustered(brier(d['new'])[m], brier(d.naive)[m], d.game_id.values[m])}")
    print("\nCalibración del motor nuevo en líneas alternas (dice X% -> pasó Y%)")
    a = d[alts]
    bins = pd.cut(a["new"], [0, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 1.0])
    for name, col in (("motor nuevo ", "new"), ("curva simple", "naive")):
        b = pd.cut(a[col], [0, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 1.0])
        t = a.groupby(b, observed=True).agg(dice=(col, "mean"), paso=("y", "mean"), n=("y", "size"))
        print(f"  {name}: " + " | ".join(f"{x.dice:.0%}->{x.paso:.0%} (n={int(x.n)})" for x in t.itertuples()))
    cur = app_current(history, graded)
    have = np.isfinite(cur)
    base = graded[have].reset_index(drop=True)
    keep = base.actual != base.line
    y = (base.actual > base.line).astype(float).values[keep]
    new_p = np.array([over_probability(shapes, r.stat, r.line) for r in base.itertuples()])[keep]
    print(f"\nLínea principal, contra el método de props que la app usa hoy (n={int(keep.sum())})")
    print(f"  {clustered((new_p - y) ** 2, (cur[have][keep] - y) ** 2, base.game_id.values[keep])}")
    conf = np.abs(cur[have][keep] - 0.5) >= 0.1
    side = np.where(cur[have][keep] > 0.5, y, 1 - y)
    print(f"  cuando el método actual decía 60%+ de un lado ({int(conf.sum())} props): decía {np.mean(np.maximum(cur[have][keep], 1 - cur[have][keep])[conf]):.0%} y acertó {side[conf].mean():.0%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "price", "backtest"])
    ap.add_argument("--pbp-dir", default=str(CACHE))
    ap.add_argument("--lines", default=str(ROOT / "data" / "prop_lines.jsonl"))
    ap.add_argument("--players", default=str(CACHE / "players.csv"))
    ap.add_argument("--games", default=str(CACHE / "games.csv"))
    ap.add_argument("--stat")
    ap.add_argument("--line", type=float)
    ap.add_argument("--alt", type=float, nargs="*", default=[])
    ap.add_argument("--over-prob", type=float, default=0.5, help="no-vig Over probability of the main line, if known")
    a = ap.parse_args()
    if a.cmd == "backtest":
        backtest(a)
        return
    if a.cmd == "build":
        shapes = build_shapes(with_proxy_line(player_history(Path(a.pbp_dir), range(2015, 2026))))
        SHAPES.write_text(json.dumps(shapes))
        print(f"saved {SHAPES} ({', '.join(sorted(shapes['stats']))})")
        return
    if not a.stat or a.line is None:
        raise SystemExit("price needs --stat and --line")
    shapes = json.loads(SHAPES.read_text())
    for alt in sorted({a.line, *a.alt, *alt_lines(a.stat, a.line)}):
        p = over_probability(shapes, a.stat, a.line, alt, a.over_prob)
        print(f"  {a.stat} {alt:g}: Over {p:6.1%} (justa {1 / p:.2f}) | Under {1 - p:6.1%} (justa {1 / (1 - p):.2f}){'  <- línea principal' if alt == a.line else ''}")


if __name__ == "__main__":
    main()
