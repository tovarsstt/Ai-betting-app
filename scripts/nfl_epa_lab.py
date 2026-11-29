#!/usr/bin/env python3
"""nfl_epa_lab.py — pre-registered test (docs/prereg_nfl_20261129.md): do opponent-adjusted EPA ratings + a QB adjustment add anything over
the closing line, or predict the move from the opening line? Research only: nothing here feeds the engine unless it passes.

  python3 scripts/nfl_epa_lab.py --games games.csv --pbp-dir DIR [--pbp-dir DIR2] --stage select
  python3 scripts/nfl_epa_lab.py ... --stage final --openers openers.jsonl        # holdout 2024-2026: run once
  python3 scripts/nfl_epa_lab.py ... --stage timing     # next week: which way each line tends to move (run after the week's last game)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HALF_LIVES, RIDGES = (6, 10, 16, 24), (2.0, 6.0, 15.0, 40.0)
SELECT, VALIDATE, HOLDOUT = range(2017, 2022), range(2022, 2024), range(2024, 2027)
WINDOW, OFFSEASON_WEEKS = 40, 6            # rating memory in week-index units; an offseason ages data by 6 extra weeks
PLAYS, DROPBACKS = 63.0, 38.0              # per team per game: turns per-play EPA into points
QB_HALF_LIFE, QB_SHRINK, QB_PRIOR = 24, 150.0, -0.05
ALPHA = 0.05 / 4
OLD_TEAMS = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
CACHE = Path.home() / ".cache" / "nflverse"                # pbp_YYYY.csv.gz + games.csv (nflverse/nfldata releases)


def team_games(pbp_dirs: list[Path], seasons) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(offence EPA per team-game, QB EPA per game) from play-by-play, garbage time removed."""
    teams, qbs = [], []
    for y in seasons:
        f = next((d / f"pbp_{y}.csv.gz" for d in pbp_dirs if (d / f"pbp_{y}.csv.gz").exists()), None)
        if f is None:
            raise FileNotFoundError(f"pbp_{y}.csv.gz not found in {pbp_dirs}")
        p = pd.read_csv(f, usecols=["game_id", "posteam", "defteam", "play_type", "epa", "wp", "qb_dropback", "id"], low_memory=False)
        p = p[p.play_type.isin(["pass", "run"]) & p.epa.notna() & p.wp.between(0.025, 0.975)]
        teams.append(p.groupby(["game_id", "posteam", "defteam"]).epa.agg(["mean", "size"]).reset_index())
        q = p[(p.qb_dropback == 1) & p.id.notna()]
        qbs.append(q.groupby(["game_id", "posteam", "id"]).epa.agg(["sum", "size"]).reset_index())
    return pd.concat(teams, ignore_index=True), pd.concat(qbs, ignore_index=True)


def week_index(games: pd.DataFrame) -> pd.DataFrame:
    keys = games[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).reset_index(drop=True)
    keys["widx"] = np.arange(len(keys)) + OFFSEASON_WEEKS * (keys.season - keys.season.min())
    return games.merge(keys, on=["season", "week"])


def ridge_ratings(rows: pd.DataFrame, now: int, half_life: float, lam: float, teams: dict) -> np.ndarray:
    """[intercept, home, off x T, def x T]. Only team dummies are penalised."""
    n_t, n = len(teams), len(rows)
    X = np.zeros((n, 2 + 2 * n_t))
    X[:, 0] = 1.0
    X[:, 1] = rows.is_home.values
    X[np.arange(n), 2 + rows.off_i.values] = 1.0
    X[np.arange(n), 2 + n_t + rows.def_i.values] = 1.0
    w = 0.5 ** ((now - rows.widx.values) / half_life) * rows["size"].values / PLAYS
    pen = np.r_[1e-6, 1e-6, np.full(2 * n_t, lam)]
    return np.linalg.solve((X * w[:, None]).T @ X + np.diag(pen), (X * w[:, None]).T @ rows["mean"].values)


def qb_values(q: pd.DataFrame, now: int) -> tuple[dict, dict]:
    """QB id -> shrunk EPA/dropback; team -> value of the passers it has used lately (what the team rating already contains)."""
    w = 0.5 ** ((now - q.widx.values) / QB_HALF_LIFE)
    a = pd.DataFrame({"id": q.id.values, "team": q.posteam.values, "s": q["sum"].values * w, "n": q["size"].values * w})
    by_qb = a.groupby("id")[["s", "n"]].sum()
    val = ((by_qb.s + QB_SHRINK * QB_PRIOR) / (by_qb.n + QB_SHRINK)).to_dict()
    a["vn"] = a.id.map(val) * a.n
    t = a.groupby("team")[["vn", "n"]].sum()
    return val, (t.vn / t.n).to_dict()


def features(games: pd.DataFrame, tg: pd.DataFrame, qbg: pd.DataFrame, half_life: float, lam: float, lag: int = 1) -> pd.DataFrame:
    """One row per game using only games with widx <= target - lag (lag=2 hides the previous week: the anti-lookahead control)."""
    teams = {t: i for i, t in enumerate(sorted(set(games.home_team) | set(games.away_team)))}
    meta = games[["game_id", "widx", "home_team", "location"]]
    t = tg.merge(meta, on="game_id")
    t["is_home"] = ((t.posteam == t.home_team) & (t.location != "Neutral")).astype(float)
    t["off_i"], t["def_i"] = t.posteam.map(teams), t.defteam.map(teams)
    q = qbg.merge(games[["game_id", "widx"]], on="game_id")
    starts = pd.concat([games[["widx", "home_team", "home_qb_id"]].set_axis(["widx", "team", "qb"], axis=1),
                        games[["widx", "away_team", "away_qb_id"]].set_axis(["widx", "team", "qb"], axis=1)]).sort_values("widx")
    out = []
    for now, wk in games.groupby("widx"):
        past = t[(t.widx <= now - lag) & (t.widx > now - WINDOW)]
        if past.widx.nunique() < 6:
            continue
        b = ridge_ratings(past, now, half_life, lam, teams)
        val, team_base = qb_values(q[(q.widx <= now - lag) & (q.widx > now - 3 * WINDOW)], now)
        last = starts[(starts.widx <= now - lag)].groupby("team").qb.last().to_dict()
        n_t = len(teams)
        for g in wk.itertuples():
            h, a = teams[g.home_team], teams[g.away_team]
            home = 0.0 if g.location == "Neutral" else 1.0
            hp = b[0] + b[1] * home + b[2 + h] + b[2 + n_t + a]
            ap = b[0] + b[2 + a] + b[2 + n_t + h]
            delta = lambda team, qb: (val.get(qb, QB_PRIOR) - team_base.get(team, QB_PRIOR)) * DROPBACKS if isinstance(qb, str) else 0.0
            row = {"game_id": g.game_id, "epa_margin": (hp - ap) * PLAYS, "epa_total": (hp + ap) * PLAYS, "home_flag": home,
                   "rest_diff": g.home_rest - g.away_rest, "indoor": float(g.roof in ("dome", "closed"))}
            for tag, hq, aq in (("act", g.home_qb_id, g.away_qb_id), ("prior", last.get(g.home_team), last.get(g.away_team))):
                dh, da = delta(g.home_team, hq), delta(g.away_team, aq)
                row[f"qb_diff_{tag}"], row[f"qb_sum_{tag}"] = dh - da, dh + da
            out.append(row)
    return games.merge(pd.DataFrame(out), on="game_id")


def walk_forward_predict(d: pd.DataFrame, cols: list[str], target: str, seasons) -> pd.Series:
    """Linear map fitted on every earlier season only."""
    pred = pd.Series(np.nan, index=d.index)
    for y in seasons:
        tr, te = d[(d.season < y) & d[target].notna()], d[d.season == y]
        if len(tr) < 200 or not len(te):
            continue
        X = np.c_[np.ones(len(tr)), tr[cols].values]
        beta = np.linalg.lstsq(X, tr[target].values, rcond=None)[0]
        pred.loc[te.index] = np.c_[np.ones(len(te)), te[cols].values] @ beta
    return pred


def ols(y: np.ndarray, *xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and heteroskedasticity-robust (HC1) standard errors, intercept first."""
    X = np.c_[np.ones(len(y)), np.column_stack(xs)]
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    r = y - X @ b
    cov = inv @ (X.T * r ** 2) @ X @ inv * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(cov))


def side_record(pick_gap: np.ndarray, real_gap: np.ndarray, k: float, price_home=None, price_away=None) -> str:
    """Take the model's side when it disagrees by >= k; real_gap = result minus the line taken."""
    m = (np.abs(pick_gap) >= k) & (real_gap != 0)
    side, res = np.sign(pick_gap[m]), np.sign(pick_gap[m]) * np.sign(real_gap[m])
    w, l = int((res > 0).sum()), int((res < 0).sum())
    if w + l == 0:
        return "no bets"
    price = np.where(side > 0, price_home[m], price_away[m]) if price_home is not None else np.full(w + l, 1.909)
    price = np.where(np.isfinite(price), price, 1.909)
    profit = np.where(res > 0, price - 1, -1.0)
    be = float(np.mean(1 / price))
    p = stats.binomtest(w, w + l, be, alternative="greater").pvalue
    return f"{w}-{l} = {w / (w + l):.1%} (break-even {be:.1%}) ROI {profit.mean():+.1%} one-sided p={p:.3f}"


def next_week(g: pd.DataFrame) -> pd.Series:
    """Mask of the first week in which no game has been played yet (this week's leftovers are already past their opening line)."""
    wk = g.groupby(["season", "week"]).result.apply(lambda r: r.isna().all())
    todo = wk[wk]
    if not len(todo):
        return pd.Series(False, index=g.index)
    season, week = todo.index[0]
    return (g.season == season) & (g.week == week)


def load(args, last_season: int, upcoming: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = pd.read_csv(args.games)
    g = g[(g.season >= 2015) & (g.season <= last_season)]
    g = g[g.result.notna() | (next_week(g) if upcoming else False)].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD_TEAMS)
    tg, qbg = team_games([Path(p) for p in args.pbp_dir], range(2015, last_season + 1))
    for frame, cols in ((tg, ("posteam", "defteam")), (qbg, ("posteam",))):
        for c in cols:
            frame[c] = frame[c].replace(OLD_TEAMS)
    return week_index(g), tg, qbg


def select(args) -> None:
    games, tg, qbg = load(args, 2023)
    results = []
    for hl in HALF_LIVES:
        for lam in RIDGES:
            d = features(games, tg, qbg, hl, lam)
            d["pred"] = walk_forward_predict(d, ["epa_margin", "qb_diff_act", "rest_diff", "home_flag"], "result", range(2017, 2024))
            sel = d[d.season.isin(SELECT)].dropna(subset=["pred"])
            results.append((np.abs(sel.result - sel.pred).mean(), hl, lam, d))
    results.sort(key=lambda r: r[0])
    mae, hl, lam, d = results[0]
    print(f"selected on 2017-2021: half-life={hl} ridge={lam} | margin MAE {mae:.3f}")
    for name, seasons in (("select 2017-21", SELECT), ("validate 2022-23", VALIDATE)):
        s = d[d.season.isin(seasons)].dropna(subset=["pred", "spread_line"])
        b, se = ols(s.result.values, s.spread_line.values, (s.pred - s.spread_line).values)
        print(f"{name}: n={len(s)} MAE model {np.abs(s.result - s.pred).mean():.3f} | close {np.abs(s.result - s.spread_line).mean():.3f} | c={b[2]:+.3f}±{se[2]:.3f}")
        print(f"   ATS gap>=2: {side_record((s.pred - s.spread_line).values, (s.result - s.spread_line).values, 2)}")
    Path(args.out).write_text(json.dumps({"half_life": hl, "ridge": lam}))


def parse_openers(path: str) -> pd.DataFrame:
    """ESPN odds -> home expected margin (nflverse sign) and prices, opening and closing, from the first provider that has an opener."""
    num = lambda v: np.nan if v in (None, "") else (0.0 if str(v).upper() in ("PK", "EVEN") else float(str(v).lstrip("ou")))
    rows = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        o = next((o for o in r.get("odds", []) if o["open_home_spread"] is not None), None)
        if not o:
            continue
        rows.append({"game_id": r["game_id"], "provider": o["provider"], "open": -num(o["open_home_spread"]), "espn_close": -num(o["close_home_spread"]),
                     "open_ph": num(o["open_home_spread_price"]), "open_pa": num(o["open_away_spread_price"]),
                     "open_total": num(o["open_total"]), "espn_close_total": num(o["close_total"])})
    return pd.DataFrame(rows)


def final(args) -> None:
    cfg = json.loads(Path(args.out).read_text())
    games, tg, qbg = load(args, 2026)
    op = parse_openers(args.openers)
    frames = {}
    for lag in (1, 2):
        d = features(games, tg, qbg, cfg["half_life"], cfg["ridge"], lag=lag)
        d["pred_close"] = walk_forward_predict(d, ["epa_margin", "qb_diff_act", "rest_diff", "home_flag"], "result", range(2017, 2027))
        d["pred_open"] = walk_forward_predict(d, ["epa_margin", "qb_diff_prior", "rest_diff", "home_flag"], "result", range(2017, 2027))
        d["pred_total"] = walk_forward_predict(d, ["epa_total", "qb_sum_act", "indoor"], "total", range(2017, 2027))
        frames[lag] = d[d.season.isin(HOLDOUT)].merge(op, on="game_id", how="left")
    s = frames[1].dropna(subset=["pred_close", "spread_line"])
    print(f"HOLDOUT 2024-2026, config {cfg}, n={len(s)} | alpha per test {ALPHA}")
    ok = s.dropna(subset=["espn_close"])
    print(f"sign check: corr(ESPN close, nflverse close)={np.corrcoef(ok.espn_close, ok.spread_line)[0, 1]:.3f}, mean |diff| {np.abs(ok.espn_close - ok.spread_line).mean():.2f}")

    print("\nH1  margin vs CLOSE")
    b, se = ols(s.result.values, s.spread_line.values, (s.pred_close - s.spread_line).values)
    print(f"  MAE model {np.abs(s.result - s.pred_close).mean():.3f} | close {np.abs(s.result - s.spread_line).mean():.3f}")
    print(f"  c = {b[2]:+.3f} ± {se[2]:.3f}  one-sided p={1 - stats.norm.cdf(b[2] / se[2]):.4f}")
    for k in (0, 2, 4):
        print(f"  ATS gap>={k}: {side_record((s.pred_close - s.spread_line).values, (s.result - s.spread_line).values, k)}")

    for lag in (1, 2):
        o = frames[lag].dropna(subset=["pred_open", "open"])
        move, gap = (o.spread_line - o.open).values, (o.pred_open - o.open).values
        b, se = ols(move, gap)
        print(f"\nH2  line move, lag {lag} (n={len(o)}; mean |move| {np.abs(move).mean():.2f})")
        print(f"  c = {b[1]:+.3f} ± {se[1]:.3f}  one-sided p={1 - stats.norm.cdf(b[1] / se[1]):.2e}")
        for k in (2, 4):
            m = (np.abs(gap) >= k) & (move != 0)
            toward = float((np.sign(gap[m]) == np.sign(move[m])).mean())
            clv = float((np.sign(gap[np.abs(gap) >= k]) * move[np.abs(gap) >= k]).mean())
            print(f"  gap>={k}: line moved toward the model {toward:.1%} of {int(m.sum())} moves | avg points gained vs close {clv:+.2f}")
        print(f"H3  bet at the OPEN price, lag {lag}")
        for k in (0, 2, 4):
            print(f"  gap>={k}: {side_record(gap, (o.result - o.open).values, k, o.open_ph.values, o.open_pa.values)}")
        if lag == 1:
            for y, part in o.groupby("season"):
                print(f"    {y} gap>=2: {side_record((part.pred_open - part.open).values, (part.result - part.open).values, 2, part.open_ph.values, part.open_pa.values)}")

    t = frames[1].dropna(subset=["pred_total", "total_line"])
    b, se = ols(t.total.values, t.total_line.values, (t.pred_total - t.total_line).values)
    print(f"\nH4  total vs CLOSE (n={len(t)}): MAE model {np.abs(t.total - t.pred_total).mean():.3f} | close {np.abs(t.total - t.total_line).mean():.3f}")
    print(f"  c = {b[2]:+.3f} ± {se[2]:.3f}  one-sided p={1 - stats.norm.cdf(b[2] / se[2]):.4f}")
    for k in (2, 4):
        print(f"  O/U gap>={k}: {side_record((t.pred_total - t.total_line).values, (t.total - t.total_line).values, k)}")
    frames[1].to_csv(Path(args.out).with_name("holdout_predictions.csv"), index=False)


def timing_signal(model_line: float, current: float, min_gap: float = 2.0) -> str:
    """Which way the line tends to move (pre-registered H2). Both numbers are home expected margin. It is NOT a pick: betting it did not profit (H3)."""
    gap = model_line - current
    if abs(gap) < min_gap:
        return "sin señal"
    return "tiende a moverse hacia el LOCAL" if gap > 0 else "tiende a moverse hacia la VISITA"


def timing(args) -> None:
    cfg = {"half_life": 24, "ridge": 6.0}                                  # chosen on 2017-2021, never re-tuned
    games, tg, qbg = load(args, 2026, upcoming=True)
    d = features(games, tg, qbg, cfg["half_life"], cfg["ridge"])
    d["pred"] = walk_forward_predict(d, ["epa_margin", "qb_diff_prior", "rest_diff", "home_flag"], "result", range(2017, 2027))
    u = d[d.result.isna() & d.pred.notna()]
    if not len(u):
        raise SystemExit("no unplayed week in games.csv")
    played = games[games.result.notna()]
    print(f"Semana {int(u.week.iloc[0])} {int(u.season.iloc[0])} | datos hasta {played.gameday.max()} | línea mostrada = local, formato casa de apuestas")
    print("Señal de TIEMPO, no de ganador: dice si la línea tiende a moverse. Probada contra la apertura (63% de acierto en dirección; apostarla NO dio ganancia).")
    for g in u.sort_values("gameday").itertuples():
        line = "sin línea" if pd.isna(g.spread_line) else f"{-g.spread_line:+.1f}"
        huge = "" if pd.isna(g.spread_line) or abs(g.pred - g.spread_line) < 6 else "  [diferencia de 6+: revisar lesiones, el mercado suele saber algo]"
        sig = "-" if pd.isna(g.spread_line) else timing_signal(g.pred, g.spread_line)
        print(f"  {g.away_team:3s} @ {g.home_team:3s} línea {line:>9s} | modelo {-g.pred:+.1f} | {sig}{huge}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", default=str(CACHE / "games.csv"))
    ap.add_argument("--pbp-dir", action="append")
    ap.add_argument("--stage", choices=["select", "final", "timing"], required=True)
    ap.add_argument("--openers")
    ap.add_argument("--out", default="nfl_epa_config.json")
    a = ap.parse_args()
    a.pbp_dir = a.pbp_dir or [str(CACHE)]
    {"select": select, "final": final, "timing": timing}[a.stage](a)
