#!/usr/bin/env python3
"""nfl_prop_direct.py — P(over) de una prop de yardas por JUGADOR, sin simulador: bitacora propia (media de 17 juegos, media de 5, juegos de titular) + guion del partido
(puntos esperados del equipo y total) -> prediccion lineal; la dispersion es la distribucion real de y/prediccion.

Validacion fuera de muestra (entrena <=2024, prueba 2025-26, lineas en 0.6 a 1.4 de la prediccion): P(over) pronosticada vs real dentro de ~3 puntos en yardas de recepcion y acarreo
y dentro de ~1 punto en yardas de pase (docs/calibracion_sgp_20261218.md). El simulador solo aporta la DEPENDENCIA entre piernas (nfl_sgp_ticket.anchor_marginals).

  python3 scripts/nfl_prop_direct.py fit      # reescribe data/nfl_prop_direct.json desde data/nfl_player_logs.parquet y data/nfl_wrte_games.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "data" / "nfl_player_logs.parquet"
MODEL = ROOT / "data" / "nfl_prop_direct.json"
# stat -> (columna, columna de volumen, volumen medio minimo de los ultimos 6 juegos para ser "regular" ANTES del partido)
STATS = {"recY": ("receiving_yards", "targets", 4), "rushY": ("rushing_yards", "carries", 8), "passY": ("passing_yards", "attempts", 20), "rbRecY": ("receiving_yards", "targets", 3),
         # 2026-12-22, same recipe validated out of sample on nflverse 2020-2026: receptions, pass attempts / completions / TDs, rush attempts
         "recN": ("receptions", "targets", 4), "rbRecN": ("receptions", "targets", 3), "passAtt": ("attempts", "attempts", 20), "passComp": ("completions", "attempts", 20),
         "passTD": ("passing_tds", "attempts", 20), "rushAtt": ("carries", "carries", 8)}
POS = {"recY": ["WR", "TE"], "rushY": ["RB"], "passY": ["QB"], "rbRecY": ["RB"], "recN": ["WR", "TE"], "rbRecN": ["RB"], "passAtt": ["QB"], "passComp": ["QB"], "passTD": ["QB"], "rushAtt": ["RB"]}
# Usage features (all from PRIOR games): snap share of the last game and of the last 6, share of his team's targets / carries, pass attempts per game. Chosen per market out of sample (docs/calibracion_nfl_2020_20261222.md).
_QB, _RUSH, _REC, _RBREC = ("snap_pct_last", "attempts_p6"), ("snap_pct_last", "snap_pct_p6", "car_share_p6"), ("snap_pct_last", "snap_pct_p6", "tgt_share_p6"), ("snap_pct_last", "tgt_share_p6")
USAGE = {"passY": _QB, "passAtt": _QB, "passComp": _QB, "passTD": _QB, "rushY": _RUSH, "rushAtt": _RUSH, "recY": _REC, "recN": _REC, "rbRecY": _RBREC, "rbRecN": _RBREC}
RECENCY = ("y_last", "y_m3")                      # last game and mean of the last 3: the 17 and 5 game means alone ignored the freshest form (passing yards: -3.6 SE of log-loss)
MIN_GAMES, WINDOW, RECENT, VOL_WINDOW = 4, 17, 5, 6
# A QB who is not regular by his last 6 games (cameos) is projected from his past starts (>= 15 attempts). Out of sample 2025-26, 55 such starters:
# mean error 83 -> 66 yards, pinball 31.0 -> 23.6, mean prediction 146 -> 190 against 199 real. Regular starters stay on every game (doing the same for them was a wash).
START_ATTEMPTS = 15
QUANTILES = np.linspace(0.005, 0.995, 199)
Z_BINS, RIDGE = 5, 2e-3                          # y/pred spread is estimated inside 5 bins of predicted level (a 250 yard QB is not a 150 yard QB scaled up): -6.4 SE of log-loss on passing yards


def _features(m17, m5, n, imp, total) -> np.ndarray:
    m17, m5, n, imp, total = (np.asarray(v, float) for v in (m17, m5, n, imp, total))
    return np.stack([np.ones_like(m17), m17, m5, np.minimum(n, WINDOW) / WINDOW * m17, (imp - 22.5) * m17 / 20, (total - 45) * m17 / 20], axis=-1)


def usage_columns(x: pd.DataFrame) -> pd.DataFrame:
    """Adds the usage features of each row from the player's PRIOR games only (x sorted by player, season, week): snap share last game / mean of the last 6, share of the team's
    targets / carries (last 6) and pass attempts per game (last 6). Columns the logs do not carry stay NaN, which the model reads as 'average'."""
    x = x.copy()
    for c in ("snap_pct", "tgt_share", "car_share"):
        if c not in x:
            x[c] = np.nan
    g = x.groupby("player_id")
    x["snap_pct_last"] = g.snap_pct.shift(1)
    for new, c in (("snap_pct_p6", "snap_pct"), ("tgt_share_p6", "tgt_share"), ("car_share_p6", "car_share"), ("attempts_p6", "attempts")):
        x[new] = g[c].transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=2).mean()) if c in x else np.nan
    return x


def build_base(logs: pd.DataFrame, stat: str) -> pd.DataFrame:
    """One row per player-game: y, m17, m5, n (all PRIOR games he played, cameos included), y_last / y_m3 (his last game, mean of his last 3), usage features, imp (team implied points), total.
    Rows are kept when his prior 6-game volume says he is a regular; nothing about the game being predicted is used (selecting on that game's own volume inflates every estimate)."""
    col, vol, thr = STATS[stat]
    x = logs[logs.position.isin(POS[stat])].sort_values(["player_id", "season", "week"]).copy()
    x["y"] = x[col].astype(float)
    g = x.groupby("player_id")
    x["m17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
    x["m5"] = g.y.transform(lambda s: s.shift(1).rolling(RECENT, min_periods=1).mean())
    x["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    x["y_last"] = g.y.shift(1)
    x["y_m3"] = g.y.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    x["v6"] = x[vol].fillna(0).groupby(x.player_id).transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    x["imp"] = x.total_line / 2 + x.exp_own / 2
    x = usage_columns(x)
    x = x[(x.n >= MIN_GAMES) & (x.v6 >= thr) & x.m17.notna() & x.imp.notna() & x.total_line.notna()]
    return x.rename(columns={"total_line": "total"})


def player_history(logs: pd.DataFrame, player_id: str, stat: str) -> tuple[list, float]:
    """(last 17 values, most recent first, volume mean of the last 6 games) for one player, from every game he has played."""
    col, vol, _ = STATS[stat]
    g = logs[logs.player_id == player_id].sort_values(["season", "week"], ascending=False)
    if stat == "passY" and len(g) and not is_regular(stat, float(g[vol].fillna(0).head(VOL_WINDOW).mean())):
        g = g[g[vol].fillna(0) >= START_ATTEMPTS]          # backup turned starter: a passing line is posted only when he starts, so his relief cameos say nothing
    return [float(v) for v in g[col].fillna(0).head(WINDOW)], float(g[vol].fillna(0).head(VOL_WINDOW).mean()) if len(g) else 0.0


def stat_for(col: str, pos: str | None) -> str | None:
    """Model key for a yardage column and the player's position. A RB's receiving yards have their own model: the WR/TE one overpredicted them
    (out of sample 2025-26, RBs with 4+ targets: mean 33.1 predicted vs 29.2 real, P(over) 57% vs 47% real; log-loss on book-like lines 0.678 -> 0.641)."""
    if col == "receiving_yards":
        return "rbRecY" if pos == "RB" else "recY"
    return {"rushing_yards": "rushY", "passing_yards": "passY"}.get(col)


def is_regular(stat: str, vol6: float) -> bool:
    return vol6 >= STATS[stat][2]


def extra_names(stat: str) -> list[str]:
    return list(RECENCY) + list(USAGE.get(stat, ()))


def _design(m: dict, m17, m5, n, imp, total, extras: dict) -> np.ndarray:
    """Design matrix of a stat model. Base columns as always; each extra (recency, usage) is standardized with the training mean / sd (missing -> 0 = average player),
    clipped at 4 sd, and enters twice: alone and scaled by the player's level (m17 / training mean), so a usage signal moves a 90 yard player more than a 30 yard one."""
    X = _features(m17, m5, n, imp, total)
    names = m.get("extra", [])
    if not names:
        return X
    A = np.stack([np.clip(np.nan_to_num((np.asarray(extras[c], float) - mu) / sd, nan=0.0), -4, 4) for c, mu, sd in zip(names, m["mu"], m["sd"])], axis=1)
    return np.hstack([X, A * (np.asarray(m17, float)[:, None] / m["ref"]), A])


def fit_rows(b: pd.DataFrame, stat: str) -> dict:
    """Ridge fit of y on the design above, then the distribution of y / prediction inside Z_BINS bins of predicted level (training rows only; the caller holds out whatever it tests on)."""
    names = extra_names(stat)
    for c in names:
        if c not in b:
            b = b.assign(**{c: np.nan})
    mu = [float(b[c].mean()) if b[c].notna().any() else 0.0 for c in names]
    sd = [float(b[c].std()) if b[c].notna().sum() > 1 and b[c].std() > 1e-6 else 1.0 for c in names]
    m = {"extra": names, "mu": mu, "sd": sd, "ref": float(b.m17.mean())}
    X = _design(m, b.m17, b.m5.fillna(b.m17), b.n, b.imp, b.total, {c: b[c].values for c in names})
    R = np.eye(X.shape[1]) * len(b) * RIDGE; R[0, 0] = 0.0
    coef = np.linalg.solve(X.T @ X + R, X.T @ b.y.values)
    pred = np.maximum(X @ coef, 1.0); ratio = b.y.values / pred
    edges = np.quantile(pred, np.linspace(0, 1, Z_BINS + 1)[1:-1]); k = np.searchsorted(edges, pred)
    z = [np.quantile(ratio[k == j] if (k == j).any() else ratio, QUANTILES) for j in range(Z_BINS)]
    return {"b": coef.round(5).tolist(), "extra": names, "mu": [round(v, 5) for v in mu], "sd": [round(v, 5) for v in sd], "ref": round(m["ref"], 4), "edges": np.round(edges, 3).tolist(),
            "z": np.round(z, 4).tolist(), "n": int(len(b)), "seasons": [int(b.season.min()), int(b.season.max())]}


def fit(logs: pd.DataFrame) -> dict:
    out = {}
    for stat in STATS:
        if STATS[stat][0] not in logs or STATS[stat][1] not in logs:                           # logs built before a column existed: skip that market instead of failing
            continue
        b = build_base(logs, stat)
        if len(b) >= 200:
            out[stat] = fit_rows(b, stat)
    return out


TD_PRIOR, TD_PRIOR_N, TD_MIN_GAMES, TD_MIN_TGT = 0.12, 8, 4, 3.0
TD_USAGE = ("snap_pct_p6", "snap_pct_last", "tgt_share_p6")         # WR/TE only: out of sample 2022-26 log-loss -0.0024 (-3.0 SE, 4 of 5 years). Red zone targets and nflverse expected TDs added nothing.


def _td_features(flags_sum, n, tgt6, imp, uso=None) -> np.ndarray:
    rate = (np.asarray(flags_sum, float) + TD_PRIOR * TD_PRIOR_N) / (np.asarray(n, float) + TD_PRIOR_N)
    cols = [np.ones_like(rate), np.log(rate / (1 - rate)), np.asarray(tgt6, float) / 5, (np.asarray(imp, float) - 22.5) / 5]
    return np.stack(cols if uso is None else cols + [uso[:, i] for i in range(uso.shape[1])], axis=-1)


def _td_uso(usage: dict | None, names, mu, sd, n: int) -> np.ndarray:
    """Standardized usage columns (missing -> 0 = average player), one row per game, constant over the games when built from one player's usage."""
    u = usage or {}
    return np.tile([float(np.clip(np.nan_to_num((u.get(c, float("nan")) - m) / d, nan=0.0), -4, 4)) for c, m, d in zip(names, mu, sd)], (n, 1))


def fit_td(wrte: pd.DataFrame, logs: pd.DataFrame) -> dict:
    """Logistic model of a WR/TE scoring a receiving TD: his own shrunk TD-game rate over the last 17 games, targets per game (last 6), his team's implied points and his usage (snap share, share of team targets).
    Out of sample (train <=2024, test 2025-26) predicted vs real by quintile: 0.122/0.120, 0.169/0.165, 0.211/0.220, 0.264/0.262, 0.370/0.364."""
    from scipy.optimize import minimize
    lg = usage_columns(logs.sort_values(["player_id", "season", "week"]))
    w = wrte.merge(lg[["player_id", "season", "week", "exp_own", "total_line", *TD_USAGE]], on=["player_id", "season", "week"], how="left").sort_values(["player_id", "season", "week"])
    w["y"] = (w.td >= 1).astype(float)
    g = w.groupby("player_id")
    w["s17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).sum())
    w["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    w["tgt6"] = g.tgt.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["imp"] = w.total_line / 2 + w.exp_own / 2
    w = w[(w.n >= TD_MIN_GAMES) & (w.tgt6 >= TD_MIN_TGT) & w.imp.notna()]
    mu = [float(w[c].mean()) if w[c].notna().any() else 0.0 for c in TD_USAGE]
    sd = [float(w[c].std()) if w[c].notna().sum() > 1 and w[c].std() > 1e-6 else 1.0 for c in TD_USAGE]
    X, y = _td_features(w.s17, w.n, w.tgt6, w.imp, np.clip(np.nan_to_num((w[list(TD_USAGE)].values - mu) / sd, nan=0.0), -4, 4)), w.y.values
    nll = lambda b: float(-(y * -np.logaddexp(0, -X @ b) + (1 - y) * -np.logaddexp(0, X @ b)).mean())
    return {"b": minimize(nll, np.zeros(X.shape[1]), method="BFGS").x.round(5).tolist(), "uso": list(TD_USAGE), "uso_mu": [round(v, 5) for v in mu], "uso_sd": [round(v, 5) for v in sd],
            "n": int(len(w)), "seasons": [int(w.season.min()), int(w.season.max())]}


def td_history(wrte: pd.DataFrame, player_id: str) -> tuple[list, float]:
    """(TD-game flags of the last 17 games, most recent first; targets per game over the last 6)."""
    g = wrte[wrte.player_id == player_id].sort_values(["season", "week"], ascending=False)
    return [bool(v >= 1) for v in g.td.head(WINDOW)], float(g.tgt.head(VOL_WINDOW).mean()) if len(g) else 0.0


def p_td(model: dict, flags_recent_first, tgt6: float, imp: float, usage: dict | None = None) -> float | None:
    """P(receiving TD) or None without enough games or regular targets. usage = player_usage(); missing pieces count as the average player. Models saved before 2026-12-22 ignore it."""
    flags = list(flags_recent_first)[:WINDOW]
    if "b" not in model or len(flags) < TD_MIN_GAMES or tgt6 < TD_MIN_TGT:
        return None
    uso = _td_uso(usage, model["uso"], model["uso_mu"], model["uso_sd"], 1) if "uso" in model else None
    return float(np.clip(1 / (1 + np.exp(-(_td_features([sum(flags)], [len(flags)], [tgt6], [imp], uso)[0] @ np.array(model["b"])))), 0.01, 0.99))


RB_TD_PRIOR, RB_TD_MIN_CAR = 0.25, 6.0


RB_TD_USAGE = ("snap_pct_p6", "snap_pct_last", "car_share_p6", "tgt_share_p6")      # out of sample 2022-26 RB any-TD log-loss -0.0025 (-1.7 SE): kept because its calibration slope also improved (1.06 -> 1.02)


def _rb_td_features(flags_sum, n, car6, tgt6, imp, uso=None) -> np.ndarray:
    rate = (np.asarray(flags_sum, float) + RB_TD_PRIOR * TD_PRIOR_N) / (np.asarray(n, float) + TD_PRIOR_N)
    cols = [np.ones_like(rate), np.log(rate / (1 - rate)), np.asarray(car6, float) / 15, np.asarray(tgt6, float) / 4, (np.asarray(imp, float) - 22.5) / 5]
    return np.stack(cols if uso is None else cols + [uso[:, i] for i in range(uso.shape[1])], axis=-1)


def fit_rb_td(rb: pd.DataFrame, logs: pd.DataFrame) -> dict:
    """Logistic model of a RB scoring any TD (rush or catch): own shrunk TD-game rate (last 17), carries and targets per game (last 6), team implied points.
    Out of sample (train 2022-24, test 2025-26, 3,470 RB games): log-loss 0.625 vs 0.667 constant; by quintile 0.22/0.25, 0.30/0.31, 0.37/0.32, 0.45/0.42, 0.60/0.63.
    The team share of carries at the 5 or closer added nothing over volume."""
    from scipy.optimize import minimize
    lg = usage_columns(logs.sort_values(["player_id", "season", "week"]))
    w = rb.merge(lg[["player_id", "season", "week", "exp_own", "total_line", *RB_TD_USAGE]], on=["player_id", "season", "week"], how="left").sort_values(["player_id", "season", "week"])
    w["y"] = (w.td >= 1).astype(float)
    g = w.groupby("player_id")
    w["s17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).sum())
    w["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    w["car6"] = g.car.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["tgt6"] = g.tgt.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["imp"] = w.total_line / 2 + w.exp_own / 2
    w = w[(w.n >= TD_MIN_GAMES) & (w.car6 >= RB_TD_MIN_CAR) & w.imp.notna() & w.tgt6.notna()]
    mu = [float(w[c].mean()) if w[c].notna().any() else 0.0 for c in RB_TD_USAGE]
    sd = [float(w[c].std()) if w[c].notna().sum() > 1 and w[c].std() > 1e-6 else 1.0 for c in RB_TD_USAGE]
    X, y = _rb_td_features(w.s17, w.n, w.car6, w.tgt6, w.imp, np.clip(np.nan_to_num((w[list(RB_TD_USAGE)].values - mu) / sd, nan=0.0), -4, 4)), w.y.values
    nll = lambda b: float(-(y * -np.logaddexp(0, -X @ b) + (1 - y) * -np.logaddexp(0, X @ b)).mean())
    return {"b": minimize(nll, np.zeros(X.shape[1]), method="BFGS").x.round(5).tolist(), "uso": list(RB_TD_USAGE), "uso_mu": [round(v, 5) for v in mu], "uso_sd": [round(v, 5) for v in sd],
            "n": int(len(w)), "seasons": [int(w.season.min()), int(w.season.max())]}


def rb_td_history(rb: pd.DataFrame, player_id: str) -> tuple[list, float, float]:
    """(TD-game flags of the last 17 games, most recent first; carries and targets per game over the last 6)."""
    g = rb[rb.player_id == player_id].sort_values(["season", "week"], ascending=False)
    if not len(g):
        return [], 0.0, 0.0
    return [bool(v >= 1) for v in g.td.head(WINDOW)], float(g.car.head(VOL_WINDOW).mean()), float(g.tgt.head(VOL_WINDOW).mean())


def p_rb_td(model: dict, flags_recent_first, car6: float, tgt6: float, imp: float, usage: dict | None = None) -> float | None:
    """P(RB scores any TD) or None without enough games or regular carries. usage = player_usage(); missing pieces count as the average player. Models saved before 2026-12-22 ignore it."""
    flags = list(flags_recent_first)[:WINDOW]
    if "b" not in model or len(flags) < TD_MIN_GAMES or car6 < RB_TD_MIN_CAR:
        return None
    uso = _td_uso(usage, model["uso"], model["uso_mu"], model["uso_sd"], 1) if "uso" in model else None
    return float(np.clip(1 / (1 + np.exp(-(_rb_td_features([sum(flags)], [len(flags)], [car6], [tgt6], [imp], uso)[0] @ np.array(model["b"])))), 0.01, 0.99))


def load() -> dict:
    return json.loads(MODEL.read_text()) if MODEL.exists() else {}


def player_usage(logs: pd.DataFrame, player_id: str) -> dict | None:
    """Usage features of a player for his NEXT game, from the logs: snap share of his last game and of the last 6, share of his team's targets / carries (last 6), attempts (last 6).
    None when the logs carry no snap counts (then predictions use the average player)."""
    g = logs[logs.player_id == player_id].sort_values(["season", "week"], ascending=False)
    if not len(g) or "snap_pct" not in g:
        return None
    m6 = lambda c: float(g[c].head(VOL_WINDOW).mean()) if c in g and g[c].head(VOL_WINDOW).notna().sum() >= 2 else float("nan")
    last = g.snap_pct.iloc[0]
    return {"snap_pct_last": float(last) if pd.notna(last) else float("nan"), "snap_pct_p6": m6("snap_pct"), "tgt_share_p6": m6("tgt_share"), "car_share_p6": m6("car_share"), "attempts_p6": m6("attempts")}


def predict(model: dict, stat: str, vals_recent_first, imp: float, total: float, usage: dict | None = None) -> float | None:
    """Predicted yards (or count), or None without enough games / model. usage = player_usage(); missing pieces count as the average player."""
    vals = [float(v) for v in vals_recent_first][:WINDOW]
    m = model.get(stat)
    if m is None or len(vals) < MIN_GAMES:
        return None
    ex = {"y_last": vals[0], "y_m3": float(np.mean(vals[:3])), **{c: float("nan") for c in USAGE.get(stat, ())}, **(usage or {})}
    X = _design(m, [np.mean(vals)], [np.mean(vals[:RECENT])], [len(vals)], [imp], [total], {c: [ex.get(c, float("nan"))] for c in m.get("extra", [])})
    return max(float(X[0] @ np.array(m["b"])), 1.0)


def p_over(model: dict, stat: str, vals_recent_first, line: float, imp: float, total: float, usage: dict | None = None) -> float | None:
    """P(value > line) from the empirical y/prediction distribution of the bin of his predicted level (clipped away from 0 and 1)."""
    pred = predict(model, stat, vals_recent_first, imp, total, usage)
    if pred is None:
        return None
    z = np.asarray(model[stat]["z"], float)
    if z.ndim == 2:                                                    # models saved before 2026-12-22 have one distribution for everybody
        z = z[int(np.searchsorted(model[stat]["edges"], pred))]
    return float(np.clip(np.mean(z > line / pred), 0.01, 0.99))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        m = fit(pd.read_parquet(LOGS))
        import nfl_wrte_props as W
        logs = pd.read_parquet(LOGS)
        m["tdWR"] = fit_td(pd.read_parquet(W.GAMES_FILE), logs)
        rb_file = ROOT / "data" / "nfl_rb_games.parquet"                # scripts/build_nfl_rb_games.py
        if rb_file.exists():
            m["tdRB"] = fit_rb_td(pd.read_parquet(rb_file), logs)
        MODEL.write_text(json.dumps(m))
        print({k: (v["n"], v["seasons"]) for k, v in m.items()})
    else:
        print(__doc__)
