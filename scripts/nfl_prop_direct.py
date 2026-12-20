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
STATS = {"recY": ("receiving_yards", "targets", 4), "rushY": ("rushing_yards", "carries", 8), "passY": ("passing_yards", "attempts", 20), "rbRecY": ("receiving_yards", "targets", 3)}
POS = {"recY": ["WR", "TE"], "rushY": ["RB"], "passY": ["QB"], "rbRecY": ["RB"]}
MIN_GAMES, WINDOW, RECENT, VOL_WINDOW = 4, 17, 5, 6
# A QB who is not regular by his last 6 games (cameos) is projected from his past starts (>= 15 attempts). Out of sample 2025-26, 55 such starters:
# mean error 83 -> 66 yards, pinball 31.0 -> 23.6, mean prediction 146 -> 190 against 199 real. Regular starters stay on every game (doing the same for them was a wash).
START_ATTEMPTS = 15
QUANTILES = np.linspace(0.005, 0.995, 199)


def _features(m17, m5, n, imp, total) -> np.ndarray:
    m17, m5, n, imp, total = (np.asarray(v, float) for v in (m17, m5, n, imp, total))
    return np.stack([np.ones_like(m17), m17, m5, np.minimum(n, WINDOW) / WINDOW * m17, (imp - 22.5) * m17 / 20, (total - 45) * m17 / 20], axis=-1)


def build_base(logs: pd.DataFrame, stat: str) -> pd.DataFrame:
    """One row per player-game: y, m17, m5, n (all PRIOR games he played, cameos included), imp (team implied points), total. Rows are kept when his prior 6-game volume says he is a regular;
    nothing about the game being predicted is used (selecting on that game's own volume inflates every estimate)."""
    col, vol, thr = STATS[stat]
    x = logs[logs.position.isin(POS[stat])].sort_values(["player_id", "season", "week"]).copy()
    x["y"] = x[col].astype(float)
    g = x.groupby("player_id")
    x["m17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
    x["m5"] = g.y.transform(lambda s: s.shift(1).rolling(RECENT, min_periods=1).mean())
    x["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    x["v6"] = x[vol].fillna(0).groupby(x.player_id).transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    x["imp"] = x.total_line / 2 + x.exp_own / 2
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


def fit(logs: pd.DataFrame) -> dict:
    out = {}
    for stat in STATS:
        b = build_base(logs, stat)
        if len(b) < 200:
            continue
        X = _features(b.m17, b.m5.fillna(b.m17), b.n, b.imp, b.total)
        coef = np.linalg.lstsq(X, b.y.values, rcond=None)[0]
        pred = np.maximum(X @ coef, 1.0)
        out[stat] = {"b": coef.round(5).tolist(), "z": np.quantile(b.y.values / pred, QUANTILES).round(4).tolist(), "n": int(len(b)), "seasons": [int(b.season.min()), int(b.season.max())]}
    return out


TD_PRIOR, TD_PRIOR_N, TD_MIN_GAMES, TD_MIN_TGT = 0.12, 8, 4, 3.0


def _td_features(flags_sum, n, tgt6, imp) -> np.ndarray:
    rate = (np.asarray(flags_sum, float) + TD_PRIOR * TD_PRIOR_N) / (np.asarray(n, float) + TD_PRIOR_N)
    return np.stack([np.ones_like(rate), np.log(rate / (1 - rate)), np.asarray(tgt6, float) / 5, (np.asarray(imp, float) - 22.5) / 5], axis=-1)


def fit_td(wrte: pd.DataFrame, logs: pd.DataFrame) -> dict:
    """Logistic model of a WR/TE scoring a receiving TD: his own shrunk TD-game rate over the last 17 games, targets per game (last 6) and his team's implied points.
    Out of sample (train <=2024, test 2025-26) predicted vs real by quintile: 0.122/0.120, 0.169/0.165, 0.211/0.220, 0.264/0.262, 0.370/0.364."""
    from scipy.optimize import minimize
    w = wrte.merge(logs[["player_id", "season", "week", "exp_own", "total_line"]], on=["player_id", "season", "week"], how="left").sort_values(["player_id", "season", "week"])
    w["y"] = (w.td >= 1).astype(float)
    g = w.groupby("player_id")
    w["s17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).sum())
    w["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    w["tgt6"] = g.tgt.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["imp"] = w.total_line / 2 + w.exp_own / 2
    w = w[(w.n >= TD_MIN_GAMES) & (w.tgt6 >= TD_MIN_TGT) & w.imp.notna()]
    X, y = _td_features(w.s17, w.n, w.tgt6, w.imp), w.y.values
    nll = lambda b: float(-(y * -np.logaddexp(0, -X @ b) + (1 - y) * -np.logaddexp(0, X @ b)).mean())
    return {"b": minimize(nll, np.zeros(X.shape[1]), method="BFGS").x.round(5).tolist(), "n": int(len(w)), "seasons": [int(w.season.min()), int(w.season.max())]}


def td_history(wrte: pd.DataFrame, player_id: str) -> tuple[list, float]:
    """(TD-game flags of the last 17 games, most recent first; targets per game over the last 6)."""
    g = wrte[wrte.player_id == player_id].sort_values(["season", "week"], ascending=False)
    return [bool(v >= 1) for v in g.td.head(WINDOW)], float(g.tgt.head(VOL_WINDOW).mean()) if len(g) else 0.0


def p_td(model: dict, flags_recent_first, tgt6: float, imp: float) -> float | None:
    """P(receiving TD) or None without enough games or regular targets."""
    flags = list(flags_recent_first)[:WINDOW]
    if "b" not in model or len(flags) < TD_MIN_GAMES or tgt6 < TD_MIN_TGT:
        return None
    return float(np.clip(1 / (1 + np.exp(-(_td_features(sum(flags), len(flags), tgt6, imp) @ np.array(model["b"])))), 0.01, 0.99))


RB_TD_PRIOR, RB_TD_MIN_CAR = 0.25, 6.0


def _rb_td_features(flags_sum, n, car6, tgt6, imp) -> np.ndarray:
    rate = (np.asarray(flags_sum, float) + RB_TD_PRIOR * TD_PRIOR_N) / (np.asarray(n, float) + TD_PRIOR_N)
    return np.stack([np.ones_like(rate), np.log(rate / (1 - rate)), np.asarray(car6, float) / 15, np.asarray(tgt6, float) / 4, (np.asarray(imp, float) - 22.5) / 5], axis=-1)


def fit_rb_td(rb: pd.DataFrame, logs: pd.DataFrame) -> dict:
    """Logistic model of a RB scoring any TD (rush or catch): own shrunk TD-game rate (last 17), carries and targets per game (last 6), team implied points.
    Out of sample (train 2022-24, test 2025-26, 3,470 RB games): log-loss 0.625 vs 0.667 constant; by quintile 0.22/0.25, 0.30/0.31, 0.37/0.32, 0.45/0.42, 0.60/0.63.
    The team share of carries at the 5 or closer added nothing over volume."""
    from scipy.optimize import minimize
    w = rb.merge(logs[["player_id", "season", "week", "exp_own", "total_line"]], on=["player_id", "season", "week"], how="left").sort_values(["player_id", "season", "week"])
    w["y"] = (w.td >= 1).astype(float)
    g = w.groupby("player_id")
    w["s17"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).sum())
    w["n"] = g.y.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).count())
    w["car6"] = g.car.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["tgt6"] = g.tgt.transform(lambda s: s.shift(1).rolling(VOL_WINDOW, min_periods=3).mean())
    w["imp"] = w.total_line / 2 + w.exp_own / 2
    w = w[(w.n >= TD_MIN_GAMES) & (w.car6 >= RB_TD_MIN_CAR) & w.imp.notna() & w.tgt6.notna()]
    X, y = _rb_td_features(w.s17, w.n, w.car6, w.tgt6, w.imp), w.y.values
    nll = lambda b: float(-(y * -np.logaddexp(0, -X @ b) + (1 - y) * -np.logaddexp(0, X @ b)).mean())
    return {"b": minimize(nll, np.zeros(X.shape[1]), method="BFGS").x.round(5).tolist(), "n": int(len(w)), "seasons": [int(w.season.min()), int(w.season.max())]}


def rb_td_history(rb: pd.DataFrame, player_id: str) -> tuple[list, float, float]:
    """(TD-game flags of the last 17 games, most recent first; carries and targets per game over the last 6)."""
    g = rb[rb.player_id == player_id].sort_values(["season", "week"], ascending=False)
    if not len(g):
        return [], 0.0, 0.0
    return [bool(v >= 1) for v in g.td.head(WINDOW)], float(g.car.head(VOL_WINDOW).mean()), float(g.tgt.head(VOL_WINDOW).mean())


def p_rb_td(model: dict, flags_recent_first, car6: float, tgt6: float, imp: float) -> float | None:
    """P(RB scores any TD) or None without enough games or regular carries."""
    flags = list(flags_recent_first)[:WINDOW]
    if "b" not in model or len(flags) < TD_MIN_GAMES or car6 < RB_TD_MIN_CAR:
        return None
    return float(np.clip(1 / (1 + np.exp(-(_rb_td_features(sum(flags), len(flags), car6, tgt6, imp) @ np.array(model["b"])))), 0.01, 0.99))


def load() -> dict:
    return json.loads(MODEL.read_text()) if MODEL.exists() else {}


def predict(model: dict, stat: str, vals_recent_first, imp: float, total: float) -> float | None:
    """Predicted yards, or None without enough games / model."""
    vals = [float(v) for v in vals_recent_first][:WINDOW]
    m = model.get(stat)
    if m is None or len(vals) < MIN_GAMES:
        return None
    f = _features(np.mean(vals), np.mean(vals[:RECENT]), len(vals), imp, total)
    return max(float(f @ np.array(m["b"])), 1.0)


def p_over(model: dict, stat: str, vals_recent_first, line: float, imp: float, total: float) -> float | None:
    """P(yards > line) from the empirical y/prediction distribution (clipped away from 0 and 1)."""
    pred = predict(model, stat, vals_recent_first, imp, total)
    if pred is None:
        return None
    z = np.asarray(model[stat]["z"], float)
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
