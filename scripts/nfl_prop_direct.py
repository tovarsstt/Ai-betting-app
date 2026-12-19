#!/usr/bin/env python3
"""nfl_prop_direct.py — P(over) de una prop de yardas por JUGADOR, sin simulador: bitacora propia (media de 17 juegos, media de 5, juegos de titular) + guion del partido
(puntos esperados del equipo y total) -> prediccion lineal; la dispersion es la distribucion real de y/prediccion.

Validacion fuera de muestra (entrena <=2024, prueba 2025-26, lineas en 0.6 a 1.4 de la prediccion): P(over) pronosticada vs real dentro de ~3 puntos en yardas de recepcion y acarreo
y dentro de ~1 punto en yardas de pase (docs/calibracion_sgp_20261218.md). El simulador solo aporta la DEPENDENCIA entre piernas (nfl_sgp_ticket.anchor_marginals).

  python3 scripts/nfl_prop_direct.py fit      # reescribe data/nfl_prop_direct.json desde data/nfl_player_logs.parquet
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
# stat -> (columna, columna de volumen, volumen minimo para contar el juego como de titular)
STATS = {"recY": ("receiving_yards", "targets", 3), "rushY": ("rushing_yards", "carries", 6), "passY": ("passing_yards", "attempts", 15)}
MIN_GAMES, WINDOW, RECENT = 4, 17, 5
QUANTILES = np.linspace(0.005, 0.995, 199)


def _features(m17, m5, n, imp, total) -> np.ndarray:
    m17, m5, n, imp, total = (np.asarray(v, float) for v in (m17, m5, n, imp, total))
    return np.stack([np.ones_like(m17), m17, m5, np.minimum(n, WINDOW) / WINDOW * m17, (imp - 22.5) * m17 / 20, (total - 45) * m17 / 20], axis=-1)


def build_base(logs: pd.DataFrame, stat: str) -> pd.DataFrame:
    """One row per player-game with >= MIN_GAMES prior starter-like games: y, m17, m5, n, imp (team implied points), total. Uses only games BEFORE each one."""
    col, vol, thr = STATS[stat]
    x = logs.sort_values(["player_id", "season", "week"]).copy()
    x["y"] = x[col].astype(float)
    x["ok"] = x[vol].fillna(0) >= thr
    v = x.y.where(x.ok)
    g = v.groupby(x.player_id)
    x["m17"] = g.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
    x["m5"] = g.transform(lambda s: s.shift(1).rolling(RECENT, min_periods=1).mean())
    x["n"] = x.ok.astype(float).groupby(x.player_id).transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).sum())
    x["imp"] = x.total_line / 2 + x.exp_own / 2
    x = x[x.ok & (x.n >= MIN_GAMES) & x.m17.notna() & x.imp.notna() & x.total_line.notna()]
    x = x[x.position.isin({"recY": ["WR", "TE"], "rushY": ["RB"], "passY": ["QB"]}[stat])]
    return x.rename(columns={"total_line": "total"})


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
        MODEL.write_text(json.dumps(m))
        print({k: (v["n"], v["seasons"]) for k, v in m.items()})
    else:
        print(__doc__)
