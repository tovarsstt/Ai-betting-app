#!/usr/bin/env python3
"""nfl_wrte_props.py - TD en cualquier momento de WR/TE y recepcion mas larga, ajustados con play-by-play de nflverse (2022+).

Que cubre (lo que nfl_sgp.py no modela): nfl_sgp solo da TD al RB1. Aqui:
  * TD (recepcion) de un receptor: logistica sobre puntos del equipo y yardas receptoras simuladas del propio jugador,
    sin historial propio (no mejoro fuera de muestra, ver K_TD).
  * Recepcion mas larga >= L: P(long >= L | yardas del partido >= L), logistica sobre log(yardas/L); con yardas < L la
    probabilidad es exactamente 0 (la mas larga no puede superar el total). Con nivel del jugador encogido hacia el modelo (K_LONG).
Entradas: arrays del simulador (puntos del equipo, yardas receptoras simuladas) -> prob por partido simulado -> draw().
Limite: el TD de equipo y las yardas del jugador salen del simulador, no hay reparto de TD entre receptores que sume al total del equipo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Encogimiento del historial del jugador, elegido fuera de muestra (entrenar <=2024 probar 2025; entrenar <=2025 probar 2026, Brier):
#   TD: el historial propio EMPEORA el Brier a cualquier k (mejor k=infinito) -> TD usa solo puntos del equipo y yardas simuladas.
#   Larga >= 22: mejor k entre 16 y 32 en ambas temporadas -> 24.
K_TD = None
K_LONG = 24.0
MIN_TGT = 3             # solo receptores con rol real entran al ajuste
MAX_HIST = 17
PTS_REF, YDS_REF = 22.0, 60.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def build_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Una fila por jugador-partido (temporada regular): objetivos, recepciones, yardas, recepcion mas larga, TD y puntos finales de su equipo."""
    d = pbp[(pbp.season_type == "REG") & pbp.receiver_player_id.notna() & (pbp.two_point_attempt.fillna(0) == 0)].copy()
    if d.empty:
        return pd.DataFrame(columns=["game_id", "season", "week", "date", "player_id", "player", "team", "pts", "tgt", "rec", "yds", "long", "td"])
    d["pts"] = np.where(d.posteam == d.home_team, d.home_score, d.away_score)
    d["catch"] = d.complete_pass.fillna(0).astype(float)
    d["ry"] = d.receiving_yards.where(d.catch > 0, np.nan)
    g = d.groupby(["game_id", "season", "week", "receiver_player_id"], as_index=False).agg(
        player=("receiver_player_name", "last"), team=("posteam", "last"), pts=("pts", "last"), tgt=("catch", "size"),
        rec=("catch", "sum"), yds=("ry", "sum"), long=("ry", "max"), td=("pass_touchdown", "max"))
    g = g.rename(columns={"receiver_player_id": "player_id"})
    g["long"], g["td"] = g.long.fillna(0.0), g.td.fillna(0).astype(float)
    g["date"] = g.season * 100 + g.week
    return g


def fit_logistic(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Maxima verosimilitud por Newton (IRLS); X ya trae la columna de unos."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = _sigmoid(X @ b)
        H = X.T @ (X * (p * (1 - p) + 1e-9)[:, None]) + 1e-6 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    return b


def _td_X(pts, yds):
    pts, yds = np.asarray(pts, float), np.asarray(yds, float)
    return np.c_[np.ones(len(pts)), (pts - PTS_REF) / 10.0, (yds - YDS_REF) / 50.0]


def fit_td(games: pd.DataFrame) -> dict:
    sub = games[(games.tgt >= MIN_TGT)].dropna(subset=["pts", "yds", "td"])
    X, y = _td_X(sub.pts, sub.yds), sub.td.to_numpy(float)
    return {"coef": fit_logistic(X, y), "base_rate": float(y.mean()), "n": int(len(sub))}


def _offset(pred_hist: np.ndarray, hits: np.ndarray, logit_fn, k: float) -> float:
    """Desplazamiento en logit para que el modelo reproduzca la tasa del jugador encogida hacia lo que el modelo ya espera de el."""
    n = len(hits)
    if n == 0:
        return 0.0
    target = (hits.sum() + k * pred_hist.mean()) / (n + k)
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if float(np.mean(_sigmoid(logit_fn + mid))) < target else (lo, mid)
    return (lo + hi) / 2


def _recent(hist: pd.DataFrame | None) -> pd.DataFrame | None:
    if hist is None or len(hist) == 0:
        return None
    return (hist.sort_values("date", ascending=False) if "date" in hist else hist).head(MAX_HIST)


def p_td(model: dict, hist: pd.DataFrame | None, pts, yds, k: float | None = K_TD) -> np.ndarray:
    """P(TD de recepcion) por partido simulado. hist (columnas pts, yds, td) solo se usa si se da k; por defecto no (ver K_TD)."""
    z = _td_X(pts, yds) @ model["coef"]
    h = _recent(hist) if k is not None else None
    off = 0.0
    if h is not None:
        zh = _td_X(h.pts, h.yds) @ model["coef"]
        off = _offset(_sigmoid(zh), h.td.to_numpy(float), zh, k)
    return _sigmoid(z + off)


def _long_X(yds, L):
    yds = np.maximum(np.asarray(yds, float), L)
    return np.c_[np.ones(len(yds)), np.log(yds / L)]


def fit_long(games: pd.DataFrame, L: float) -> dict:
    sub = games[(games.yds >= L)].dropna(subset=["long"])
    return {"L": float(L), "coef": fit_logistic(_long_X(sub.yds, L), (sub.long >= L).to_numpy(float)), "n": int(len(sub))}


def p_long(model: dict, hist: pd.DataFrame | None, yds, k: float = K_LONG) -> np.ndarray:
    """P(recepcion mas larga >= L) por partido simulado; hist trae yds y long. 0 si las yardas del partido no llegan a L."""
    L, yds = model["L"], np.asarray(yds, float)
    z = _long_X(yds, L) @ model["coef"]
    h = _recent(hist)
    off = 0.0
    if h is not None:
        h = h[h.yds >= L]
        if len(h):
            zh = _long_X(h.yds, L) @ model["coef"]
            off = _offset(_sigmoid(zh), (h.long >= L).to_numpy(float), zh, k)
    return np.where(yds >= L, _sigmoid(z + off), 0.0)


def draw(p: np.ndarray, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random(len(p)) < p).astype(float)
