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

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent.parent / "data"
GAMES_FILE, TEAM_TD_FILE = DATA / "nfl_wrte_games.parquet", DATA / "nfl_team_td.parquet"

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


# ---------- TD del equipo y reparto conjunto ----------
def build_team_tds(pbp: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo-partido (temporada regular): TD ofensivos de pase + carrera y puntos finales."""
    d = pbp[(pbp.season_type == "REG") & pbp.posteam.notna() & (pbp.two_point_attempt.fillna(0) == 0)].copy()
    d["pts"] = np.where(d.posteam == d.home_team, d.home_score, d.away_score)
    d["tdp"] = d.pass_touchdown.fillna(0) + d.rush_touchdown.fillna(0)
    return d.groupby(["game_id", "season", "week", "posteam"], as_index=False).agg(pts=("pts", "last"), n_td=("tdp", "sum")).rename(columns={"posteam": "team"})


def team_td_sampler(team_games: pd.DataFrame, min_rows: int = 30):
    """Devuelve f(pts, seed) -> (media de TD dado pts, TD simulados). Se muestrea de partidos REALES con los mismos puntos (si hay menos de min_rows, se ensancha la ventana)."""
    pts = team_games.pts.to_numpy(float); n_td = team_games.n_td.to_numpy(float)

    def pool(p: float) -> np.ndarray:
        for r in (0, 1, 2, 3, 5, 8, 12, 20, 60):
            sel = n_td[np.abs(pts - p) <= r]
            if len(sel) >= min_rows:
                return sel
        return n_td

    def f(sim_pts, seed: int = 0):
        sim_pts = np.rint(np.asarray(sim_pts, float))
        rng = np.random.default_rng(seed)
        nbar, draws = np.zeros(len(sim_pts)), np.zeros(len(sim_pts), int)
        for v in np.unique(sim_pts):
            k = sim_pts == v; sel = pool(v)
            nbar[k] = sel.mean(); draws[k] = rng.choice(sel, int(k.sum())).astype(int)
        return nbar, draws
    return f


def _split(s: np.ndarray, n_td: np.ndarray, seed: int) -> np.ndarray:
    """Reparte los TD del equipo: cada uno es del jugador i con prob s[i] (resto = otros); binomial secuencial."""
    rng = np.random.default_rng(seed)
    rem, mass = n_td.astype(int).copy(), np.ones(s.shape[1])
    out = np.zeros(s.shape, int)
    for i in range(len(s)):
        q = np.clip(s[i] / np.maximum(mass, 1e-9), 0.0, 1.0)
        out[i] = rng.binomial(rem, q); rem = rem - out[i]; mass = mass - s[i]
    return out


def allocate_tds(p: np.ndarray, nbar: np.ndarray, n_td: np.ndarray, seed: int = 0, iters: int = 8) -> np.ndarray:
    """p (k, n): P(TD) marginal de cada jugador por partido simulado; nbar: TD esperados del equipo dado sus puntos; n_td: TD simulados del equipo.
    Devuelve (k, n) bool: quien anota, con la restriccion de que entre todos no pasan de los TD del equipo (companeros compiten) y marginales ~ p."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    s = 1 - (1 - p) ** (1.0 / np.maximum(nbar, 1.0))[None, :]          # reparto por TD tal que, con nbar TD, P(>=1) = p
    c = np.ones(len(p)); target = p.mean(axis=1)
    for _ in range(iters):
        sc = s * c[:, None]
        tot = sc.sum(axis=0); sc = sc / np.maximum(tot, 0.98)[None, :] * np.minimum(tot, 0.98)[None, :]
        got = (_split(sc, n_td, seed) >= 1).mean(axis=1)
        c = np.clip(c * target / np.maximum(got, 1e-6), 0.2, 8.0)
    sc = s * c[:, None]; tot = sc.sum(axis=0); sc = sc / np.maximum(tot, 0.98)[None, :] * np.minimum(tot, 0.98)[None, :]
    return _split(sc, n_td, seed) >= 1


# ---------- carga (una vez por proceso) ----------
_CACHE: dict = {}


def load() -> dict:
    """{'games', 'td', 'sampler', 'long': {L: modelo}} desde data/*.parquet (los arma build_nfl_wrte_games.py)."""
    if not _CACHE:
        g = pd.read_parquet(GAMES_FILE)
        _CACHE.update(games=g, td=fit_td(g), sampler=team_td_sampler(pd.read_parquet(TEAM_TD_FILE)), long={})
    return _CACHE


def long_model(L: int) -> dict:
    c = load()
    if L not in c["long"]:
        c["long"][L] = fit_long(c["games"], L)
    return c["long"][L]


def player_games(player_id: str) -> pd.DataFrame:
    g = load()["games"]
    return g[g.player_id == player_id]
