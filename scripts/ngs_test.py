#!/usr/bin/env python3
"""ngs_test.py: ¿Next Gen Stats agregan informacion sobre las yardas de un jugador MAS ALLA de su historial reciente? Prueba walk-forward: entrena con 2019-2024, prueba en 2025-26 (semana a semana).
  Objetivo: yardas de pase (QB), de acarreo (RB), de recepcion (WR/TE) del juego. Base: media movil exponencial de sus propias yardas (+ intentos/objetivos). Aumentado: + medias moviles de NGS
  (QB: tiempo al lanzar, agresividad, aire intencional, CPOE | RB: eficiencia, %caja de 8+, RYOE/acarreo, tiempo a la linea | WR: separacion, cushion, aire intencional, parte del aire, YAC sobre lo esperado).
  Ridge con alfa elegido por validacion interna temporal. Reporta MSE base vs aumentado y bootstrap IC90 de la diferencia. Salida: data/ngs_test.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"; K = Path("/tmp/kg/ngs")
CFG = {"QB": ("passing", "pass_yards", "attempts", ["avg_time_to_throw", "avg_intended_air_yards", "aggressiveness", "completion_percentage_above_expectation", "avg_completed_air_yards", "expected_completion_percentage"]),
       "RB": ("rushing", "rush_yards", "rush_attempts", ["efficiency", "percent_attempts_gte_eight_defenders", "rush_yards_over_expected_per_att", "avg_time_to_los", "rush_pct_over_expected"]),
       "WR": ("receiving", "yards", "targets", ["avg_separation", "avg_cushion", "avg_intended_air_yards", "percent_share_of_intended_air_yards", "avg_yac_above_expectation", "catch_percentage"])}


def ewma_prev(g, col, hl=5.0):
    v = g[col].to_numpy(float); out = np.full(len(v), np.nan)
    for i in range(1, len(v)):
        w = 0.5 ** (np.arange(i)[::-1] / hl); x = v[:i]; m = ~np.isnan(x)
        if m.sum() >= 3: out[i] = (w[m] * x[m]).sum() / w[m].sum()
    return out


def run(pos):
    kind, ycol, vcol, feats = CFG[pos]
    d = pd.read_csv(K / f"ngs_{kind}.csv.gz"); d = d[(d.week > 0) & (d.season_type == "REG") & (d.season >= 2018)].copy()
    if pos == "WR": d = d[d.player_position.isin(["WR", "TE"])]
    d = d.sort_values(["player_gsis_id", "season", "week"]).reset_index(drop=True)
    cols = [ycol, vcol] + feats
    for c in cols:
        d[c + "_e"] = d.groupby("player_gsis_id", group_keys=False).apply(lambda g, c=c: pd.Series(ewma_prev(g, c), index=g.index))
    d = d.dropna(subset=[ycol, ycol + "_e", vcol + "_e"] + [f + "_e" for f in feats])
    train, test = d[d.season <= 2024], d[d.season >= 2025]
    if len(test) < 60: return {"n_test": int(len(test)), "nota": "muestra insuficiente"}
    base = [ycol + "_e", vcol + "_e"]; aug = base + [f + "_e" for f in feats]

    def fit(cols_, tr):
        X = tr[cols_].to_numpy(float); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; y = tr[ycol].to_numpy(float); ym = y.mean(); best = None
        n = len(Z); cut = int(n * .75)
        for a in (1, 10, 100, 1000):
            b = np.linalg.solve(Z[:cut].T @ Z[:cut] + a * np.eye(Z.shape[1]), Z[:cut].T @ (y[:cut] - y[:cut].mean())); e = np.mean((y[cut:] - (Z[cut:] @ b + y[:cut].mean())) ** 2)
            if best is None or e < best[0]: best = (e, a)
        a = best[1]; b = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - ym))
        return lambda T: ((T[cols_].to_numpy(float) - mu) / sd) @ b + ym, a
    fb, ab = fit(base, train); fa, aa = fit(aug, train)
    y = test[ycol].to_numpy(float); eb, ea = (y - fb(test)) ** 2, (y - fa(test)) ** 2; diff = eb - ea
    rng = np.random.default_rng(1); bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return {"n_train": int(len(train)), "n_test": int(len(test)), "mse_base": float(eb.mean()), "mse_con_NGS": float(ea.mean()), "ganancia_pct": float(100 * diff.mean() / eb.mean()), "IC90_pct": [float(100 * np.percentile(bs, 5) / eb.mean()), float(100 * np.percentile(bs, 95) / eb.mean())], "alfa": [ab, aa]}


if __name__ == "__main__":
    out = {pos: run(pos) for pos in CFG}
    (D / "ngs_test.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "IC90_pct"}, [round(x, 2) for x in v.get("IC90_pct", [])])
