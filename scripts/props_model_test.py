#!/usr/bin/env python3
"""props_model_test.py: ¿que SI mejora la prediccion de yardas de un jugador mas alla de su media movil exponencial? Walk-forward: entrena 2019-2024, prueba 2025-26 (semana a semana).
Bloques probados (todos con informacion SOLO previa al juego):
  BASE   = media movil exp. de sus propias yardas
  USO    = + EWMA de objetivos / parte de objetivos / parte de yardas aereas / yardas por objetivo (WR,TE) | acarreos / yardas por acarreo (RB) | intentos / yardas por intento (QB)
  RIVAL  = + yardas que la defensa rival ha permitido a esa posicion (EWMA, relativo a la liga)
  GUION  = + puntos implicitos del equipo y spread del juego (linea de cierre)
Ridge con alfa por validacion temporal interna. Reporta ganancia de MSE vs BASE con IC90 bootstrap. Salida: data/props_model_test.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"; NL = D.parent / "nfl-lesiones-modelo" / "data_cache"
CFG = {"WR": (["WR", "TE"], "receiving_yards", {"vol": "targets", "share": "target_share", "air": "air_yards_share", "eff": ("receiving_yards", "targets")}, "rec_allowed"),
       "RB": (["RB"], "rushing_yards", {"vol": "carries", "eff": ("rushing_yards", "carries")}, "rush_allowed"),
       "QB": (["QB"], "passing_yards", {"vol": "attempts", "eff": ("passing_yards", "attempts")}, "pass_allowed")}


def ew(v, hl):
    v = np.asarray(v, float); out = np.full(len(v), np.nan)
    for i in range(1, len(v)):
        x = v[:i]; m = ~np.isnan(x)
        if m.sum() >= 3: w = 0.5 ** (np.arange(i)[::-1] / hl); out[i] = (w[m] * x[m]).sum() / w[m].sum()
    return out


def prep():
    d = pd.read_parquet(NL / "player_stats.parquet"); d = d[(d.season_type == "REG") & (d.season >= 2018)].copy()
    s = pd.read_parquet(NL / "schedules.parquet", columns=["game_id", "home_team", "away_team", "spread_line", "total_line"])
    d = d.merge(s, on="game_id", how="left"); d["is_home"] = (d.team == d.home_team).astype(int)
    d["spread_team"] = np.where(d.is_home == 1, d.spread_line, -d.spread_line); d["pts_impl"] = d.total_line / 2 + d.spread_team / 2
    # defensa rival: yardas permitidas por (equipo defensor, semana) a cada grupo de posicion
    g = d[d.position.isin(["WR", "TE", "RB", "QB"])].groupby(["season", "week", "opponent_team"]).agg(rec_allowed=("receiving_yards", "sum"), rush_allowed=("rushing_yards", "sum"), pass_allowed=("passing_yards", "sum")).reset_index().rename(columns={"opponent_team": "def_team"})
    g = g.sort_values(["def_team", "season", "week"])
    for c in ("rec_allowed", "rush_allowed", "pass_allowed"):
        g[c + "_e"] = g.groupby("def_team", group_keys=False)[c].apply(lambda x: pd.Series(ew(x.values, 6.0), index=x.index))
        g[c + "_rel"] = g[c + "_e"] / g.groupby(["season", "week"])[c + "_e"].transform("mean")
    return d, g


def run(pos, d, g):
    posl, ycol, parts, allowed = CFG[pos]; x = d[d.position.isin(posl)].copy()
    x = x.sort_values(["player_id", "season", "week"]); cols = [ycol] + [v for k, v in parts.items() if isinstance(v, str)] + list(parts["eff"])
    cols = list(dict.fromkeys(cols))
    for c in cols: x[c + "_e"] = x.groupby("player_id", group_keys=False)[c].apply(lambda s: pd.Series(ew(s.values, 5.0), index=s.index))
    x["eff_e"] = x[parts["eff"][0] + "_e"] / x[parts["eff"][1] + "_e"].replace(0, np.nan)
    x = x.merge(g[["season", "week", "def_team", allowed + "_rel"]], left_on=["season", "week", "opponent_team"], right_on=["season", "week", "def_team"], how="left")
    x = x.dropna(subset=[ycol, ycol + "_e", parts["vol"] + "_e", "eff_e", allowed + "_rel", "pts_impl", "spread_team"])
    x = x[x[parts["vol"] + "_e"] >= (3 if pos == "WR" else 8 if pos == "RB" else 15)]
    BASE = [ycol + "_e"]; USO = BASE + [parts["vol"] + "_e", "eff_e"] + [parts[k] + "_e" for k in ("share", "air") if k in parts]; RIV = USO + [allowed + "_rel"]; GUI = RIV + ["pts_impl", "spread_team"]
    tr, te = x[x.season <= 2024], x[x.season >= 2025]
    if len(te) < 80: return {"n_test": int(len(te)), "nota": "muestra insuficiente"}

    def fit(cols_):
        X = tr[cols_].to_numpy(float); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; y = tr[ycol].to_numpy(float); n = len(Z); cut = int(n * .75); best = None
        for a in (1, 10, 100, 1000):
            b = np.linalg.solve(Z[:cut].T @ Z[:cut] + a * np.eye(Z.shape[1]), Z[:cut].T @ (y[:cut] - y[:cut].mean())); e = np.mean((y[cut:] - (Z[cut:] @ b + y[:cut].mean())) ** 2)
            if best is None or e < best[0]: best = (e, a)
        a = best[1]; b = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - y.mean())); return (lambda T: ((T[cols_].to_numpy(float) - mu) / sd) @ b + y.mean()), b
    y = te[ycol].to_numpy(float); res = {"n_train": int(len(tr)), "n_test": int(len(te))}; fb, _ = fit(BASE); eb = (y - fb(te)) ** 2; res["mse_base"] = float(eb.mean()); rng = np.random.default_rng(1)
    for name, cc in (("USO", USO), ("USO+RIVAL", RIV), ("USO+RIVAL+GUION", GUI)):
        f, b = fit(cc); e = (y - f(te)) ** 2; diff = eb - e; bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        res[name] = {"ganancia_pct": round(float(100 * diff.mean() / eb.mean()), 2), "IC90": [round(float(100 * np.percentile(bs, 5) / eb.mean()), 2), round(float(100 * np.percentile(bs, 95) / eb.mean()), 2)]}
    return res


if __name__ == "__main__":
    d, g = prep(); out = {p: run(p, d, g) for p in CFG}
    (D / "props_model_test.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, json.dumps(v))
