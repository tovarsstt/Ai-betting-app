#!/usr/bin/env python3
"""charting_test.py: ¿FTN charting + participation (personal, caja, blitz, presion, play action, motion, no-huddle) predicen el residuo CONTRA LA LINEA (margen-spread, total-linea)?
Rasgos por equipo-juego (ofensiva y defensa), media movil de los ultimos N juegos PREVIOS (sin fuga), diferencia local-visita, ridge. Entrena <t, prueba t (2024, 2025). Salida: data/charting_test.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
D = Path(__file__).resolve().parent.parent / "data"; NV = Path("/tmp/kg/nflverse"); NF = D / "nflverse"; YEARS = (2022, 2023, 2024, 2025)


def plays(y):
    p = pd.read_csv(NV / f"pbp_{y}.csv.gz", low_memory=False, usecols=["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team", "pass", "rush", "spread_line", "total_line", "result", "total", "epa"])
    p = p[(p.season_type == "REG") & ((p["pass"] == 1) | (p.rush == 1))]
    f = pd.read_csv(NF / f"ftn_charting_{y}.csv", usecols=["nflverse_game_id", "nflverse_play_id", "is_no_huddle", "is_motion", "is_play_action", "n_blitzers", "n_pass_rushers", "n_defense_box"], low_memory=False).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    q = pd.read_csv(NF / f"pbp_participation_{y}.csv", usecols=["nflverse_game_id", "play_id", "offense_personnel", "defenders_in_box", "was_pressure", "time_to_throw"], low_memory=False).rename(columns={"nflverse_game_id": "game_id"})
    p = p.merge(f, on=["game_id", "play_id"], how="left").merge(q, on=["game_id", "play_id"], how="left")
    for c in ("is_no_huddle", "is_motion", "is_play_action"): p[c] = p[c].map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0})
    p["p11"] = p.offense_personnel.fillna("").str.contains("1 RB") & p.offense_personnel.fillna("").str.contains("1 TE") & p.offense_personnel.fillna("").str.contains("3 WR")
    p["p11"] = p.p11.astype(float); p.loc[p.offense_personnel.isna(), "p11"] = np.nan
    p["blitz"] = (p.n_blitzers > 0).astype(float); p.loc[p.n_blitzers.isna(), "blitz"] = np.nan
    p["press"] = p.was_pressure.map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0})
    p["pa"] = p.is_play_action.where(p["pass"] == 1); p["blz"] = p.blitz.where(p["pass"] == 1); p["prs"] = p.press.where(p["pass"] == 1); p["ttt"] = p.time_to_throw.where(p["pass"] == 1)
    return p


FE = {"pa": "pa", "nohuddle": "is_no_huddle", "motion": "is_motion", "p11": "p11", "box": "defenders_in_box", "blitz": "blz", "press": "prs", "ttt": "ttt", "pass_rate": "pass", "epa": "epa"}


def main():
    P = pd.concat([plays(y) for y in YEARS], ignore_index=True)
    G = P.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), home=("home_team", "first"), away=("away_team", "first"), spread=("spread_line", "first"), tl=("total_line", "first"), res=("result", "first"), tot=("total", "first")).reset_index()
    G["m_res"] = G.res - G.spread; G["t_res"] = G.tot - G.tl      # result = home - away, spread_line: positivo = local favorito
    rows = []
    for side in ("off", "def"):
        key = "posteam" if side == "off" else "defteam"
        a = P.groupby(["game_id", key]).agg(**{k: (v, "mean") for k, v in FE.items()}).reset_index().rename(columns={key: "team"})
        a["side"] = side; rows.append(a)
    T = pd.concat(rows).merge(G[["game_id", "season", "week"]], on="game_id").sort_values(["season", "week"])
    feats = list(FE)
    # media movil previa (ultimos 6 juegos, encogida a 3 pseudo-juegos de la media liga previa de la temporada anterior ~ simplificado: media global expansiva)
    out = []
    for (team, side), g in T.groupby(["team", "side"]):
        g = g.sort_values(["season", "week"]).copy()
        for f in feats: g[f + "_r"] = g[f].shift(1).rolling(6, min_periods=3).mean()
        out.append(g)
    R = pd.concat(out)
    def side_frame(side, home):
        r = R[R.side == side].rename(columns={"team": "home" if home else "away"})
        return r[["game_id", "home" if home else "away"] + [f + "_r" for f in feats]].rename(columns={f + "_r": f"{side}_{'h' if home else 'a'}_{f}" for f in feats})
    X = G.copy()
    for side in ("off", "def"):
        for home in (True, False):
            X = X.merge(side_frame(side, home), on=["game_id", "home" if home else "away"], how="left")
    X = X.dropna(subset=[c for c in X.columns if c.startswith(("off_", "def_"))], how="any")
    # rasgos: ataque local vs defensa visita y viceversa (diferencias)
    F = pd.DataFrame(index=X.index)
    for f in feats:
        F["h_" + f] = X[f"off_h_{f}"] - X[f"def_a_{f}"]; F["a_" + f] = X[f"off_a_{f}"] - X[f"def_h_{f}"]
        F["d_" + f] = F["h_" + f] - F["a_" + f]; F["s_" + f] = F["h_" + f] + F["a_" + f]
    res = {"n": int(len(X))}
    for tgt, cols in (("m_res", [c for c in F if c.startswith("d_")]), ("t_res", [c for c in F if c.startswith("s_")])):
        r = {}
        for test_y in (2024, 2025):
            tr = X.season < test_y; te = X.season == test_y
            Z = F[cols].copy(); mu, sd = Z[tr].mean(), Z[tr].std() + 1e-9; Z = (Z - mu) / sd
            for a in (300, 1000, 3000):
                m = Ridge(alpha=a).fit(Z[tr], X.loc[tr, tgt]); pr = m.predict(Z[te]); y = X.loc[te, tgt]
                r[f"{test_y}_a{a}"] = {"MAE_base": round(float(np.abs(y - y[tr.loc[te.index][:0].index].mean() if False else y).mean()), 3), "MAE_ridge": round(float(np.abs(y - pr).mean()), 3), "MSE_ganancia_%": round(float(100 * (1 - ((y - pr) ** 2).mean() / ((y - X.loc[tr, tgt].mean()) ** 2).mean())), 2), "corr": round(float(np.corrcoef(pr, y)[0, 1]), 3), "n": int(te.sum())}
        res[tgt] = r
    (D / "charting_test.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
