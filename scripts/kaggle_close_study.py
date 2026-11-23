#!/usr/bin/env python3
"""kaggle_close_study.py: compara el cierre historico de Kaggle (tobycrabtree spreadspoke, 1966-2026) con las lineas de nflverse y busca sesgos persistentes del MERCADO (no del modelo).
 1) acuerdo entre fuentes (2018-25)  2) error del cierre por era  3) ATS/OU por segmento (favorito, local, spread grande, total alto/bajo, viento, techo) con BH y estabilidad por decada
 4) calibracion P(gana | spread) 1980-2017 -> prueba 2018-25.  Salida: data/kaggle_close_study.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
D = Path(__file__).resolve().parent.parent / "data"; NV = Path("/tmp/kg/nflverse"); K = Path("/tmp/kg/spk/spreadspoke_scores.csv")
ABBR = {"LVR": "LV", "OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "WAS": "WAS", "JAX": "JAX", "JAC": "JAX"}


def main():
    t = pd.read_csv(K)
    for c in ("over_under_line", "spread_favorite", "weather_wind_mph", "weather_temperature"): t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t[(t.schedule_playoff == False) & t.spread_favorite.notna() & t.score_home.notna()].copy()   # noqa
    teams = pd.read_csv(K.parent / "nfl_teams.csv"); nm = dict(zip(teams.team_name, teams.team_id))
    t["home_id"] = t.team_home.map(nm); t["fav_home"] = (t.team_favorite_id == t.home_id); t["fav_home"] = np.where(t.team_favorite_id.eq("PICK"), np.nan, t.fav_home)
    t = t[t.fav_home.notna()].copy(); t["sp_home"] = np.where(t.fav_home == 1, -t.spread_favorite.abs() * -1 * -1, 0)       # spread del local en convencion "linea": local favorito -> negativo
    t["sp_home"] = np.where(t.fav_home == 1, t.spread_favorite, -t.spread_favorite)       # spread_favorite es negativo
    t["margin"] = t.score_home - t.score_away; t["total"] = t.score_home + t.score_away
    t["ats_home"] = np.sign(t.margin + t.sp_home)           # >0 cubre local
    t["season"] = t.schedule_season.astype(int); out = {"n_juegos": int(len(t))}
    # 1) acuerdo con nflverse
    fr = []
    for y in range(2018, 2026):
        d = pd.read_csv(NV / f"pbp_{y}.csv.gz", low_memory=False, usecols=["game_id", "season", "week", "season_type", "home_team", "spread_line", "total_line", "result"])
        fr.append(d[d.season_type == "REG"].drop_duplicates("game_id"))
    n = pd.concat(fr); n["home_id"] = n.home_team.replace(ABBR); n["sp_n"] = -n.spread_line
    tk = t[t.season >= 2018].copy(); tk["home_id"] = tk.home_id.replace(ABBR); tk["wk"] = pd.to_numeric(tk.schedule_week, errors="coerce")
    m = tk.merge(n, left_on=["season", "wk", "home_id"], right_on=["season", "week", "home_id"])
    out["acuerdo_2018_25"] = {"n": int(len(m)), "spread_dif_media": round(float((m.sp_home - m.sp_n).mean()), 3), "spread_dif_abs_media": round(float((m.sp_home - m.sp_n).abs().mean()), 3), "pct_identico": round(float(((m.sp_home - m.sp_n).abs() < .01).mean()), 3)}
    # 2) error del cierre por era
    era = {}
    for a, b in ((1980, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026)):
        g = t[(t.season >= a) & (t.season <= b)]; ov = g[g.over_under_line.notna()]
        era[f"{a}-{b}"] = {"n": int(len(g)), "MAE_spread": round(float((g.margin + g.sp_home).abs().mean()), 2), "sd_spread": round(float((g.margin + g.sp_home).std()), 2), "sesgo_margen_vs_linea": round(float((g.margin + g.sp_home).mean()), 2),
                           "MAE_total": round(float((ov.total - ov.over_under_line).abs().mean()), 2) if len(ov) else None, "sesgo_total": round(float((ov.total - ov.over_under_line).mean()), 2) if len(ov) else None}
    out["error_por_era"] = era
    # 3) segmentos
    t["fav_cover"] = np.where(t.fav_home == 1, t.ats_home, -t.ats_home); t["dec"] = (t.season // 10) * 10
    tt = t[t.over_under_line.notna()].copy(); tt["ou"] = np.sign(tt.total - tt.over_under_line)
    segs = {"favorito_cubre": (t, "fav_cover"), "local_cubre": (t, "ats_home")}
    def rate(df, col):
        x = df[df[col] != 0][col]; k = int((x > 0).sum()); n_ = len(x); return k, n_
    res = []
    def test(name, df, col):
        k, n_ = rate(df, col)
        if n_ < 200: return
        p = stats.binomtest(k, n_, 0.5).pvalue; dec = [rate(df[df.dec == d], col) for d in sorted(df.dec.unique())]; same = sum(1 for kk, nn in dec if nn >= 100 and (kk / nn - .5) * (k / n_ - .5) > 0); tot = sum(1 for kk, nn in dec if nn >= 100)
        res.append({"seg": name, "n": n_, "tasa": round(k / n_, 4), "p": round(p, 4), "decadas_mismo_signo": f"{same}/{tot}"})
    for nm_, df, col in [("favorito cubre (todos)", t, "fav_cover"), ("local cubre (todos)", t, "ats_home")]: test(nm_, df, col)
    for lo, hi in ((0.5, 3), (3.5, 6.5), (7, 9.5), (10, 13.5), (14, 30)):
        g = t[(t.spread_favorite.abs() >= lo) & (t.spread_favorite.abs() <= hi)]; test(f"favorito cubre, spread {lo}-{hi}", g, "fav_cover")
        g2 = g[g.fav_home == 1]; test(f"favorito LOCAL cubre, spread {lo}-{hi}", g2, "fav_cover")
    for lo, hi in ((0, 38), (38.5, 42), (42.5, 46), (46.5, 50), (50.5, 80)): test(f"Over, total {lo}-{hi}", tt[(tt.over_under_line >= lo) & (tt.over_under_line <= hi)], "ou")
    w = tt[tt.weather_wind_mph.notna()]
    for lo, hi in ((0, 5), (6, 10), (11, 15), (16, 40)): test(f"Over, viento {lo}-{hi}mph", w[(w.weather_wind_mph >= lo) & (w.weather_wind_mph <= hi)], "ou")
    test("Over, techo/neutral dome (clima 72F)", tt[tt.weather_detail.fillna("").str.contains("DOME", case=False)], "ou")
    test("Over, total", tt, "ou")
    # BH
    ps = np.array([r["p"] for r in res]); order = np.argsort(ps); mtests = len(ps); bh = np.empty(mtests); prev = 1.0
    for rank, i in zip(range(mtests, 0, -1), order[::-1]): prev = min(prev, ps[i] * mtests / rank); bh[i] = prev
    for r, q in zip(res, bh): r["q_BH"] = round(float(q), 4)
    out["segmentos"] = sorted(res, key=lambda r: r["p"])
    # 4) calibracion P(gana|spread)
    t["home_win"] = (t.margin > 0) + 0.5 * (t.margin == 0)
    tr = t[(t.season >= 1980) & (t.season <= 2017)]; te = t[t.season >= 2018]
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6).fit(tr[["sp_home"]], (tr.margin > 0)); p = lr.predict_proba(te[["sp_home"]])[:, 1]; y = (te.margin > 0).astype(float)
    out["calibracion_spread_a_pgana"] = {"coef": round(float(lr.coef_[0][0]), 4), "intercepto": round(float(lr.intercept_[0]), 3), "logloss_test_2018_25": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4), "n_test": int(len(te)),
                                         "pgana_por_spread": {str(s): round(float(lr.predict_proba([[s]])[0, 1]), 3) for s in (-14, -10, -7, -6, -3, -1, 1, 3, 7)}}
    (D / "kaggle_close_study.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
