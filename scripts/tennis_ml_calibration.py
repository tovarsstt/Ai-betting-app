#!/usr/bin/env python3
"""tennis_ml_calibration.py — calibra el ML SIN VIG de Pinnacle (tennis-data.co.uk, 58k partidos ATP+WTA 2014-2025, devig por POTENCIA como en la app) por tour y banda de P(favorito).
Reemplaza la tabla basada en el dataset ganador-primero de Kaggle (que sobreestimaba el sesgo de las favoritas WTA: +3 a +4.7 pp vs +0.1 a +1.9 pp contra Pinnacle).
El favorito se define por la cuota mas baja (nunca por identidad del ganador); se excluyen cuotas iguales. Escribe 'ml_cal' en data/line_model_tennis.json."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path("/tmp/td")
OUT = Path(__file__).parent.parent / "data" / "line_model_tennis.json"
PB = np.array([0.5, 0.58, 0.66, 0.74, 0.82, 0.90, 1.0001])


def power2(oa, ob):
    qa, qb = 1 / oa, 1 / ob; lo, hi = 0.3, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        if qa ** k + qb ** k > 1: lo = k
        else: hi = k
    return qa ** k / (qa ** k + qb ** k)


rows = []
for f in sorted(glob.glob(str(SRC / "[mw]20*.xlsx"))):
    d = pd.read_excel(f); d["tour"] = "WTA" if Path(f).name.startswith("w") else "ATP"; rows.append(d[["tour", "PSW", "PSL"]])
d = pd.concat(rows).dropna(); d = d[(d.PSW > 1) & (d.PSL > 1) & (d.PSW != d.PSL)].copy()
pw = np.array([power2(a, b) for a, b in zip(d.PSW, d.PSL)])           # P(ganador) segun el mercado; el favorito es el de menor cuota
d["p_fav"] = np.maximum(pw, 1 - pw); d["fav_won"] = (d.PSW < d.PSL).astype(float); d["band"] = np.digitize(d.p_fav, PB) - 1
cal = {f"{t}|{int(b)}": {"n": int(len(z)), "p_mkt": float(z.p_fav.mean()), "freq": float(z.fav_won.mean())} for (t, b), z in d.groupby(["tour", "band"]) if len(z) >= 300}
# ---- distribucion de margen de juegos del favorito (tour-level, Pinnacle): reemplaza las celdas del dataset de Kaggle (mezcla ITF/Challenger: margenes mas grandes) ----
rows2 = []
for f in sorted(glob.glob(str(SRC / "[mw]20*.xlsx"))):
    x = pd.read_excel(f); x["tour"] = "WTA" if Path(f).name.startswith("w") else "ATP"; rows2.append(x)
x = pd.concat(rows2, ignore_index=True)
x = x[(x.PSW > 1) & (x.PSL > 1) & (x.PSW != x.PSL) & x.Comment.fillna("Completed").eq("Completed")].copy()
x["gw"] = x[[f"W{i}" for i in range(1, 6)]].fillna(0).sum(axis=1); x["gl"] = x[[f"L{i}" for i in range(1, 6)]].fillna(0).sum(axis=1)
x["bo"] = x["Best of"].fillna(3).astype(int)
pw2 = np.array([power2(a, b) for a, b in zip(x.PSW, x.PSL)]); x["p_fav"] = np.maximum(pw2, 1 - pw2); x["fav_won"] = x.PSW < x.PSL
x["m_fav"] = np.where(x.fav_won, x.gw - x.gl, -(x.gw - x.gl)); x["band"] = np.digitize(x.p_fav, PB) - 1
mf = {}
x["fs"] = np.where(x.fav_won, x.Wsets, x.Lsets).astype(float); x["os"] = np.where(x.fav_won, x.Lsets, x.Wsets).astype(float)
for (t, bo, b), z in x.groupby(["tour", "bo", "band"]):
    if len(z) >= 60:
        sets = {"fav20": float(np.mean((z.fs == 2) & (z.os == 0))), "fav21": float(np.mean((z.fs == 2) & (z.os == 1))), "opp21": float(np.mean((z.os == 2) & (z.fs == 1))), "opp20": float(np.mean((z.os == 2) & (z.fs == 0)))} if bo == 3 else None
        mf[f"{t}|{int(bo)}|{int(b)}"] = {"n": int(len(z)), "p_fav_mean": float(z.p_fav.mean()), "hist": np.bincount((np.clip(z.m_fav.to_numpy(float), -40, 40) + 40).astype(int), minlength=81).tolist(), "sets": sets, "source": "tennis-data Pinnacle"}
M = json.loads(OUT.read_text()); M["margin_fav"] = {**M.get("margin_fav", {}), **mf}; M["ml_cal"] = cal; M["ml_cal_source"] = "tennis-data.co.uk Pinnacle closing, power devig, 2014-2025"; OUT.write_text(json.dumps(M))
for k, v in sorted(cal.items()): print(k, v["n"], f"mkt {v['p_mkt']:.3f} real {v['freq']:.3f} dif {100*(v['freq']-v['p_mkt']):+.2f}pp")
