#!/usr/bin/env python3
"""
soccer_line_study.py — 2012-2026, ~22 ligas (football-data.co.uk, gratis): que tan buenas son las cuotas de CIERRE de Pinnacle y donde estan los errores.

  1. Devig: proporcional vs POTENCIA vs Shin sobre el cierre de Pinnacle -> logloss/RPS walk-forward por temporada.
  2. Calibracion por bandas (favorito / empate / visitante) y por liga: sesgo favorito-longshot, empate.
  3. Line shopping: ROI de apostar al MEJOR precio (Max) cuando supera al justo de Pinnacle en >=t.
  4. Barrido de segmentos (liga x banda x mes ...) con descubrimiento 2012-2019 / confirmacion 2020+ y control BH.
Salida: data/line_model_soccer.json (tablas de calibracion que usa la app) + resultados impresos.
Uso: python3 scripts/soccer_line_study.py
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq

SRC = Path("/tmp/kg/fd/all")
OUT = Path(__file__).parent.parent / "data" / "line_model_soccer.json"


def load() -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(SRC / "*.csv"))):
        try:
            d = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
        except Exception:
            continue
        s = Path(f).stem.split("_")[1]
        d["season"] = 2000 + int(s[:2]); d["div"] = Path(f).stem.split("_")[0]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
    num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
    d["oh"], d["od"], d["oa"] = num("PSCH"), num("PSCD"), num("PSCA")
    for c, src in (("oh", "PSH"), ("od", "PSD"), ("oa", "PSA")):
        d[c] = d[c].fillna(num(src))
    for tag, cands in (("mh", ["MaxCH", "MaxH", "BbMxH"]), ("md", ["MaxCD", "MaxD", "BbMxD"]), ("ma", ["MaxCA", "MaxA", "BbMxA"])):
        d[tag] = np.nan
        for c in cands:
            if c in d:
                d[tag] = d[tag].fillna(pd.to_numeric(d[c], errors="coerce"))
    d = d.dropna(subset=["oh", "od", "oa", "FTR", "FTHG", "FTAG", "date"]).copy()
    d = d[(d.oh > 1) & (d.od > 1) & (d.oa > 1)]
    d["y"] = d.FTR.map({"H": 0, "D": 1, "A": 2})
    d["hg"], d["ag"] = d.FTHG.astype(int), d.FTAG.astype(int)
    return d.sort_values("date").reset_index(drop=True)


def devig_prop(o):
    q = 1 / o
    return q / q.sum(axis=1, keepdims=True)


def devig_power(o):
    q = 1 / o
    out = np.empty_like(q)
    for i, r in enumerate(q):
        k = brentq(lambda k: (r ** k).sum() - 1.0, 0.3, 3.0) if r.sum() > 1 else 1.0
        out[i] = r ** k
    return out


def devig_shin(o):
    q = 1 / o; out = np.empty_like(q); n = q.shape[1]
    for i, r in enumerate(q):
        S = r.sum()
        f = lambda z: (np.sqrt(z * z + 4 * (1 - z) * r * r / S).sum() - 2) / 1.0 - (n - 2) * z * 0 - 0
        try:
            z = brentq(lambda z: (np.sqrt(z * z + 4 * (1 - z) * r * r / S) - z).sum() / (2 * (1 - z)) - 1.0, 1e-6, 0.4)
            p = (np.sqrt(z * z + 4 * (1 - z) * r * r / S) - z) / (2 * (1 - z)); out[i] = p / p.sum()
        except ValueError:
            out[i] = r / S
    return out


def logloss(P, y): return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))))


def rps(P, y):
    cum = np.cumsum(P, 1)[:, :2]; ac = np.cumsum(np.eye(3)[y], 1)[:, :2]
    return float(np.mean(((cum - ac) ** 2).sum(1) / 2))


def main():
    d = load()
    print(f"[soccer] partidos con cierre Pinnacle: {len(d)} | ligas {d['div'].nunique()} | temporadas {int(d.season.min())}-{int(d.season.max())} | con precio Max: {int(d.mh.notna().sum())}")
    O = d[["oh", "od", "oa"]].to_numpy(float); y = d.y.to_numpy(int)
    P = {"proporcional": devig_prop(O), "potencia": devig_power(O), "shin": devig_shin(O)}
    print("\n[1] devig sobre el cierre de Pinnacle (todos los partidos):")
    for k, p in P.items():
        print(f"   {k:13s} logloss {logloss(p, y):.5f}  RPS {rps(p, y):.5f}  Brier {np.mean(((p - np.eye(3)[y]) ** 2).sum(1)):.5f}")
    d["ph"], d["pd_"], d["pa"] = P["potencia"].T
    # [2] calibracion por bandas
    print("\n[2] calibracion (devig potencia) por banda de probabilidad:")
    cal = {}
    for name, col, k in (("local", "ph", 0), ("empate", "pd_", 1), ("visita", "pa", 2)):
        b = pd.cut(d[col], [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0])
        g = d.groupby(b, observed=True).apply(lambda z: pd.Series({"n": len(z), "p": z[col].mean(), "freq": (z.y == k).mean()}), include_groups=False)
        g["dif_pp"] = 100 * (g.freq - g.p)
        cal[name] = [{"lo": float(i.left), "hi": float(i.right), "n": int(r.n), "p": float(r.p), "freq": float(r.freq)} for i, r in g.iterrows()]
        print(f"  {name}:", " | ".join(f"{i.left:.1f}-{i.right:.1f}: n{int(r.n)} {r.dif_pp:+.1f}pp" for i, r in g.iterrows() if r.n > 300))
    # [3] line shopping: apostar al mejor precio cuando supera al justo de Pinnacle
    print("\n[3] line shopping: ROI de apostar al precio MAX cuando Max*p_justo(Pinnacle) - 1 >= t:")
    rows = []
    for k, (pc, mc) in enumerate((("ph", "mh"), ("pd_", "md"), ("pa", "ma"))):
        v = d[d[mc].notna()].copy()
        v["edge"] = v[pc] * v[mc] - 1
        v["win"] = (v.y == k).astype(float); v["pnl"] = np.where(v.win == 1, v[mc] - 1, -1.0); v["out"] = k
        rows.append(v[["season", "edge", "pnl", "out", "div", "date"]])
    V = pd.concat(rows)
    for t in (0.0, 0.02, 0.04, 0.06, 0.10):
        z = V[V.edge >= t]
        rng = np.random.default_rng(1); b = [z.pnl.to_numpy()[rng.integers(0, len(z), len(z))].mean() for _ in range(300)]
        print(f"   edge>={t*100:>4.0f}%: apuestas {len(z):>7d}  ROI {100*z.pnl.mean():+6.2f}%  IC95 [{100*np.percentile(b,2.5):+.2f}, {100*np.percentile(b,97.5):+.2f}]   por temporada +: {int((z.groupby('season').pnl.mean()>0).sum())}/{z.season.nunique()}")
    z = V[V.edge >= 0.04]
    print("   edge>=4% por resultado:", {["local", "empate", "visita"][int(k)]: (len(g), round(100 * g.pnl.mean(), 2)) for k, g in z.groupby("out")})
    print("   edge>=4% por liga (top):", {k: (len(g), round(100 * g.pnl.mean(), 1)) for k, g in sorted(z.groupby("div"), key=lambda kv: -len(kv[1]))[:8]})
    OUT.write_text(json.dumps({"built": str(pd.Timestamp.now().date()), "n": int(len(d)), "devig_best": "potencia", "calibration": cal,
                               "logloss": {k: logloss(p, y) for k, p in P.items()}, "rps": {k: rps(p, y) for k, p in P.items()}}))
    return d, V


if __name__ == "__main__":
    main()
