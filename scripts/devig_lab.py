#!/usr/bin/env python3
"""
devig_lab.py — como quitar el margen (vig) de un mercado de forma OPTIMA, medido con datos reales.

Metodos (q_i = 1/cuota_i, S = sum q_i > 1 es el overround):
  proporcional : p_i = q_i / S                        (supone margen proporcional a la prob; subestima favoritos y sobreestima longshots)
  aditivo      : p_i = q_i - (S-1)/n                  (mismo recorte absoluto)
  potencia     : p_i = q_i^k, k tal que sum p_i = 1   (el margen pesa mas en los longshots)
  odds-ratio   : p_i = q_i / (c + (1-c) q_i)  (Cheung): razon de momios constante
  Shin         : modelo de insider trading con fraccion z de informados
Se mide con LOGLOSS / Brier sobre resultados reales:
  futbol 1X2 (91k partidos, cierre Pinnacle), tenis 2-way (58k, Pinnacle), NFL ML 2-way (nflverse 2012-2025).
Uso: python3 scripts/devig_lab.py
"""
from __future__ import annotations
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq


def prop(q): return q / q.sum(1, keepdims=True)
def additive(q): return np.clip(q - (q.sum(1, keepdims=True) - 1) / q.shape[1], 1e-6, None) / np.clip(q - (q.sum(1, keepdims=True) - 1) / q.shape[1], 1e-6, None).sum(1, keepdims=True)


def power(q):
    out = np.empty_like(q)
    for i, r in enumerate(q):
        out[i] = r ** brentq(lambda k: (r ** k).sum() - 1, 0.3, 3.0) if r.sum() > 1 else r
    return out


def odds_ratio(q):
    out = np.empty_like(q)
    for i, r in enumerate(q):
        if r.sum() <= 1:
            out[i] = r; continue
        c = brentq(lambda c: (r / (c + (1 - c) * r)).sum() - 1, 1.0, 5.0)         # c>1 reduce probabilidades
        out[i] = r / (c + (1 - c) * r)
    return out


def shin(q):
    out = np.empty_like(q)
    for i, r in enumerate(q):
        S = r.sum()
        try:
            z = brentq(lambda z: ((np.sqrt(z * z + 4 * (1 - z) * r * r / S) - z) / (2 * (1 - z))).sum() - 1, 1e-8, 0.4)
            p = (np.sqrt(z * z + 4 * (1 - z) * r * r / S) - z) / (2 * (1 - z)); out[i] = p / p.sum()
        except ValueError:
            out[i] = r / S
    return out


METHODS = {"proporcional": prop, "aditivo": additive, "potencia": power, "odds-ratio": odds_ratio, "Shin": shin}


def score(P, y):
    ll = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)))
    br = np.mean(((P - np.eye(P.shape[1])[y]) ** 2).sum(1))
    return ll, br


def study(name, O, y, boot=300):
    q = 1 / O
    print(f"\n== {name}  (n={len(y)}, overround medio {100*(q.sum(1).mean()-1):.2f}%)")
    base = None; rng = np.random.default_rng(1); idx = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
    res = {}
    for k, f in METHODS.items():
        P = f(q); res[k] = P
        ll, br = score(P, y)
        base = base or (ll, k)
        print(f"   {k:13s} logloss {ll:.5f}  Brier {br:.5f}  vs proporcional {1e5*(base[0]-ll):+.1f} e-5")
    best = min(res, key=lambda k: score(res[k], y)[0]); print("   mejor:", best)
    # significancia del mejor vs proporcional
    d = [(-np.log(np.clip(res["proporcional"][np.arange(len(y)), y], 1e-9, 1)) + np.log(np.clip(res[best][np.arange(len(y)), y], 1e-9, 1)))[i].mean() for i in idx]
    print(f"   {best} - proporcional: {1e5*np.mean(d):+.1f} e-5 logloss/obs, IC95 [{1e5*np.percentile(d,2.5):+.1f}, {1e5*np.percentile(d,97.5):+.1f}]")
    return best


def main():
    import soccer_line_study as S
    d = S.load()
    O = d[["oh", "od", "oa"]].to_numpy(float)[:40000]; y = d.y.to_numpy(int)[:40000]
    study("Futbol 1X2 (Pinnacle cierre)", O, y)
    rows = []
    for f in sorted(glob.glob("/tmp/td/[mw]20*.xlsx")):
        x = pd.read_excel(f); rows.append(x[["PSW", "PSL"]])
    t = pd.concat(rows).dropna(); t = t[(t.PSW > 1) & (t.PSL > 1) & (t.PSW != t.PSL)]
    rng = np.random.default_rng(3); flip = rng.random(len(t)) < 0.5                 # orden aleatorio: sin fuga por ganador-primero
    O2 = np.where(flip[:, None], t[["PSL", "PSW"]].to_numpy(float), t[["PSW", "PSL"]].to_numpy(float)); y2 = np.where(flip, 1, 0)
    study("Tenis 2-way (Pinnacle cierre, orden aleatorio)", O2, y2)
    try:
        import polars as pl
        s = pl.read_parquet("/Users/josetovar/Documents/APP AI BETS/.claude/worktrees/peaceful-chaplygin-25815c/nfl-lesiones-modelo/data_cache/schedules.parquet").to_pandas()
        s = s[(s.game_type == "REG") & s.result.notna() & s.home_moneyline.notna() & s.away_moneyline.notna() & (s.result != 0)]
        dec = lambda o: np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o))
        O3 = np.c_[dec(s.home_moneyline.to_numpy(float)), dec(s.away_moneyline.to_numpy(float))]; y3 = (s.result.to_numpy() < 0).astype(int)
        study("NFL moneyline 2-way (nflverse)", O3, y3)
    except Exception as e:
        print("NFL omitido:", repr(e)[:80])


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
