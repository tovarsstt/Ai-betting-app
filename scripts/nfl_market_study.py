#!/usr/bin/env python3
"""nfl_market_study.py — how NFL prices behave: open vs close, following the move, key numbers, teaser legs, favourite-longshot bias, totals drift.
Exploratory (many looks), so every pattern is shown by era: only what holds in every era is worth anything.

  python3 scripts/nfl_market_study.py --games games.csv --openers openers.jsonl
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from nfl_epa_lab import parse_openers

ERAS = {"1999-2014": (1999, 2014), "2015-2020": (2015, 2020), "2021-2026": (2021, 2026)}


def rec(win: np.ndarray, push: np.ndarray | None = None) -> str:
    push = np.zeros(len(win), bool) if push is None else push
    w, n = int(win[~push].sum()), int((~push).sum())
    return f"{w}-{n - w} {w / n:.1%} (±{1.96 * np.sqrt(.25 / n):.1%})" if n else "-"


def by_era(g: pd.DataFrame):
    for name, (lo, hi) in ERAS.items():
        yield name, g[g.season.between(lo, hi)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--openers", required=True)
    a = ap.parse_args()
    g = pd.read_csv(a.games)
    g = g[g.result.notna() & g.spread_line.notna()].copy()

    m = g.merge(parse_openers(a.openers), on="game_id").dropna(subset=["open", "espn_close"])
    move = m.espn_close - m.open
    print(f"A. APERTURA vs CIERRE (2024-26, n={len(m)})")
    print(f"   error medio apertura {np.abs(m.result - m.open).mean():.3f} | cierre {np.abs(m.result - m.espn_close).mean():.3f} | la línea no se mueve en {np.mean(move == 0):.0%}, se mueve 1.5+ en {np.mean(np.abs(move) >= 1.5):.0%}")
    print("B. SEGUIR EL MOVIMIENTO (apostar al cierre el lado hacia donde se movió)")
    for lo in (0.5, 1.5, 3.0):
        s = m[np.abs(move) >= lo]
        r = np.sign(move[s.index]) * (s.result - s.espn_close)
        print(f"   movimiento >= {lo}: {rec((r > 0).values, (r == 0).values)}")
    print("   y si hubieras tomado ESE lado en la APERTURA (techo teórico: exige adivinar el movimiento)")
    for lo in (0.5, 1.5, 3.0):
        s = m[np.abs(move) >= lo]
        r = np.sign(move[s.index]) * (s.result - s.open)
        print(f"   movimiento >= {lo}: {rec((r > 0).values, (r == 0).values)}")

    print("\nC. NÚMEROS CLAVE: % de juegos que terminan con ese margen exacto")
    for name, s in by_era(g):
        am = s.result.abs()
        print(f"   {name}: " + " | ".join(f"{k}: {np.mean(am == k):.1%}" for k in (1, 2, 3, 4, 6, 7, 10)))

    print("\nD. PIERNAS DE TEASER DE 6 PUNTOS que cruzan 3 y 7 (por pierna se necesita 72.4% si el doble paga -110, 73.9% a -120, 75.8% a -135)")
    for name, s in by_era(g):
        fav_home, fav_away = s[s.spread_line.between(7.5, 8.5)], s[s.spread_line.between(-8.5, -7.5)]
        dog_home, dog_away = s[s.spread_line.between(-2.5, -1.5)], s[s.spread_line.between(1.5, 2.5)]
        fav = np.r_[(fav_home.result - (fav_home.spread_line - 6)).values, (-fav_away.result - (-fav_away.spread_line - 6)).values]
        dog = np.r_[(dog_home.result - dog_home.spread_line + 6).values, (-dog_away.result + dog_away.spread_line + 6).values]
        both = np.r_[fav, dog]
        print(f"   {name}: favoritos 7.5-8.5 {rec(fav > 0, fav == 0)} | underdogs 1.5-2.5 {rec(dog > 0, dog == 0)} | juntos {rec(both > 0, both == 0)}")

    print("\nE. SESGO FAVORITO-LONGSHOT (moneyline real): apostar 1 unidad por cuota")
    dec = lambda x: np.where(x > 0, 1 + x / 100, 1 + 100 / np.abs(x))
    ml = g.dropna(subset=["home_moneyline", "away_moneyline"])
    ml = ml[ml.result != 0]
    sides = pd.DataFrame({"season": np.r_[ml.season, ml.season], "odds": np.r_[dec(ml.home_moneyline.values), dec(ml.away_moneyline.values)], "won": np.r_[ml.result.values > 0, ml.result.values < 0]})
    sides["banda"] = pd.cut(sides.odds, [1, 1.25, 1.5, 2, 2.75, 4, 100], labels=["<1.25", "1.25-1.5", "1.5-2", "2-2.75", "2.75-4", "4+"])
    for name, s in by_era(sides):
        if len(s):
            t = s.assign(ret=np.where(s.won, s.odds - 1, -1.0)).groupby("banda", observed=True).ret.agg(["mean", "size"])
            print(f"   {name}: " + " | ".join(f"{k} {v['mean']:+.1%} (n={int(v['size'])})" for k, v in t.iterrows()))

    print("\nF. TOTALES: puntos reales menos línea de cierre, y % de Over")
    for name, s in by_era(g.dropna(subset=["total_line"])):
        d = s.total - s.total_line
        print(f"   {name}: media {d.mean():+.2f} (±{1.96 * d.std() / np.sqrt(len(d)):.2f}) | Over {rec((d > 0).values, (d == 0).values)}")


if __name__ == "__main__":
    main()
