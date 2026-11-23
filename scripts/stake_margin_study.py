#!/usr/bin/env python3
"""stake_margin_study.py — ingenieria inversa del precio de Stake con TUS tickets: margen por pierna = (1/cuota)/p_justa - 1, agrupado por desplazamiento de la linea
respecto a la linea de mercado de ESPN (cuantos puntos "compraste") y por deporte. Requiere data/stake_price_log.jsonl (se llena solo al usar Ticket Lab)."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
L = Path(__file__).parent.parent / "data" / "stake_price_log.jsonl"
if not L.exists():
    sys.exit("sin datos todavia: usa Ticket Lab")
d = pd.read_json(L, lines=True).drop_duplicates(["sport", "leg", "game", "odds"])
d["margen_pct"] = 100 * ((1 / d.odds) / d.p_fair - 1)
def offset(r):
    m = re.search(r"([+-]\d+(?:\.\d+)?)\s*$", r.leg)
    if not m or pd.isna(r.market_home_spread): return np.nan
    h = float(m.group(1)); team = r.leg.rsplit(" ", 1)[0]
    away, home = r.game.split(" @ ")
    ms = r.market_home_spread if any(w in home for w in team.split()[:1]) else -r.market_home_spread       # linea de mercado del equipo (negativo = favorito)
    return h - ms                                                                                          # >0: linea MAS FACIL que el mercado (compraste puntos)
d["puntos_comprados"] = d.apply(offset, axis=1)
print(f"{len(d)} piernas unicas | margen medio {d.margen_pct.mean():+.1f}% | mediana {d.margen_pct.median():+.1f}%")
print(d.groupby("sport").margen_pct.agg(["size", "mean", "median"]).round(1))
b = pd.cut(d.puntos_comprados, [-99, -1.5, -0.01, 0.01, 1.5, 3, 99])
print(d.groupby(b, observed=True).margen_pct.agg(["size", "mean"]).round(1))
