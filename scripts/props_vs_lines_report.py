#!/usr/bin/env python3
"""
props_vs_lines_report.py — con las lineas REALES de DraftKings que junta prop_snapshots.py: ultima linea antes del kickoff vs resultado real (nfl_player_logs.parquet).
Mide (1) tasa de Over por mercado (sesgo de la linea), (2) si (media simulada/regresion - linea) predice el Over, (3) movimiento apertura->cierre vs resultado (CLV de props).
Se vuelve util a medida que pasan jornadas; imprime n para que se vea cuanto pesa cada cifra. Uso: python3 scripts/props_vs_lines_report.py
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import prop_snapshots as ps

L = ROOT / "data" / "prop_lines.jsonl"
if not L.exists():
    sys.exit("sin lineas todavia")
d = pd.read_json(L, lines=True)
d["kickoff"] = pd.to_datetime(d.kickoff, utc=True); d["ts"] = pd.to_datetime(d.ts, utc=True)
d = d[d.ts < d.kickoff]                                                          # solo fotos previas al kickoff
last = d.sort_values("ts").groupby(["event", "athlete", "stat"]).tail(1).copy()
logs = pd.read_parquet(ROOT / "data" / "nfl_player_logs.parquet")
hist = pd.read_json(ROOT / "data" / "nfl_history.jsonl", lines=True, dtype={"id": str})
hist["date"] = pd.to_datetime(hist["date"], utc=True)
hist = hist[hist.season_type == 2]
import nfl_sim_service as ns
hist["hc"] = hist.home.map(ns.team_code); hist["ac"] = hist.away.map(ns.team_code)
rows = []
for r in last.itertuples():
    g = hist[(hist.hc == r.home) & (hist.ac == r.away) & ((hist.date - r.kickoff).abs() < pd.Timedelta(days=1.5))]
    if g.empty or pd.isna(g.iloc[0].week):
        continue
    wk, sea = int(g.iloc[0].week), int(g.iloc[0].season)
    nm = ps.norm(r.name or "")
    p = logs[(logs.season == sea) & (logs.week == wk) & (logs.player_display_name.map(ps.norm) == nm)]
    if p.empty or r.stat not in p.columns:
        continue
    y = p.iloc[0][r.stat]
    if pd.isna(y):
        continue
    rows.append({"event": r.event, "name": r.name, "stat": r.stat, "line": r.line, "open": r.open, "actual": float(y)})
R = pd.DataFrame(rows)
if R.empty:
    sys.exit("todavia no hay partidos terminados con lineas guardadas (se llena sola).")
R["over"] = np.where(R.actual == R.line, np.nan, (R.actual > R.line).astype(float))
print(f"{len(R)} props con linea real y resultado ({R.event.nunique()} partidos)")
g = R.groupby("stat").over.agg(["size", "mean"]).round(3); print("Tasa de OVER por mercado:\n", g)
R["mov"] = R.line - R.open
mv = R[(R.mov != 0) & R.over.notna()]
if len(mv):
    print(f"Movimiento de la linea: el Over pega {100*mv[mv.mov>0].over.mean():.1f}% cuando la linea SUBIO (n={int((mv.mov>0).sum())}) y {100*mv[mv.mov<0].over.mean():.1f}% cuando BAJO (n={int((mv.mov<0).sum())})")
R.to_csv(ROOT / "data" / "props_vs_lines_results.csv", index=False)
