#!/usr/bin/env python3
"""
clv_report.py — CLV real de TUS piernas: por cada pierna que analizaste en Ticket Lab (data/stake_price_log.jsonl) compara tu handicap contra la ULTIMA linea de consenso
antes del kickoff (data/line_snapshots.jsonl) y trae el resultado final de ESPN.  CLV en puntos = (tu handicap) - (handicap de cierre del mismo equipo): positivo = compraste mejor que el cierre.
Si en promedio tu CLV es positivo, el precio que consigues es bueno aunque pierdas por varianza; si es negativo, estas pagando de mas ANTES de que el resultado importe.
Uso: python3 scripts/clv_report.py   (se llena sola a medida que pasan los juegos; NFL y college)
"""
from __future__ import annotations
import json, re, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns


def _final_scores(path: str, day: str) -> dict:
    u = f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={day}&limit=300" + ("&groups=80" if "college" in path else "")
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=25))
    except Exception:
        return {}
    out = {}
    for e in d.get("events", []):
        if e["status"]["type"]["state"] != "post":
            continue
        c = e["competitions"][0]
        h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
        out[(h["team"]["abbreviation"], a["team"]["abbreviation"])] = (float(h["score"]), float(a["score"]), h["team"]["displayName"], a["team"]["displayName"])
    return out


def main():
    LP, SN = ROOT / "data" / "stake_price_log.jsonl", ROOT / "data" / "line_snapshots.jsonl"
    if not (LP.exists() and SN.exists()):
        sys.exit("faltan data/stake_price_log.jsonl o data/line_snapshots.jsonl")
    legs = pd.read_json(LP, lines=True).drop_duplicates(["sport", "leg", "game", "odds"])
    snaps = pd.read_json(SN, lines=True)
    snaps["kickoff"] = pd.to_datetime(snaps.kickoff, utc=True); snaps["ts"] = pd.to_datetime(snaps.ts, utc=True)
    rows = []
    for r in legs.itertuples():
        if r.sport != "nfl":
            continue                                                         # college: nombres de equipo distintos entre fuentes; se agrega cuando haya mas datos
        m = re.match(r"^(\S+)\s+([+-]\d+(?:\.\d+)?)$", r.leg)
        if not m:
            continue
        team, h = m.group(1), float(m.group(2))
        away, home = r.game.split(" @ ")
        s = snaps[(snaps.sport == "nfl") & (snaps.home == home) & (snaps.away == away) & (snaps.ts < snaps.kickoff)]
        if s.empty:
            continue
        last = s.sort_values("ts").iloc[-1]
        sp_home = last.spread if pd.notna(last.spread) else None
        det = str(last.details or "")
        tok = det.split()
        if len(tok) == 2 and tok[1].replace("-", "").replace(".", "").isdigit():
            home_line = float(tok[1]) if (ns.team_code(tok[0]) or tok[0]) == home else -float(tok[1])
        else:
            continue
        close_team = home_line if team == home else -home_line                # linea de cierre del equipo (negativo = favorito)
        rows.append({"leg": r.leg, "game": r.game, "tu_handicap": h, "cierre_equipo": close_team, "CLV_pts": h - close_team, "tu_cuota": r.odds, "p_justa": r.p_fair, "EV_por_$1": round(r.p_fair * r.odds - 1, 3), "kickoff": last.kickoff})
    if not rows:
        sys.exit("todavia no hay piernas con foto de linea previa al kickoff.")
    R = pd.DataFrame(rows)
    print(R.round(2).to_string(index=False))
    print(f"\nCLV medio: {R.CLV_pts.mean():+.2f} pts en {len(R)} piernas | EV medio de tus precios contra el consenso: {100*R['EV_por_$1'].mean():+.1f}% por pierna")
    print("Ojo: comprar puntos (handicap mas facil que el cierre) da CLV positivo en puntos pero la cuota baja; el EV por $1 es el numero que cuenta.")
    R.to_csv(ROOT / "data" / "clv_report.csv", index=False)


if __name__ == "__main__":
    main()
