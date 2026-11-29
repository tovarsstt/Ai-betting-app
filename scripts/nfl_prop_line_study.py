#!/usr/bin/env python3
"""nfl_prop_line_study.py — are the posted NFL player-prop lines biased, and does their movement matter? Grades the last pregame snapshot
(data/prop_lines.jsonl) against nflverse play-by-play, joined by player id. Pre-registered in docs/prereg_nfl_20261129.md.

  python3 scripts/nfl_prop_line_study.py --lines data/prop_lines.jsonl --players players.csv --pbp ~/.cache/nflverse/pbp_2026.csv.gz --games games.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

# stat -> (id column, value column or None to count rows, row filter)
STATS = {"receiving_yards": ("receiver_player_id", "receiving_yards", "complete_pass"), "receptions": ("receiver_player_id", None, "complete_pass"),
         "rushing_yards": ("rusher_player_id", "rushing_yards", "rush_attempt"), "carries": ("rusher_player_id", None, "rush_attempt"),
         "passing_yards": ("passer_player_id", "passing_yards", "complete_pass"), "completions": ("passer_player_id", None, "complete_pass"),
         "attempts": ("passer_player_id", None, "attempt_no_sack"), "passing_tds": ("passer_player_id", None, "pass_touchdown"),
         "interceptions": ("passer_player_id", None, "interception")}


def last_pregame(path: str) -> pd.DataFrame:
    d = pd.DataFrame([json.loads(l) for l in open(path)])
    d = d[d.stat.isin(STATS) & d.athlete.notna() & (pd.to_datetime(d.ts, utc=True) < pd.to_datetime(d.kickoff, utc=True))]
    return d.sort_values("ts").groupby(["event", "athlete", "stat"], as_index=False).last()


def actuals(pbp: pd.DataFrame) -> dict:
    pbp = pbp.assign(attempt_no_sack=((pbp.pass_attempt == 1) & (pbp.sack != 1)).astype(int))
    pbp = pbp[pbp.two_point_attempt != 1]
    out = {}
    for stat, (idc, val, flt) in STATS.items():
        t = pbp[(pbp[flt] == 1) & pbp[idc].notna()]
        s = t.groupby(["game_id", idc])[val].sum() if val else t.groupby(["game_id", idc]).size()
        out[stat] = s.to_dict()
    return out


def line_out(label: str, over: np.ndarray) -> str:
    n = len(over)
    if n < 30:
        return f"{label}: muy pocos ({n})"
    w = int(over.sum())
    return f"{label:18s} n={n:5d} | pegó {w / n:.1%} | p={stats.binomtest(w, n, 0.5).pvalue:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("lines", "players", "pbp", "games"):
        ap.add_argument(f"--{a}", required=True)
    a = ap.parse_args()
    props = last_pregame(a.lines)
    pl = pd.read_csv(a.players, usecols=["gsis_id", "espn_id"], low_memory=False).dropna()
    espn_to_gsis = {str(int(float(e))): g for g, e in zip(pl.gsis_id, pl.espn_id)}
    gm = pd.read_csv(a.games, usecols=["game_id", "espn", "week", "season"])
    ev = {str(int(e)): (g, w) for g, e, w in zip(gm.game_id, gm.espn, gm.week) if pd.notna(e)}
    cols = ["game_id", "pass_attempt", "sack", "two_point_attempt", "complete_pass", "rush_attempt", "pass_touchdown", "interception",
            "receiver_player_id", "rusher_player_id", "passer_player_id", "receiving_yards", "rushing_yards", "passing_yards"]
    pbp = pd.read_csv(a.pbp, usecols=cols, low_memory=False)
    act = actuals(pbp)
    appeared = set()
    for c in ("receiver_player_id", "rusher_player_id", "passer_player_id"):
        appeared |= set(map(tuple, pbp[["game_id", c]].dropna().values.tolist()))
    rows, dropped = [], 0
    for r in props.itertuples():
        pid, game = espn_to_gsis.get(str(r.athlete)), ev.get(str(r.event))
        if not pid or not game or (game[0], pid) not in appeared:
            dropped += 1
            continue
        real = float(act[r.stat].get((game[0], pid), 0.0))
        if real == r.line:
            continue
        rows.append({"week": game[1], "stat": r.stat, "over": real > r.line, "move": r.line - (r.open if r.open is not None else r.line)})
    d = pd.DataFrame(rows)
    print(f"{len(d)} props calificadas, {dropped} sin jugador/juego/jugada | semanas {d.week.min()}-{d.week.max()} (bar: p<0.01 y mismo signo en pares e impares)")
    print("\nP1. ¿El Over pega distinto de 50%?")
    print("  " + line_out("TODAS", d.over.values) + f" | pares {d[d.week % 2 == 0].over.mean():.1%} / impares {d[d.week % 2 == 1].over.mean():.1%}")
    for s, part in d.groupby("stat"):
        print("  " + line_out(s, part.over.values) + f" | pares {part[part.week % 2 == 0].over.mean():.1%} / impares {part[part.week % 2 == 1].over.mean():.1%}")
    print("\nP2. Línea movida desde la apertura: ¿pega el lado hacia donde se movió? (jugando al número final)")
    m = d[d.move != 0]
    follow = np.where(m.move > 0, m.over, ~m.over).astype(bool)
    print("  " + line_out("seguir movimiento", follow) + f" | pares {follow[(m.week % 2 == 0).values].mean():.1%} / impares {follow[(m.week % 2 == 1).values].mean():.1%}")
    for lab, part in (("subió -> Over", m[m.move > 0]), ("bajó -> Under", m[m.move < 0])):
        print("  " + line_out(lab, (part.over if lab.startswith("subió") else ~part.over).values))


if __name__ == "__main__":
    main()
