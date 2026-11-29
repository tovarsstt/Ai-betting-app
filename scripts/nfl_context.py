#!/usr/bin/env python3
"""nfl_context.py — the context card for one game: what a bettor notices, computed from data before kickoff, each line with what that trend
has actually been worth against the closing line (2016-2026). Context does NOT move the probability: no trend passed the pre-registered test.

  python3 scripts/nfl_context.py DEN@PIT --season 2026 --week 12 --games games.csv --pbp-dir DIR [--pbp-dir DIR2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import nfl_trend_tests as nt
from nfl_epa_lab import CACHE, OLD_TEAMS


def tail_odds(history: pd.DataFrame, line: float, margins=(1, 7, 14, 21)) -> dict:
    """How often a home team with a closing line within 1 point of this one won by at least m (line = home expected margin)."""
    s = history[history.spread_line.between(line - 1, line + 1) & history.result.notna()]
    return {"n": int(len(s)), **{f"home_by_{m}": float((s.result >= m).mean()) for m in margins}, **{f"away_by_{m}": float((s.result <= -m).mean()) for m in margins}}


def record(games: pd.DataFrame, team: str) -> dict:
    """Season record before the target game, split home/away, straight up and against the line."""
    out = {}
    for where, mask, sign in (("casa", games.home_team == team, 1), ("fuera", games.away_team == team, -1)):
        s = games[mask & games.result.notna()]
        margin, cover = sign * s.result, sign * (s.result - s.spread_line)
        out[where] = f"{int((margin > 0).sum())}-{int((margin < 0).sum())} (vs línea {int((cover > 0).sum())}-{int((cover < 0).sum())})"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", help="AWAY@HOME")
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--games", default=str(CACHE / "games.csv"))
    ap.add_argument("--pbp-dir", action="append")
    a = ap.parse_args()
    a.pbp_dir = a.pbp_dir or [str(CACHE)]
    away, home = a.game.upper().split("@")
    g = pd.read_csv(a.games)
    g = g[g.season >= 2015].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD_TEAMS)
    target = g[(g.season == a.season) & (g.week == a.week) & (g.home_team == home) & (g.away_team == away)]
    if len(target) != 1 or pd.isna(target.spread_line.iloc[0]):
        raise SystemExit(f"no game with a line for {a.game} in {a.season} week {a.week}")
    t = target.iloc[0]
    past = g[(g.gameday < t.gameday) & g.result.notna() & g.spread_line.notna()]          # nothing from kickoff day or later
    frame = pd.concat([past, target.assign(result=np.nan)])
    deff, qb = nt.pbp_tables([Path(p) for p in a.pbp_dir], range(2015, a.season + 1))
    feats = nt.build(frame, deff, qb)
    row = feats[feats.game_id == t.game_id].iloc[0]
    this_season = past[past.season == a.season]

    fmt = lambda v, f: "sin muestra" if pd.isna(v) else f.format(v)
    print(f"{away} @ {home} — {t.gameday}  |  línea: local {-t.spread_line:+.1f}  total {t.total_line}")
    for side, team, qbn in (("a", away, t.away_qb_name), ("h", home, t.home_qb_name)):
        r = record(this_season, team)
        print(f"\n{team} (QB {qbn})")
        print(f"  récord {a.season}: casa {r['casa']} | fuera {r['fuera']}")
        print(f"  defensa vs el año pasado: {fmt(row[f'{side}_def_decline'], '{:+.3f} EPA por jugada (positivo = peor)')}")
        print(f"  QB últimos 16 inicios: balones perdidos {fmt(row[f'{side}_qb_give'], '{:.1%}')} por dropback | altibajos (desv. EPA) {fmt(row[f'{side}_qb_vol'], '{:.2f}')}")
        print(f"  últimos 3 vs la línea: {fmt(row[f'{side}_streak'], '{:+.1f} pts por juego')}" + ("  | QB suplente" if row[f"{side}_backup"] else ""))
    o = tail_odds(past, float(t.spread_line))
    print(f"\nCon una línea así (±1 punto, n={o['n']} juegos desde 2015):")
    print(f"  {home} gana {o['home_by_1']:.0%} | por 7+ {o['home_by_7']:.0%} | por 14+ {o['home_by_14']:.0%} | por 21+ {o['home_by_21']:.0%}")
    print(f"  {away} gana {o['away_by_1']:.0%} | por 7+ {o['away_by_7']:.0%} | por 14+ {o['away_by_14']:.0%} | por 21+ {o['away_by_21']:.0%}")
    print("\nLo que valió cada tendencia contra la línea 2016-2026 (nt = nfl_trend_tests.py): ninguna pasó.")
    print("  localía caliente 46.4% · defensa que decayó 49.7% · QB con altibajos 49.2% · QB que pierde balones 51.5% · suplente 49.3% · racha 49.1%  (hace falta 52.4%)")
    print("  Esto es contexto para entender el juego, no una razón para mover la probabilidad.")


if __name__ == "__main__":
    main()
