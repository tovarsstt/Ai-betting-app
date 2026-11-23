#!/usr/bin/env python3
"""build_nfl_player_logs.py — bitacora de jugadores NFL (2022+) para SGP/props: data/nfl_player_logs.parquet.
Fuente: nflverse player_stats + schedules (linea y total de cierre de cada juego -> guion esperado del propio equipo). Refresca con nflreadpy si esta disponible
(venv de nfl-lesiones-modelo); si no, usa su cache local. Uso: nfl-lesiones-modelo/.venv/bin/python scripts/build_nfl_player_logs.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "nfl-lesiones-modelo" / "data_cache"
OUT = ROOT / "data" / "nfl_player_logs.parquet"
try:
    import nflreadpy as nfl
    ps = nfl.load_player_stats(list(range(2022, 2027))).to_pandas()
    sc = nfl.load_schedules(list(range(2022, 2027))).to_pandas()
    print("fuente: nflreadpy (fresco)")
except Exception:
    ps = pd.read_parquet(CACHE / "player_stats.parquet"); ps = ps[ps.season >= 2022]
    sc = pd.read_parquet(CACHE / "schedules.parquet"); sc = sc[sc.season >= 2022]
    print("fuente: cache local")
ps = ps[ps.season_type == "REG"]
cols = ["player_id", "player_display_name", "position", "season", "week", "team", "opponent_team", "attempts", "passing_yards", "carries", "rushing_yards", "targets", "receptions", "receiving_yards"]
ps = ps[cols].copy()
rows = []
for side, opp in (("home", "away"), ("away", "home")):
    x = sc[["season", "week", f"{side}_team", "spread_line", "total_line", "game_type"]].copy(); x.columns = ["season", "week", "team", "spread_line", "total_line", "game_type"]
    x["exp_own"] = x.spread_line if side == "home" else -x.spread_line            # nflverse: + = favorito
    rows.append(x[x.game_type == "REG"][["season", "week", "team", "exp_own", "total_line"]])
G = pd.concat(rows)
d = ps.merge(G, on=["season", "week", "team"], how="left").sort_values(["player_id", "season", "week"])
d.to_parquet(OUT)
print(f"{len(d)} filas, {d.player_id.nunique()} jugadores -> {OUT.name}; ultimo: {int(d.season.max())} sem {int(d[d.season == d.season.max()].week.max())}")
