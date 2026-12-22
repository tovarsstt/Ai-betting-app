#!/usr/bin/env python3
"""build_nfl_player_logs.py — bitacora de jugadores NFL (2020+) para SGP/props: data/nfl_player_logs.parquet.
Fuente: nflverse player_stats + schedules (linea y total de cierre de cada juego -> guion esperado del propio equipo). Refresca con nflreadpy si esta disponible
(venv de nfl-lesiones-modelo); si no, usa su cache local. Uso: nfl-lesiones-modelo/.venv/bin/python scripts/build_nfl_player_logs.py"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
FIRST = 2020                                                                 # 2020+ out of sample beat 2022+: log-loss -0.0067 passing yds (-3.5 SE), -0.0075 rushing (-4.6 SE)
CACHE = ROOT / "nfl-lesiones-modelo" / "data_cache"
OUT = ROOT / "data" / "nfl_player_logs.parquet"
try:
    import nflreadpy as nfl
    ps = nfl.load_player_stats(list(range(FIRST, 2027))).to_pandas()
    sc = nfl.load_schedules(list(range(FIRST, 2027))).to_pandas()
    print("fuente: nflreadpy (fresco)")
except Exception:
    ps = pd.read_parquet(CACHE / "player_stats.parquet"); ps = ps[ps.season >= FIRST]
    sc = pd.read_parquet(CACHE / "schedules.parquet"); sc = sc[sc.season >= FIRST]
    print("fuente: cache local")
ps = ps[ps.season_type == "REG"]
cols = ["player_id", "player_display_name", "position", "season", "week", "team", "opponent_team", "attempts", "completions", "passing_yards", "passing_tds", "carries", "rushing_yards", "targets", "receptions", "receiving_yards"]
ps = ps[cols].copy()
rows = []
for side, opp in (("home", "away"), ("away", "home")):
    x = sc[["season", "week", f"{side}_team", "spread_line", "total_line", "game_type"]].copy(); x.columns = ["season", "week", "team", "spread_line", "total_line", "game_type"]
    x["exp_own"] = x.spread_line if side == "home" else -x.spread_line            # nflverse: + = favorito
    rows.append(x[x.game_type == "REG"][["season", "week", "team", "exp_own", "total_line"]])
G = pd.concat(rows)
d = ps.merge(G, on=["season", "week", "team"], how="left").sort_values(["player_id", "season", "week"])


def snap_share() -> pd.DataFrame | None:
    """Offensive snap share per player-game (nflverse snap_counts keys players by pfr id; mapped to gsis through the players table). None if the source is unreachable:
    the model then reads usage as 'average player' instead of failing the nightly job."""
    try:
        ids = nfl.load_players().to_pandas()[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
        sn = nfl.load_snap_counts(list(range(FIRST, 2027))).to_pandas()
        sn = sn[sn.game_type == "REG"].merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="left").dropna(subset=["gsis_id"])
        return sn.groupby(["gsis_id", "season", "week"], as_index=False).offense_pct.max().rename(columns={"gsis_id": "player_id", "offense_pct": "snap_pct"})
    except Exception as e:
        print(f"aviso: sin snap counts ({type(e).__name__}); uso = jugador promedio")
        return None


sn = snap_share()
d = d.merge(sn, on=["player_id", "season", "week"], how="left") if sn is not None else d.assign(snap_pct=np.nan)
tt = d.groupby(["team", "season", "week"])[["targets", "carries"]].transform("sum")                                  # share of his team's targets / carries that game
d["tgt_share"] = d.targets / tt.targets.replace(0, np.nan)
d["car_share"] = d.carries / tt.carries.replace(0, np.nan)
d.to_parquet(OUT)
print(f"{len(d)} filas, {d.player_id.nunique()} jugadores -> {OUT.name}; ultimo: {int(d.season.max())} sem {int(d[d.season == d.season.max()].week.max())}")
