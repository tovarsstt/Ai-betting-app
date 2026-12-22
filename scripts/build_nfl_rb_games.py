"""
build_nfl_rb_games.py — tabla RB-partido para el TD de RB (nfl_prop_direct.fit_rb_td): acarreos y targets de data/nfl_player_logs.parquet
y TD del jugador (carrera, recepcion o fumble recuperado; sin retornos) del play by play de nflverse (pbp_YYYY.parquet, releases publicos).
Uso: python3 scripts/build_nfl_rb_games.py DIR_CON_PBP [2020 2026]
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "nfl_rb_games.parquet"
COLS = ["season", "week", "season_type", "td_player_id", "touchdown", "return_touchdown"]


def rb_games(logs: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    p = pbp[(pbp.season_type == "REG") & (pbp.touchdown == 1) & (pbp.return_touchdown != 1) & pbp.td_player_id.notna()]
    td = p.groupby(["td_player_id", "season", "week"]).size().rename("td").reset_index().rename(columns={"td_player_id": "player_id"})
    rb = logs[logs.position == "RB"][["player_id", "season", "week", "team", "carries", "targets"]].rename(columns={"carries": "car", "targets": "tgt"})
    out = rb.merge(td, on=["player_id", "season", "week"], how="left").fillna({"td": 0})
    return out.astype({"td": int, "car": float, "tgt": float})


if __name__ == "__main__":
    src = Path(sys.argv[1])
    y0, y1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (2020, 2026)
    pbp = pd.concat([pd.read_parquet(src / f"pbp_{y}.parquet", columns=COLS) for y in range(y0, y1 + 1)])
    g = rb_games(pd.read_parquet(ROOT / "data" / "nfl_player_logs.parquet"), pbp)
    g.to_parquet(OUT)
    print(f"{len(g)} RB-partidos -> {OUT}")
