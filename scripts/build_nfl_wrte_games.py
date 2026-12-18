#!/usr/bin/env python3
"""build_nfl_wrte_games.py - guarda en data/ las tablas que usa nfl_wrte_props (receptor-partido y TD de equipo) desde el pbp de nflverse.
Uso: python3 scripts/build_nfl_wrte_games.py [carpeta con pbp_YYYY.csv.gz]   (por defecto /tmp/kg/nflverse; si falta un anio se baja del release 'pbp' de nflverse-data)"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import nfl_wrte_props as w

ROOT = Path(__file__).parent.parent
COLS = ["game_id", "season", "week", "season_type", "posteam", "home_team", "home_score", "away_score", "receiver_player_id", "receiver_player_name",
        "complete_pass", "receiving_yards", "pass_touchdown", "rush_touchdown", "two_point_attempt"]
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz"


def main(folder: Path = Path("/tmp/kg/nflverse"), years=range(2022, 2027)) -> None:
    pbp = pd.concat([pd.read_csv(folder / f"pbp_{y}.csv.gz" if (folder / f"pbp_{y}.csv.gz").exists() else URL.format(y=y), usecols=COLS, low_memory=False) for y in years])
    g, t = w.build_games(pbp), w.build_team_tds(pbp)
    g.to_parquet(w.GAMES_FILE); t.to_parquet(w.TEAM_TD_FILE)
    print(f"{len(g)} receptor-partidos, {len(t)} equipo-partidos; ultimo: {int(g.season.max())} sem {int(g[g.season == g.season.max()].week.max())}")


if __name__ == "__main__":
    main(Path(sys.argv[1])) if len(sys.argv) > 1 else main()
