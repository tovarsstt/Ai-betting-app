"""
build_nfl_late_states.py — tabla de estados de fin de partido para nfl_live.late_final_margins.
Lee play by play de nflverse (pbp_YYYY.parquet, releases publicos) y guarda en data/nfl_late_states.npz cada jugada de pase/carrera
de temporada regular con 18 minutos o menos: f, yardline_100, ventaja y spread desde la ofensiva, down y lo que cambio el margen hasta el final (dO).
Uso: python3 scripts/build_nfl_late_states.py DIR_CON_PBP [2016 2026]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["season_type", "game_seconds_remaining", "posteam", "home_team", "posteam_score", "defteam_score",
        "yardline_100", "down", "spread_line", "result", "play_type"]
OUT = Path(__file__).resolve().parent.parent / "data" / "nfl_late_states.npz"


def late_rows(pbp: pd.DataFrame) -> dict:
    d = pbp[(pbp.season_type == "REG") & pbp.posteam.notna() & pbp.down.notna() & pbp.result.notna() & pbp.spread_line.notna()
            & pbp.yardline_100.notna() & (pbp.game_seconds_remaining > 0) & (pbp.game_seconds_remaining <= 1080) & pbp.play_type.isin(["pass", "run"])]
    d = d[d.posteam_score.notna() & d.defteam_score.notna()]
    sgn = np.where(d.posteam == d.home_team, 1.0, -1.0)
    lead = (d.posteam_score - d.defteam_score).to_numpy(float)      # marcador ANTES de la jugada (total_home_score es el de despues: en la jugada de TD ya traia los 6)
    return {"f": (d.game_seconds_remaining / 3600.0).to_numpy(np.float32), "yl": d.yardline_100.to_numpy(np.float32),
            "lead_o": lead.astype(np.float32), "mu_o": (sgn * d.spread_line.to_numpy(float)).astype(np.float32),
            "down": d.down.to_numpy(np.float32), "dO": (sgn * d.result.to_numpy(float) - lead).astype(np.int16)}


if __name__ == "__main__":
    src = Path(sys.argv[1])
    y0, y1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (2016, 2026)
    pbp = pd.concat([pd.read_parquet(src / f"pbp_{y}.parquet", columns=COLS) for y in range(y0, y1 + 1)])
    rows = late_rows(pbp)
    np.savez_compressed(OUT, **rows)
    print(f"{len(rows['f'])} jugadas -> {OUT}")
