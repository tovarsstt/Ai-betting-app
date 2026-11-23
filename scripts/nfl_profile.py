#!/usr/bin/env python3
"""nfl_profile.py: perfil de contexto de un partido NFL (como el de tenis): sede (techo, superficie, estadio), descanso, rival de division, QBs, y 'niche stats' de cada equipo
en sus ultimos 6 juegos: EPA/jugada ofensivo y defensivo (pase y carrera), % de pase en situaciones neutrales (wp 20-80%), sacks por dropback (ofensiva y defensa), ritmo (jugadas por juego),
con percentil contra la liga. Datos reales: nflverse (nfl-lesiones-modelo/data_cache). ES CONTEXTO, NO EDGE: el escaneo de 13 variables en 6 deportes no encontro ninguna que supere la linea de cierre.
Si falta algo lo dice en 'faltan'. Uso: python3 scripts/nfl_profile.py ARI DET"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
CACHE = next((b / "nfl-lesiones-modelo" / "data_cache" for b in (HERE, HERE.parent.parent.parent) if (b / "nfl-lesiones-modelo" / "data_cache" / "schedules.parquet").exists()), HERE / "nfl-lesiones-modelo" / "data_cache")
_C = {}


def _load():
    if "pbp" not in _C:
        yrs = [y for y in (2024, 2025, 2026) if (CACHE / f"pbp_{y}.parquet").exists()]
        p = pd.concat([pd.read_parquet(CACHE / f"pbp_{y}.parquet") for y in yrs], ignore_index=True)
        p = p[p.epa.notna() & (p["pass"].fillna(0).eq(1) | p.rush.fillna(0).eq(1))].copy()
        _C["pbp"] = p
        _C["sch"] = pd.read_parquet(CACHE / "schedules.parquet")
    return _C["pbp"], _C["sch"]


def _team_games(p: pd.DataFrame, team: str, side: str, n: int = 6) -> pd.DataFrame:
    col = "posteam" if side == "off" else "defteam"
    d = p[p[col] == team]
    order = d.groupby("game_id")[["season", "week"]].first().sort_values(["season", "week"]).tail(n).index
    return d[d.game_id.isin(order)]


def _stats(p: pd.DataFrame, team: str) -> dict | None:
    off, de = _team_games(p, team, "off"), _team_games(p, team, "def")
    if off.game_id.nunique() < 3: return None
    neut = off[(off.wp.between(.2, .8))]
    dbo = off[off.qb_dropback.fillna(0).eq(1)]; dbd = de[de.qb_dropback.fillna(0).eq(1)]
    return {"juegos": int(off.game_id.nunique()), "epa_ataque": off.epa.mean(), "epa_ataque_pase": off[off["pass"] == 1].epa.mean(), "epa_ataque_carrera": off[off.rush == 1].epa.mean(),
            "epa_defensa": de.epa.mean(), "epa_defensa_pase": de[de["pass"] == 1].epa.mean(), "epa_defensa_carrera": de[de.rush == 1].epa.mean(),
            "pase_neutral_pct": 100 * neut["pass"].mean() if len(neut) > 50 else np.nan, "sack_recibido_pct": 100 * dbo.sack.fillna(0).mean() if len(dbo) else np.nan,
            "sack_logrado_pct": 100 * dbd.sack.fillna(0).mean() if len(dbd) else np.nan, "jugadas_por_juego": len(off) / off.game_id.nunique()}


def profile(home: str, away: str, season: int | None = None, week: int | None = None) -> dict:
    p, sch = _load()
    league = {t: _stats(p, t) for t in set(p.posteam.dropna()) if t}
    league = {t: v for t, v in league.items() if v}
    def pct(key, val, higher_better=True):
        arr = np.array([v[key] for v in league.values() if v[key] == v[key]]); 
        return None if val != val or not len(arr) else round(float(100 * np.mean(arr < val)), 0)
    out = {"partido": f"{away} @ {home}", "equipos": {}, "faltan": []}
    for t in (home, away):
        st = league.get(t)
        if not st: out["faltan"].append(f"estadisticas recientes de {t}"); continue
        out["equipos"][t] = {k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in st.items()}
        out["equipos"][t]["percentiles_liga"] = {k: pct(k, st[k]) for k in ("epa_ataque", "epa_defensa", "pase_neutral_pct", "sack_recibido_pct", "sack_logrado_pct", "jugadas_por_juego")}
    g = sch[(sch.home_team == home) & (sch.away_team == away)].sort_values(["season", "week"])
    g = g[(g.season == season) & (g.week == week)] if season and week else g[g.home_score.isna()].head(1) if "home_score" in g and g.home_score.isna().any() else g.tail(1)
    if len(g):
        r = g.iloc[0]
        out["sede"] = {"estadio": r.get("stadium"), "techo": r.get("roof"), "superficie": r.get("surface"), "juego_de_division": bool(r.get("div_game")), "descanso_local": r.get("home_rest"), "descanso_visita": r.get("away_rest")}
        out["qb"] = {"local": r.get("home_qb_name"), "visita": r.get("away_qb_name")}
        out["semana"] = f"{int(r['season'])} sem {int(r['week'])}"
    else:
        out["faltan"].append("fila del calendario (sede/descanso/QB)")
    out["lectura_percentiles"] = "percentil alto = valor alto de esa cifra (en epa_defensa, un percentil BAJO es mejor defensa; en sack_recibido, bajo es mejor)"
    out["nota"] = "CONTEXTO, no edge: las variables de nicho no superaron la linea de cierre en el escaneo (ver data/niche_stats_scan.json)"
    return out


if __name__ == "__main__":
    print(json.dumps(profile(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=1, default=str))
