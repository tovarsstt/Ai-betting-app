#!/usr/bin/env python3
"""
nfl_props_board.py — hoja de props de UN juego NFL: para los jugadores clave de cada equipo (QB1, RB1, WR1-2, TE1) la distribucion simulada del stat (yardas de pase,
acarreo, recepcion y recepciones) condicionada al guion del partido (simulador drive por drive + regresion de rol) y la P de Over / cuota justa en una escalera de lineas.
Mismos motores que el SGP (nfl_sgp_ticket): los props de un mismo partido estan correlacionados con el margen y el total. Sin lineas historicas del libro no se afirma edge:
es una referencia de precio justo, no una senal.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import nfl_props_fair as pf
import nfl_sgp as S
import nfl_sim_service as ns
import nfl_sgp_ticket as sg

_C: dict = {}


def key_players(logs: pd.DataFrame, team: str, out_names: set | None = None) -> list[tuple[str, str, str]]:
    """[(nombre, columna_stat, rol_hint)] de los titulares probables segun volumen reciente (ultimos 6 juegos del equipo)."""
    cur = logs[(logs.team == team) & (logs.season == logs.season.max())]
    wk = sorted(cur.week.unique())[-6:]
    cur = cur[cur.week.isin(wk)]
    if out_names:                                                   # jugadores Out/Doubtful/IR segun ESPN: no se les arma prop (antes salia Lamar Jackson estando OUT)
        cur = cur[~cur.player_display_name.isin(out_names)]
    out = []
    qb = cur[cur.position == "QB"].groupby("player_display_name").attempts.sum().sort_values(ascending=False)
    if len(qb): out.append((qb.index[0], "passing_yards", "QB"))
    rb = cur[cur.position == "RB"].groupby("player_display_name").carries.sum().sort_values(ascending=False)
    if len(rb): out.append((rb.index[0], "rushing_yards", "RB"))
    rec = cur[cur.position.isin(["WR", "TE"])].groupby(["player_display_name", "position"]).targets.sum().sort_values(ascending=False)
    try:
        import roster_moves as rm
        gone = {rm._n(x) for x in rm.moved_out(team)}
        rec = rec[[rm._n(nm) not in gone for (nm, _pos) in rec.index]]                      # ya no es de este equipo (traspasado)
        out = [o for o in out if rm._n(o[0]) not in gone]
        arrivals = rm.moved_in(team)
    except Exception:
        arrivals = []
    for (nm, pos), _ in rec.head(4 - min(len(arrivals), 2)).items():
        out += [(nm, "receiving_yards", "WR"), (nm, "receptions", "WR")]
    for nm in arrivals:                                                                      # llegadas: sin historial con el equipo; su rol se estima por la jerarquia de objetivos
        out += [(nm, "receiving_yards", "WR"), (nm, "receptions", "WR")]
    return out


def add_market_probs(ladder: list[dict], stat: str, main_line: float) -> None:
    """Columns from nfl_props_fair: the book's main line is 50/50 and the learned shape prices every other rung. This is the version tested on
    3,442 posted lines of 2026; ESPN gives no NFL prop prices, so the main line is taken as even."""
    try:
        shapes = json.loads(pf.SHAPES.read_text())
        for row in ladder:
            p = pf.over_probability(shapes, stat, main_line, row["linea"])
            row.update({"P_over_mercado": round(p, 4), "cuota_mercado_over": round(1 / p, 2), "cuota_mercado_under": round(1 / (1 - p), 2)})
    except (OSError, KeyError):
        pass                                             # no shapes file or a stat without one: the sim columns stand alone


def board(home: str, away: str, n_sim: int = 10000) -> dict:
    hit = _C.get((home, away, n_sim))
    if hit:
        return hit
    sim = ns.simulate_matchup(home, away, n=n_sim, return_arrays=True)
    if sim.get("status") != "OK":
        return {"status": "SIM_ERROR", "detalle": sim.get("error")}
    M, T = np.asarray(sim["_arrays"][0], float), np.asarray(sim["_arrays"][1], float)
    logs = pd.read_parquet(sg.LOGS)
    players, meta = [], []
    inj = (sim.get("injuries") or {}).get("items", [])
    out_names = {i["player"] for i in inj if str(i.get("status", "")).lower() in ("out", "doubtful", "injured reserve", "ir", "suspended")}
    for team in (home, away):
        for nm, col, role in key_players(logs, team, out_names):
            pl, err = sg.build_player(nm, col, role, home, away, logs)
            if pl is None or any(p["name"] == nm and p["stat"] == pl["stat"] and p.get("_col") == col for p in players):
                continue
            pl["_col"] = col; pl["name"] = f"{nm}|{col}"; pl["_label"] = nm
            players.append(pl)
    # nfl_sgp usa el nombre como clave: nombre|col evita colision entre yardas y recepciones del mismo jugador
    r = S.simulate(players, script=(M, T), seed=9, home_team=home)
    dk = {}
    try:
        import nfl_ticket as nt, prop_snapshots as ps
        eid = nt.espn_lines().get((home, away), {}).get("event_id")
        dk = ps.dk_props(eid) if eid else {}
    except Exception:
        dk = {}
    st = r["stats"]; out = []
    unit = {"passing_yards": "yardas de pase", "rushing_yards": "yardas por acarreo", "receiving_yards": "yardas de recepcion", "receptions": "recepciones"}
    for p in players:
        x = st[p["name"]]; col = p["_col"]
        qs = np.percentile(x, [10, 25, 40, 50, 60, 75, 90])
        lines = sorted({float(np.floor(q) + 0.5) for q in qs})
        ladder = [{"linea": L, "P_over": round(float(np.mean(x > L)), 4), "cuota_justa_over": round(1 / max(float(np.mean(x > L)), 1e-6), 2), "P_under": round(float(np.mean(x < L)), 4), "cuota_justa_under": round(1 / max(float(np.mean(x < L)), 1e-6), 2)} for L in lines]
        d = dk.get((__import__("prop_snapshots").norm(p["_label"]), col))
        dkd = None
        if d:
            L = float(d[1]); po = float(np.mean(x > L)) + 0.5 * float(np.mean(x == L))
            dkd = {"linea": L, "apertura": d[0], "P_over": round(po, 4), "cuota_justa_over": round(1 / max(po, 1e-6), 2), "P_under": round(1 - po, 4), "cuota_justa_under": round(1 / max(1 - po, 1e-6), 2)}
        if d:
            add_market_probs(ladder, col, float(d[1]))
        out.append({"jugador": p["_label"], "dk": dkd, "equipo": p["team"], "rol": p["role"], "mercado": unit[col], "media": round(float(x.mean()), 1), "p10_p90": [round(float(np.percentile(x, 10)), 1), round(float(np.percentile(x, 90)), 1)],
                    "juegos_en_bitacora": p["n_log"], "escalera": ladder})
    res = {"status": "OK", "juego": f"{away} @ {home}", "sim": {"margen_local_medio": round(float(M.mean()), 2), "total_medio": round(float(T.mean()), 1)}, "props": out,
           "excluidos_por_lesion": sorted(out_names), "qbs_simulador": sim.get("qbs"),
           "nota": "Usa las columnas MERCADO (parten de la linea real de DraftKings; probadas con 3,442 lineas 2026). Las columnas sim son referencia: no estan validadas contra lineas."}
    _C[(home, away, n_sim)] = res
    return res


if __name__ == "__main__":
    import json
    b = board("JAX", "PHI", 4000)
    print(b["juego"], b["sim"], len(b["props"])); print(json.dumps(b["props"][0], indent=0)[:800])
