#!/usr/bin/env python3
"""contract_effect.py: ¿rinde distinto un jugador en el ultimo año de su contrato (motivacion personal)? Datos reales: nflverse player_stats + contratos de OverTheCap.

Por jugador y juego: yardas reales vs su propia linea base (EWMA de juegos previos, sin mirar el juego actual) y el guion esperado del equipo (linea de cierre).
Regresion por posicion con errores agrupados por jugador. Variables de contrato: ULTIMO AÑO, ULTIMO AÑO de contrato de novato, EXTENDIDO este año (recien firmo).
Salida: data/contract_effect.json con efecto en yardas, IC95 y p; solo se integra al simulador lo que sale significativo y estable entre periodos."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXTRA = Path.home() / ".cache" / "nflverse" / "extra"
SPECS = {"QB": ("passing_yards", 100.0), "RB": ("rushing_yards", 20.0), "WR": ("receiving_yards", 20.0), "TE": ("receiving_yards", 15.0)}
HL = 5.0


def contract_flags(history, season: int) -> dict:
    """flags of the contract in force in `season` (latest signed that covers it)"""
    best = None
    for c in (history if history is not None else []):
        ys, yrs = c.get("year_signed"), c.get("yrs")
        if ys is None or not yrs or not (int(ys) <= season <= int(ys) + int(yrs) - 1): continue
        if best is None or int(ys) > int(best["year_signed"]): best = c
    if best is None: return {"final": 0.0, "rookie_final": 0.0, "fresh": 0.0, "known": 0.0, "lapy": np.nan}
    final = float(int(best["year_signed"]) + int(best["yrs"]) - 1 == season)
    return {"final": final, "rookie_final": final * float(best.get("contract_type") == "Drafted"), "fresh": float(int(best["year_signed"]) == season), "known": 1.0, "lapy": float(np.log1p(best.get("apy") or 0.0))}


def ewma_before(v: np.ndarray, hl: float = HL) -> np.ndarray:
    out, num, den = np.full(len(v), np.nan), 0.0, 0.0
    for i, x in enumerate(v):
        out[i] = num / den if den >= 2.5 else np.nan          # at least ~3 prior games
        num, den = num * 0.5 ** (1 / hl) + x, den * 0.5 ** (1 / hl) + 1.0
    return out


def build() -> pd.DataFrame:
    ps = pd.read_parquet(EXTRA / "player_stats.parquet"); ps = ps[ps.season_type == "REG"]
    S = pd.read_parquet(EXTRA / "schedules.parquet")[["game_id", "home_team", "spread_line", "total_line"]]
    C = pd.read_parquet(EXTRA / "contracts.parquet").dropna(subset=["gsis_id"]); hist = {r.gsis_id: [dict(c) for c in (r.contract_history if r.contract_history is not None else [])] for r in C.itertuples()}
    dob = pd.to_datetime(C.set_index("gsis_id").date_of_birth, errors="coerce"); dob = dob[~dob.index.duplicated()]
    rows = []
    for pos, (stat, thr) in SPECS.items():
        d = ps[ps.position == pos].merge(S, on="game_id", how="left").dropna(subset=["spread_line", "total_line"]).sort_values(["player_id", "season", "week"]).copy()
        d["y"] = d[stat]; d["base"] = d.groupby("player_id").y.transform(lambda s: pd.Series(ewma_before(s.to_numpy(float)), index=s.index))
        sp = np.where(d.team == d.home_team, d.spread_line, -d.spread_line); d["pts"] = d.total_line / 2 + sp / 2
        d = d[d.base >= thr].copy(); d["pos"] = pos
        fl = [contract_flags(hist.get(p), s) for p, s in zip(d.player_id, d.season)]
        for k in ("final", "rookie_final", "fresh", "known", "lapy"): d[k] = [f[k] for f in fl]
        d["lapy"] = d.lapy.fillna(d.lapy.median())
        b = d.player_id.map(dob); d["age"] = (pd.to_datetime(d.season.astype(str) + "-09-01") - b).dt.days / 365.25      # age at the start of that season
        d["age"] = d.age.fillna(d.age.median()); d["age2"] = (d.age - 27.0) ** 2; d["age"] = d.age - 27.0
        rows.append(d[["player_id", "player_display_name", "season", "week", "pos", "y", "base", "pts", "age", "age2", "final", "rookie_final", "fresh", "known", "lapy"]])
    return pd.concat(rows)


def fit(d: pd.DataFrame, feats=("final", "rookie_final", "fresh"), controls=("base", "pts", "age", "age2")) -> dict:
    import statsmodels.api as sm
    X = sm.add_constant(d[[*controls, *feats]].astype(float)); r = sm.OLS(d.y.astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": d.player_id.astype("category").cat.codes})
    return {f: {"efecto_yds": round(float(r.params[f]), 2), "IC95": [round(float(r.conf_int().loc[f, 0]), 2), round(float(r.conf_int().loc[f, 1]), 2)], "p": round(float(r.pvalues[f]), 3), "n_con_flag": int((d[f] > 0).sum())} for f in feats} | {"n": int(len(r.resid)), "media_y": round(float(d.y.mean()), 1)}


STARTER_BASE = {"WR": 60.0, "RB": 50.0}          # the integrated factor is measured on starters only (depth players on 1-year deals are another population)
SEASON_NOW = 2026
P_MAX = 0.10


def ratio_effect(g: pd.DataFrame) -> dict:
    """effect of the final contract year on y/base (multiplicative) with controls: base, team script, age, log apy of the contract, rookie-deal final year"""
    import statsmodels.api as sm
    X = sm.add_constant(g[["base", "pts", "age", "age2", "lapy", "final", "rookie_final"]].astype(float))
    r = sm.OLS((g.y / g.base).astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": g.player_id.astype("category").cat.codes})
    return {"efecto": round(float(r.params["final"]), 4), "p": round(float(r.pvalues["final"]), 4), "n": int(len(g))}


def factor_for(pos: str, D: pd.DataFrame) -> dict:
    """1 + effect only if significant (p < .10) with the same sign in 2022-24 and in 2025-26; otherwise 1.0 (no adjustment)"""
    g = D[(D.pos == pos) & (D.base >= STARTER_BASE[pos])]
    allr, a, b = ratio_effect(g), ratio_effect(g[g.season <= 2024]), ratio_effect(g[g.season >= 2025])
    ok = allr["p"] < P_MAX and a["p"] < P_MAX and b["p"] < P_MAX and np.sign(a["efecto"]) == np.sign(b["efecto"]) == np.sign(allr["efecto"])
    return {"factor": round(1.0 + allr["efecto"], 3) if ok else 1.0, "todo": allr, "2022-2024": a, "2025-2026": b, "aplica": bool(ok)}


def write_flags(D: pd.DataFrame) -> dict:
    """data/contract_flags.json: starters-position (WR/RB) players whose CURRENT contract ends this season (not a rookie deal), keyed by team code + 'sig' (first initial + surname, as nfl_slate_props)"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nfl_slate_props import sig
    from nfl_sim_service import TEAMS
    nick = {v[1]: k for k, v in TEAMS.items()}
    cont = pd.read_parquet(EXTRA / "contracts.parquet"); cont = cont[cont.is_active & cont.position.isin(["WR", "RB"])]
    players = []
    for r in cont.itertuples():
        f = contract_flags(r.contract_history, SEASON_NOW); code = nick.get(r.team)
        if code and f["final"] and not f["rookie_final"]: players.append({"team": code, "sig": sig(r.player), "pos": r.position, "player": r.player})
    out = {"season": SEASON_NOW, "factors": {pos: factor_for(pos, D) for pos in ("WR", "RB")}, "players": players}
    (ROOT / "data" / "contract_flags.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("factores:", {k: (v["factor"], v["aplica"]) for k, v in out["factors"].items()}, "| jugadores con ultimo año 2026:", len(players))
    return out


if __name__ == "__main__":
    D = build(); print(f"{len(D)} jugador-juegos, {int(D.known.sum())} con contrato conocido; ultimo año: {int(D.final.sum())}")
    D = D[D.known == 1]; res = {}
    for pos, g in D.groupby("pos"):
        res[pos] = {"todo": fit(g), "2022-2024": fit(g[g.season <= 2024]), "2025-2026": fit(g[g.season >= 2025]), "sin_control_edad": fit(g, controls=("base", "pts"))}
        for per, r in res[pos].items():
            f = r["final"]; print(f"{pos} {per:10s} n={r['n']:5d} ULTIMO AÑO {f['efecto_yds']:+6.2f} yds IC95 {f['IC95']} p={f['p']} (n_flag {f['n_con_flag']}) | novato-ultimo {r['rookie_final']['efecto_yds']:+.2f} p={r['rookie_final']['p']} | extendido {r['fresh']['efecto_yds']:+.2f} p={r['fresh']['p']}")
    (ROOT / "data" / "contract_effect.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_flags(D)
