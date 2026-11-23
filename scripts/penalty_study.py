#!/usr/bin/env python3
"""penalty_study.py: ¿hay equipos y arbitros que cometen/cobran mas castigos DE FORMA PERSISTENTE? Mide persistencia entre temporadas (correlacion de la tasa de un ano con la del siguiente) para
  * castigos OFENSIVOS por equipo (posteam == penalty_team) por jugada de scrimmage ofensiva
  * castigos DEFENSIVOS por equipo
  * castigos totales por juego segun el ARBITRO (schedules.referee)
Si la correlacion es claramente > 0 hay senal real y se estima el factor encogido (empirical Bayes) para el simulador. Salida: data/penalty_effects.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"
NV = Path("/tmp/kg/nflverse")


def load():
    fr = []
    for y in range(2018, 2027):
        f = NV / f"pbp_{y}.csv.gz"
        if not f.exists(): continue
        d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("game_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "penalty", "penalty_team", "penalty_yards", "pass", "rush", "home_team", "away_team"))
        fr.append(d[d.season_type == "REG"])
    return pd.concat(fr, ignore_index=True)


def main():
    d = load(); sch = pd.read_parquet(D.parent / "nfl-lesiones-modelo" / "data_cache" / "schedules.parquet", columns=["game_id", "season", "referee"]) if (D.parent / "nfl-lesiones-modelo" / "data_cache" / "schedules.parquet").exists() else None
    d["scr"] = ((d["pass"] == 1) | (d["rush"] == 1) | (d.play_type == "no_play")).astype(int)
    acc = d[(d.penalty == 1) & d.penalty_yards.notna() & (d.penalty_yards != 0) & d.penalty_team.notna()]
    # tasa por equipo-temporada
    off_pen = acc[acc.penalty_team == acc.posteam].groupby(["season", "penalty_team"]).size(); def_pen = acc[acc.penalty_team == acc.defteam].groupby(["season", "penalty_team"]).size()
    off_pl = d[d.scr == 1].groupby(["season", "posteam"]).size(); def_pl = d[d.scr == 1].groupby(["season", "defteam"]).size()
    R = pd.DataFrame({"off_rate": (off_pen / off_pl.rename_axis(["season", "penalty_team"])), "def_rate": (def_pen / def_pl.rename_axis(["season", "penalty_team"]))}).dropna().reset_index().rename(columns={"penalty_team": "team"})
    out = {"persistencia": {}}
    for kind in ("off_rate", "def_rate"):
        cs = []
        for y in range(2018, 2026):
            a = R[R.season == y].set_index("team")[kind]; b = R[R.season == y + 1].set_index("team")[kind]; j = pd.concat([a, b], axis=1, join="inner").dropna()
            if len(j) >= 25: cs.append(float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]))
        out["persistencia"][kind] = {"corr_ano_a_ano_media": round(float(np.mean(cs)), 3), "por_ano": [round(c, 2) for c in cs]}
    # factor encogido (empirical Bayes) sobre 2023-2026 (pesos recientes)
    for kind in ("off_rate", "def_rate"):
        T = R[R.season >= 2023].copy(); T["w"] = T.season.map({2023: 0.5, 2024: 0.75, 2025: 1.0, 2026: 1.0})
        g = T.groupby("team").apply(lambda x: np.average(x[kind], weights=x.w)); mu = float(T[kind].mean()); between = float(g.var()); within = float(T.groupby("season")[kind].var().mean())
        k = max(1 - (within / max(len(T) / T.team.nunique(), 1)) / max(between, 1e-12), 0.0)           # parte de la varianza entre equipos que es senal
        k = float(np.clip(np.mean([c for c in out["persistencia"][kind]["por_ano"]]), 0, 0.9))             # usa la persistencia observada como peso de senal (mas conservador)
        out[kind] = {"media_liga": round(mu, 5), "peso_senal": round(k, 2), "factor_por_equipo": {t: round(float(1 + k * (v / mu - 1)), 3) for t, v in g.items()}}
    # arbitros
    if sch is not None:
        gm = acc.groupby("game_id").size().rename("pen").reset_index().merge(sch, on="game_id"); gm = gm[gm.referee.notna()]
        cs = []
        for y in range(2019, 2026):
            a = gm[gm.season == y].groupby("referee").pen.mean(); b = gm[gm.season == y + 1].groupby("referee").pen.mean(); n = gm[gm.season == y].groupby("referee").size()
            j = pd.concat([a, b], axis=1, join="inner").dropna(); j = j[n.reindex(j.index) >= 8]
            if len(j) >= 8: cs.append(float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]))
        mu = float(gm.pen.mean()); rec = gm[gm.season >= 2024].groupby("referee").agg(juegos=("pen", "size"), tasa=("pen", "mean")); rec = rec[rec.juegos >= 5]
        kref = float(np.clip(np.mean(cs), 0, 0.8)) if cs else 0.0
        out["arbitros"] = {"corr_ano_a_ano_media": round(float(np.mean(cs)), 3) if cs else None, "por_ano": [round(c, 2) for c in cs], "castigos_por_juego_liga": round(mu, 2), "peso_senal": round(kref, 2),
                           "factor": {r: round(float(1 + kref * (v / mu - 1)), 3) for r, v in rec.tasa.items()}, "juegos_2024_26": {r: int(v) for r, v in rec.juegos.items()}}
    (D / "penalty_effects.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("PERSISTENCIA equipos:", json.dumps(out["persistencia"], ensure_ascii=False))
    for kind, lab in (("off_rate", "OFENSIVOS"), ("def_rate", "DEFENSIVOS")):
        f = out[kind]["factor_por_equipo"]; s = sorted(f.items(), key=lambda kv: -kv[1]); print(lab, "peso_senal", out[kind]["peso_senal"], "| mas castigados:", s[:5], "| menos:", s[-5:])
    if "arbitros" in out:
        a = out["arbitros"]; print("ARBITROS: corr", a["corr_ano_a_ano_media"], a["por_ano"], "peso", a["peso_senal"]); s = sorted(a["factor"].items(), key=lambda kv: -kv[1]); print("  mas flags:", s[:5], "| menos:", s[-5:])


if __name__ == "__main__":
    main()
