#!/usr/bin/env python3
"""prop_ledger.py: guarda las predicciones de props ANTES del juego y las califica contra el resultado real (la unica forma honesta de calibrar los props).

  python3 scripts/prop_ledger.py save  [--dir SLATE_DIR]            -> data/prop_ledger/YYYYMMDD.json (media, p10, mediana, p90 por jugador y P(ATD))
  python3 scripts/prop_ledger.py grade YYYYMMDD [--pbp FILE.csv.gz] -> compara con el pbp de nflverse (que sale la manana siguiente) y escribe data/prop_ledger/YYYYMMDD_grade.json

Calificacion sin sesgo de seleccion: los jugadores se eligen por la media SIMULADA (no por lo que hicieron), y se compara media simulada vs real, cobertura p10-p90 y Brier de ATD.
Nombres: mismas siglas del pbp ('J.Goff'), asi que el cruce no depende de adivinar nombres."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "data" / "prop_ledger"
PBP = Path("/tmp/kg/nflverse/pbp_2026.csv.gz")
STATS = ("passY", "rushY", "recY")
MIN_SIM = {"passY": 100.0, "rushY": 30.0, "recY": 30.0}      # only players with real volume in the sim enter the verdict


def snapshot(allp: dict) -> dict:
    """slate_props.pkl dict -> compact records {game: {TEAM|name stat: [mean,p10,med,p90]} , ATD: {TEAM|name: p}}"""
    out = {}
    for game, v in allp.items():
        g = {}
        for k, a in v["P"].items():
            if "|" not in k or "Others" in k:
                continue
            stat = k.rsplit(" ", 1)[-1]
            if stat in STATS:
                a = np.asarray(a, float)
                g[k] = [round(float(a.mean()), 1), round(float(np.percentile(a, 10)), 1), round(float(np.median(a)), 1), round(float(np.percentile(a, 90)), 1)]
            elif stat == "ATD":
                g[k] = round(float(np.asarray(a, float).mean()), 4)
        out[game] = g
        out[game]["_contract_final"] = sorted({f"{tm}|{n}" for tm, m in v.get("meta", {}).items() for n in m.get("contract_final", [])})   # flagged players: lets grade() test the contract-year effect on real results
    return out


def game_records(summary: list, final: dict) -> dict:
    """prediccion por juego ANTES del kickoff: sim cruda (sin mercado), sim anclada, linea DK y contexto, para calificar juegos completos al dia siguiente"""
    S = {f"{r['away']}@{r['home']}": r for r in summary}; out = {}
    for k, o in final.items():
        r = S[k]; ln = o.get("line") or {}
        out[k] = {"p_home_sim": round(r["p_home"], 4), "p_home_mkt": round(o["p_home"], 4), "mean_home_sim": round(r["mean_home"], 2), "mean_away_sim": round(r["mean_away"], 2), "total_sim": round(r["mean_total"], 2),
                  "score_anch": [round(o["score"][0], 2), round(o["score"][1], 2)], "spread": ln.get("spread"), "total_line": ln.get("total"), "cover_home": o.get("cover"), "over": o.get("over"),
                  "qb": [r["qb_away"], r["qb_home"]], "inactives_posted": r.get("inactives_posted"), "weather": r.get("weather"), "elo": r.get("elo")}
    return out


def team_stats(d: pd.DataFrame) -> dict:
    """{team: {...}} de un dia de pbp: ritmo, EPA, yardas, perdidas, sacks, jugadas explosivas y TDs no ofensivos (para explicar por que fallo o acerto el guion)"""
    o = d[d.posteam.notna() & ((d["pass"] == 1) | (d.rush == 1))]; res = {}
    for t, x in o.groupby("posteam"):
        res[t] = {"jugadas": int(len(x)), "epa_jugada": round(float(x.epa.mean()), 3), "epa_pase": round(float(x[x["pass"] == 1].epa.mean()), 3), "epa_carrera": round(float(x[x.rush == 1].epa.mean()), 3),
                  "yardas": int(x.yards_gained.sum()), "perdidas": int(x.interception.sum() + x.fumble_lost.sum()), "sacks_sufridos": int(x.sack.sum()), "explosivas_20": int((x.yards_gained >= 20).sum())}
    td = d[(d.touchdown == 1) & d.td_team.notna() & d.posteam.notna() & (d.td_team != d.posteam)]
    for t, n in td.groupby("td_team").size().items():
        res.setdefault(t, {})["tds_no_ofensivos"] = int(n)
    return res


def grade_games(ledger: dict, d: pd.DataFrame) -> dict:
    """compara cada juego del ledger con el resultado real: ganador, margen, total, cover y over; sim cruda vs mercado"""
    ts = team_stats(d); rows = []
    fin = d.groupby("game_id").agg(home=("home_team", "first"), away=("away_team", "first"), hs=("total_home_score", "max"), as_=("total_away_score", "max"))
    for r in fin.itertuples():
        g = ledger.get("juegos", {}).get(f"{r.away}@{r.home}")
        if g is None: continue
        m, t = float(r.hs - r.as_), float(r.hs + r.as_); w = 1.0 if m > 0 else 0.5 if m == 0 else 0.0
        row = {"juego": f"{r.away}@{r.home}", "real": [int(r.as_), int(r.hs)], "margen_real": m, "total_real": t, "p_home_sim": g["p_home_sim"], "p_home_mkt": g["p_home_mkt"], "home_gano": w,
               "margen_sim": round(g["mean_home_sim"] - g["mean_away_sim"], 2), "total_sim": g["total_sim"], "total_mkt": g["total_line"], "spread_mkt": g["spread"],
               "cubre_home": None if g["spread"] is None else float(m + g["spread"] > 0), "over_real": None if g["total_line"] is None else float(t > g["total_line"]),
               "stats": {r.home: ts.get(r.home), r.away: ts.get(r.away)}}
        rows.append(row)
    if not rows: return {"fecha": ledger["fecha"], "juegos": [], "resumen": {}}
    ll = lambda p, y: -(y * np.log(min(max(p, 1e-4), 1 - 1e-4)) + (1 - y) * np.log(1 - min(max(p, 1e-4), 1 - 1e-4)))
    a = lambda f: float(np.mean([f(x) for x in rows]))
    res = {"n": len(rows), "logloss_sim": round(a(lambda x: ll(x["p_home_sim"], x["home_gano"])), 4), "logloss_mkt": round(a(lambda x: ll(x["p_home_mkt"], x["home_gano"])), 4),
           "aciertos_sim": round(a(lambda x: float((x["p_home_sim"] > .5) == (x["home_gano"] == 1))), 3), "aciertos_mkt": round(a(lambda x: float((x["p_home_mkt"] > .5) == (x["home_gano"] == 1))), 3),
           "mae_margen_sim": round(a(lambda x: abs(x["margen_real"] - x["margen_sim"])), 2), "mae_margen_mkt": round(a(lambda x: abs(x["margen_real"] + (x["spread_mkt"] or 0))), 2),
           "mae_total_sim": round(a(lambda x: abs(x["total_real"] - x["total_sim"])), 2), "mae_total_mkt": round(a(lambda x: abs(x["total_real"] - (x["total_mkt"] or x["total_sim"]))), 2),
           "sesgo_total_sim": round(a(lambda x: x["total_sim"] - x["total_real"]), 2), "sesgo_total_mkt": round(a(lambda x: (x["total_mkt"] or x["total_sim"]) - x["total_real"]), 2)}
    return {"fecha": ledger["fecha"], "resumen": res, "juegos": rows}


def actuals(pbp: pd.DataFrame, date: str) -> dict:
    """{(team, 'J.Goff'): {'passY','rushY','recY','td'}} for games on `date` (YYYY-MM-DD, nflverse game_date); two-point tries excluded"""
    d = pbp[(pbp.game_date == date) & (pbp.two_point_attempt != 1) & pbp.posteam.notna()]
    res: dict = {}

    def add(team, name, stat, val):
        if isinstance(name, str):
            res.setdefault((team, name), {"passY": 0.0, "rushY": 0.0, "recY": 0.0, "td": 0.0})[stat] += float(val)
    for r in d[d.complete_pass == 1].itertuples():
        add(r.posteam, r.passer_player_name, "passY", r.yards_gained); add(r.posteam, r.receiver_player_name, "recY", r.yards_gained)
    for r in d[(d.rush_attempt == 1) & (d.sack != 1)].itertuples():
        add(r.posteam, r.rusher_player_name, "rushY", r.yards_gained)
    for r in d[d.pass_touchdown == 1].itertuples():
        add(r.posteam, r.receiver_player_name, "td", 1)
    for r in d[d.rush_touchdown == 1].itertuples():
        add(r.posteam, r.rusher_player_name, "td", 1)
    return res


def grade(ledger: dict, act: dict) -> dict:
    rows = {s: [] for s in STATS}; atd = []
    for game, g in ledger["games"].items():
        for k, v in g.items():
            if k.startswith("_"): continue
            team, rest = k.split("|", 1); name, stat = rest.rsplit(" ", 1)
            a = act.get((team, name), {})
            if stat == "ATD":
                atd.append((v, 1.0 if a.get("td", 0) >= 1 else 0.0))
            elif v[0] >= MIN_SIM[stat]:
                rows[stat].append((v[0], v[1], v[3], a.get(stat, 0.0)))
    out = {"fecha": ledger["fecha"], "stats": {}}
    for s, r in rows.items():
        if not r: continue
        x = np.array(r)
        out["stats"][s] = {"n": len(x), "sim_media": round(float(x[:, 0].mean()), 1), "real_media": round(float(x[:, 3].mean()), 1), "ratio": round(float(x[:, 0].mean() / max(x[:, 3].mean(), 1e-9)), 3),
                           "cobertura_p10_p90": round(float(((x[:, 3] >= x[:, 1]) & (x[:, 3] <= x[:, 2])).mean()), 3)}
    if atd:
        p, y = np.array(atd).T
        out["stats"]["ATD"] = {"n": len(p), "p_media": round(float(p.mean()), 4), "tasa_real": round(float(y.mean()), 4), "brier": round(float(((p - y) ** 2).mean()), 4), "brier_base": round(float(((y.mean() - y) ** 2).mean()), 4)}
    return out


def _date_et(iso: str) -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save"); s.add_argument("--dir", default=None)
    g = sub.add_parser("grade"); g.add_argument("date"); g.add_argument("--pbp", default=str(PBP))
    a = ap.parse_args(argv)
    if a.cmd == "save":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from nfl_slate_props import latest_slate_dir
        sd = Path(a.dir or latest_slate_dir())
        summ = json.loads((sd / "slate_summary.json").read_text()); allp = pickle.load(open(sd / "slate_props.pkl", "rb"))
        date = _date_et(summ[0]["date"]); LEDGER.mkdir(parents=True, exist_ok=True)
        f = LEDGER / f"{date.replace('-', '')}.json"
        fin = pickle.load(open(sd / "slate_final.pkl", "rb")) if (sd / "slate_final.pkl").exists() else {}
        f.write_text(json.dumps({"fecha": date, "guardado": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "games": snapshot(allp), "juegos": game_records(summ, fin)}, separators=(",", ":"), default=str))
        print(f"guardado {f} ({len(allp)} juegos)")
    else:
        date = f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:]}"
        led = json.loads((LEDGER / f"{a.date}.json").read_text())
        pbp = pd.read_csv(a.pbp, usecols=["game_date", "posteam", "two_point_attempt", "complete_pass", "pass_touchdown", "rush_touchdown", "rush_attempt", "sack", "yards_gained",
                                          "passer_player_name", "receiver_player_name", "rusher_player_name"], low_memory=False)
        gp = pd.read_csv(a.pbp, usecols=["game_id", "game_date", "home_team", "away_team", "total_home_score", "total_away_score", "posteam", "td_team", "touchdown", "pass", "rush", "epa", "yards_gained", "interception", "fumble_lost", "sack"], low_memory=False)
        if not (pbp.game_date == date).any(): raise SystemExit(f"el pbp todavia no tiene juegos del {date} (nflverse publica a la manana siguiente)")
        res = grade(led, actuals(pbp, date)); res["juegos"] = grade_games(led, gp[gp.game_date == date]); (LEDGER / f"{a.date}_grade.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
