#!/usr/bin/env python3
"""slate_learn.py: aprende de un dia de NFL. Baja el play by play de ESPN de TODOS los juegos del dia (data/pbp_espn_<fecha>.jsonl), y compara contra lo que el motor esperaba:
  * por juego: marcador real vs margen/total del simulador y vs la linea de mercado (cierre guardado en line_snapshots.jsonl)
  * por serie: resultados reales (TD, FG, punt, perdida, 4a fallida...) vs las tasas de series que el simulador da para cada equipo (z binomial agregado)
  * ritmo: jugadas, % de pase, penales, perdidas de balon
Con 14 juegos NO se re-ajusta ningun parametro (ruido); se reportan sesgos y se marca lo que merece revision. Uso: python3 scripts/slate_learn.py 2026-10-11"""
from __future__ import annotations
import json, sys, urllib.request
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns

D = Path(__file__).resolve().parent.parent / "data"
J = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=40))
CAT = {"TD": "TD", "FG": "FG", "PUNT": "PUNT", "INT": "TURNOVER", "FUMBLE": "TURNOVER", "DOWNS": "DOWNS", "MISSED FG": "MISSED_FG", "FUMBLE TD": "DEF_TD", "INT TD": "DEF_TD", "SF": "SAFETY", "END OF HALF": "END_OF_HALF", "END OF GAME": "END_OF_GAME"}


def fetch_day(day: str) -> list[dict]:
    sb = J(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={day.replace('-', '')}")
    games = []
    for e in sb["events"]:
        c = e["competitions"][0]
        h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
        games.append({"id": e["id"], "home": ns.team_code(h["team"]["abbreviation"]) or h["team"]["abbreviation"], "away": ns.team_code(a["team"]["abbreviation"]) or a["team"]["abbreviation"],
                      "hs": int(h["score"] or 0), "as": int(a["score"] or 0), "state": e["status"]["type"]["state"], "ot": "OT" in e["status"]["type"]["detail"], "kickoff": e["date"]})
    return games


def closing_lines() -> dict:
    out = {}
    for base in (D, D.parent.parent.parent / "data"):
        f = base / "line_snapshots.jsonl"
        if not f.exists(): continue
        for l in f.open():
            try: r = json.loads(l)
            except Exception: continue
            if r.get("sport") == "nfl" and r.get("spread") is not None and r["ts"][:16] <= r["kickoff"][:16].replace("Z", "") + "Z"[:0]:
                out[r["event"]] = {"spread": r["spread"], "total": r.get("total")}
    return out


def drives_of(game: dict) -> tuple[list[dict], list[dict]]:
    s = J(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={game['id']}")
    drs, plays = [], []
    for k, d in enumerate(s.get("drives", {}).get("previous", [])):
        t = ns.team_code(d["team"]["abbreviation"]) or d["team"]["abbreviation"]
        drs.append({"game": game["id"], "n": k, "team": t, "result": d.get("result"), "plays": d.get("offensivePlays", 0), "yards": d.get("yards", 0), "score": bool(d.get("isScore"))})
        for p in d.get("plays", []):
            plays.append({"game": game["id"], "drive": k, "team": t, "period": (p.get("period") or {}).get("number"), "clock": (p.get("clock") or {}).get("displayValue"), "type": (p.get("type") or {}).get("text"),
                          "text": (p.get("text") or "")[:200], "yds": p.get("statYardage"), "score": bool(p.get("scoringPlay")), "turnover": bool(p.get("isTurnover")), "penalty": bool(p.get("isPenalty")),
                          "down": (p.get("start") or {}).get("down"), "dist": (p.get("start") or {}).get("distance"), "yl": (p.get("start") or {}).get("yardLine"), "home_score": p.get("homeScore"), "away_score": p.get("awayScore")})
    return drs, plays


def main(day: str, n_sim: int = 2500):
    games = [g for g in fetch_day(day) if g["state"] == "post"]
    lines = closing_lines()
    allplays, rows, drive_obs = [], [], defaultdict(Counter)
    exp_rate = defaultdict(lambda: defaultdict(float)); n_dr = Counter()
    for g in games:
        drs, plays = drives_of(g); allplays += plays
        sim = ns.simulate_matchup(g["home"], g["away"], n=n_sim)
        if sim.get("status") != "OK": print("sim fallo", g, sim.get("error")); continue
        ln = lines.get(g["id"], {})
        res = {"juego": f"{g['away']} @ {g['home']}", "ot": g["ot"], "marcador": f"{g['as']}-{g['hs']}", "margen_real": g["hs"] - g["as"], "total_real": g["hs"] + g["as"],
               "margen_sim": sim["margin_home_minus_away"]["mean"], "total_sim": sim["total"]["mean"], "p_local_sim": sim["p_home_win"],
               "spread_mercado": ln.get("spread"), "total_mercado": ln.get("total")}
        rows.append(res)
        for side, tm in (("home", g["home"]), ("away", g["away"])):
            mine = [d for d in drs if d["team"] == tm and d["result"] not in (None, "END OF HALF", "END OF GAME")]
            for d in mine:
                drive_obs[tm][CAT.get(d["result"], d["result"])] += 1
            n_dr[tm] += len(mine)
            for cat, rate in sim["drive_outcomes"][side].items():
                if cat not in ("END_OF_HALF", "END_OF_GAME"):
                    exp_rate[tm][cat] += rate * len(mine)
    with (D / f"pbp_espn_{day}.jsonl").open("w") as f:
        for p in allplays: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    # agregados
    obs, exp = Counter(), Counter()
    for tm in drive_obs:
        for c, v in drive_obs[tm].items(): obs[c] += v
        for c, v in exp_rate[tm].items(): exp[c] += v
    N = sum(n_dr.values()); report = {"dia": day, "n_juegos": len(rows), "n_series": N, "juegos": rows, "series_real_vs_sim": {}}
    for c in sorted(set(obs) | set(exp)):
        o, e = obs[c], exp[c]; sd = sqrt(max(e * (1 - e / max(N, 1)), 1e-9)); report["series_real_vs_sim"][c] = {"real": o, "sim": round(e, 1), "z": round((o - e) / sd, 2)}
    m = np.array([[r["margen_real"], r["margen_sim"], -(r["spread_mercado"]) if r["spread_mercado"] is not None else np.nan, r["total_real"], r["total_sim"], r["total_mercado"] if r["total_mercado"] is not None else np.nan] for r in rows], float)
    ok = ~np.isnan(m[:, 2])
    report["resumen"] = {"MAE_margen_sim": round(float(np.mean(np.abs(m[:, 0] - m[:, 1]))), 2), "MAE_margen_mercado": round(float(np.mean(np.abs(m[ok, 0] - m[ok, 2]))), 2) if ok.any() else None,
                         "MAE_total_sim": round(float(np.mean(np.abs(m[:, 3] - m[:, 4]))), 2), "MAE_total_mercado": round(float(np.nanmean(np.abs(m[:, 3] - m[:, 5]))), 2),
                         "sesgo_total_sim": round(float(np.mean(m[:, 4] - m[:, 3])), 2), "sesgo_total_mercado": round(float(np.nanmean(m[:, 5] - m[:, 3])), 2), "total_real_medio": round(float(m[:, 3].mean()), 1), "total_sim_medio": round(float(m[:, 4].mean()), 1)}
    ptype = Counter(p["type"] for p in allplays); report["jugadas"] = {"total": len(allplays), "pase": ptype["Pass Reception"] + ptype["Pass Incompletion"] + ptype["Passing Touchdown"] + ptype["Sack"], "carrera": ptype["Rush"] + ptype["Rushing Touchdown"],
                                                                     "penales": sum(p["penalty"] for p in allplays), "perdidas": sum(p["turnover"] for p in allplays)}
    (D / f"slate_learning_{day}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False)); print(json.dumps({k: report[k] for k in ("n_juegos", "n_series", "resumen", "series_real_vs_sim", "jugadas")}, indent=1, ensure_ascii=False))
    for r in rows: print(r)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-10-11")
