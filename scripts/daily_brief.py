#!/usr/bin/env python3
"""
daily_brief.py — parte del dia (NFL + college): por juego pendiente de hoy/manana, linea de APERTURA vs ACTUAL (ESPN core odds), movimiento, total, y para NFL la brecha entre
el simulador drive por drive y el mercado (donde el modelo "ve" otra cosa: tomarlo como motivo para revisar lesiones/QB, no como senal). Escribe data/daily_brief.json.
Uso: python3 scripts/daily_brief.py [--sim]
"""
from __future__ import annotations
import datetime as dt, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
SP = {"nfl": ("football/nfl", ""), "cfb": ("football/college-football", "groups=80&")}


def _get(u):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=25))
    except Exception:
        return None


def open_close(path: str, eid: str):
    j = _get(f"https://sports.core.api.espn.com/v2/sports/{path.replace('/', '/leagues/', 1)}/events/{eid}/competitions/{eid}/odds")
    if not j or not j.get("items"):
        return None
    it = sorted(j["items"], key=lambda x: {"58": 0, "100": 1, "41": 2}.get(str(x.get("provider", {}).get("id")), 9))[0]
    try:
        h = it["homeTeamOdds"]
        f = lambda k: float(str(h[k]["pointSpread"]["american"]).replace("+", ""))
        cur = "current" if "current" in h else "close"
        return {"open": f("open"), "close": f(cur), "total": it.get("overUnder")}
    except Exception:
        return None


def brief(days: int = 2, with_sim: bool = False) -> dict:
    rows = []
    for sport, (path, xp) in SP.items():
        for off in range(days):
            day = (dt.date.today() + dt.timedelta(days=off)).strftime("%Y%m%d")
            j = _get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?{xp}limit=300&dates={day}")
            for e in (j or {}).get("events", []):
                if e["status"]["type"]["state"] != "pre":
                    continue
                c = e["competitions"][0]
                h = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]; a = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]
                rows.append({"sport": sport, "id": e["id"], "kickoff": e["date"], "home": h["abbreviation"] if sport == "nfl" else h["displayName"], "away": a["abbreviation"] if sport == "nfl" else a["displayName"], "path": path})
    with ThreadPoolExecutor(8) as ex:
        oc = list(ex.map(lambda r: open_close(r["path"], r["id"]), rows))
    out = []
    for r, o in zip(rows, oc):
        if not o:
            continue
        mv = o["close"] - o["open"]                                   # home spread (negativo = local favorito); movimiento negativo = el local se volvio mas favorito
        out.append({"sport": r["sport"], "juego": f"{r['away']} @ {r['home']}", "kickoff": r["kickoff"], "apertura_local": o["open"], "actual_local": o["close"], "movimiento": round(mv, 1), "total": o["total"]})
    out.sort(key=lambda x: -abs(x["movimiento"]))
    res = {"generado": dt.datetime.now().isoformat(timespec="seconds"), "n": len(out), "juegos": out, "mayores_movimientos": out[:10]}
    if with_sim:
        try:
            sys.path.insert(0, str(Path(__file__).parent))
            import nfl_board as nb
            B = nb.board(True, 1500)
            gap = []
            for g in B["juegos"]:
                if g.get("sim"):
                    gap.append({"juego": g["juego"], "mercado_local": g["mercado_local"], "sim_margen_local": g["sim"]["margen_medio_local"], "brecha_pts": round(g["sim"]["margen_medio_local"] + g["mercado_local"], 1), "qbs": g["sim"]["qbs"]})
            gap.sort(key=lambda x: -abs(x["brecha_pts"]))
            res["nfl_simulador_vs_mercado"] = gap
        except Exception as e:
            res["nfl_simulador_vs_mercado"] = {"error": repr(e)[:150]}
    (ROOT / "data" / "daily_brief.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    b = brief(2, "--sim" in sys.argv)
    print(b["n"], "juegos;", "mayores movimientos:")
    for g in b["mayores_movimientos"][:8]:
        print(f"  {g['sport']} {g['juego']:45s} {g['apertura_local']:+.1f} -> {g['actual_local']:+.1f} (mov {g['movimiento']:+.1f})")
