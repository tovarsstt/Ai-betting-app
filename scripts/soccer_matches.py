#!/usr/bin/env python3
"""soccer_matches.py — partidos de futbol de hoy/manana (ligas grandes, UCL/Europa, MLS, Liga MX, Sudamericana...) con las cuotas 1X2 y de total de DraftKings via ESPN (gratis),
en decimal. Alimenta Soccer Lab (elige el partido y se llenan las cuotas)."""
from __future__ import annotations
import datetime as dt, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import prop_snapshots as ps

LEAGUES = {"eng.1": "Premier League", "eng.2": "Championship", "esp.1": "La Liga", "ita.1": "Serie A", "ger.1": "Bundesliga", "fra.1": "Ligue 1", "ned.1": "Eredivisie", "por.1": "Primeira Liga",
           "usa.1": "MLS", "mex.1": "Liga MX", "uefa.champions": "Champions League", "uefa.europa": "Europa League", "uefa.europa.conf": "Conference League", "conmebol.libertadores": "Libertadores",
           "conmebol.sudamericana": "Sudamericana", "fifa.friendly": "Amistosos", "uefa.nations": "UEFA Nations League", "concacaf.nations.league": "CONCACAF NL"}
_C: dict = {}


def am2dec(s):
    try:
        v = float(str(s).replace("+", ""))
    except Exception:
        return None
    return round(1 + v / 100, 3) if v > 0 else round(1 + 100 / abs(v), 3)


def matches(days: int = 2, ttl: int = 600) -> dict:
    hit = _C.get(days)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    out = []
    for lg, name in LEAGUES.items():
        for off in range(days):
            day = (dt.date.today() + dt.timedelta(days=off)).strftime("%Y%m%d")
            j = ps._get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard?dates={day}")
            for e in (j or {}).get("events", []):
                if e["status"]["type"]["state"] != "pre":
                    continue
                c = e["competitions"][0]; o = (c.get("odds") or [None])[0]
                if not o:
                    continue
                h = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]["displayName"]; a = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]["displayName"]
                ml = o.get("moneyline") or {}
                g = lambda k: ((ml.get(k) or {}).get("close") or {}).get("odds") or ((ml.get(k) or {}).get("open") or {}).get("odds")
                ho, ao, do = g("home"), g("away"), g("draw")
                if ho is None or ao is None or do is None:
                    continue
                tot = o.get("total") or {}
                ov, un = ((tot.get("over") or {}).get("close") or {}), ((tot.get("under") or {}).get("close") or {})
                line = None
                try:
                    line = float(str(ov.get("line", "")).lstrip("o"))
                except Exception:
                    pass
                out.append({"liga": name, "home": h, "away": a, "kickoff": e["date"], "odds_home": am2dec(ho), "odds_draw": am2dec(do), "odds_away": am2dec(ao),
                            "ou_line": line, "over": am2dec(ov.get("odds")), "under": am2dec(un.get("odds")), "libro": (o.get("provider") or {}).get("name")})
    out.sort(key=lambda x: x["kickoff"])
    res = {"generado": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(out), "partidos": out}
    _C[days] = (time.time(), res)
    return res


if __name__ == "__main__":
    m = matches(); print(m["n"]); print(m["partidos"][:2])
