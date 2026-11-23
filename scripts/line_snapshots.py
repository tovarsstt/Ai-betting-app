#!/usr/bin/env python3
"""
line_snapshots.py — recolector de lineas con marca de tiempo (workaround a "nflverse no trae apertura" y a los datasets sin hora de cierre).
Cada corrida guarda en data/line_snapshots.jsonl una foto de TODAS las lineas visibles en ESPN (spread, total, moneyline) para NFL, CFB, NBA, WNBA, MLB y NHL
de hoy y los proximos 3 dias. Con corridas cada 3 horas se reconstruye apertura -> cierre propio y el CLV real de tus apuestas.
Sin API de pago, sin cuota. Uso: python3 scripts/line_snapshots.py   |   python3 scripts/line_snapshots.py --summary
"""
from __future__ import annotations
import datetime as dt, json, sys, urllib.request
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "line_snapshots.jsonl"
SPORTS = {"nfl": "football/nfl", "cfb": "football/college-football", "nba": "basketball/nba", "wnba": "basketball/wnba", "mlb": "baseball/mlb", "nhl": "hockey/nhl"}


def _get(url):
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(url), timeout=25))
    except Exception:
        return None


def snapshot(now=None) -> int:
    now = now or dt.datetime.now(dt.timezone.utc)
    rows = []
    for key, path in SPORTS.items():
        for off in range(0, 4):
            day = (now + dt.timedelta(days=off)).strftime("%Y%m%d")
            extra = "&groups=80&limit=300" if key == "cfb" else "&limit=300"
            j = _get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={day}{extra}")
            for e in (j or {}).get("events", []):
                if e["status"]["type"]["state"] != "pre":
                    continue
                c = e["competitions"][0]
                o = (c.get("odds") or [{}])[0]
                if not o:
                    continue
                h = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]["abbreviation"]
                a = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]["abbreviation"]
                ml = (o.get("moneyline") or {})
                rows.append({"ts": now.isoformat(timespec="seconds"), "sport": key, "event": e["id"], "kickoff": e["date"], "home": h, "away": a, "details": o.get("details"),
                             "spread": o.get("spread"), "total": o.get("overUnder"), "provider": (o.get("provider") or {}).get("name"),
                             "ml_home_close": ((ml.get("home") or {}).get("close") or {}).get("odds"), "ml_away_close": ((ml.get("away") or {}).get("close") or {}).get("odds"),
                             "ml_home_open": ((ml.get("home") or {}).get("open") or {}).get("odds"), "ml_away_open": ((ml.get("away") or {}).get("open") or {}).get("odds")})
    try:                                                           # futbol: 1X2 + total de DraftKings (ESPN) con hora
        sys.path.insert(0, str(Path(__file__).parent))
        import soccer_matches as sm_
        sm_._C.clear()
        for m in sm_.matches(2)["partidos"]:
            rows.append({"ts": now.isoformat(timespec="seconds"), "sport": "soccer", "event": f"{m['home']}|{m['away']}|{m['kickoff']}", "kickoff": m["kickoff"], "home": m["home"], "away": m["away"],
                         "details": m["liga"], "ml_home_close": m["odds_home"], "ml_draw_close": m["odds_draw"], "ml_away_close": m["odds_away"], "total": m["ou_line"], "provider": m["libro"],
                         "over": m["over"], "under": m["under"]})
    except Exception:
        pass
    with OUT.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def summary():
    if not OUT.exists():
        print("sin datos"); return
    import pandas as pd
    d = pd.read_json(OUT, lines=True)
    print(f"{len(d)} filas, {d.ts.nunique()} corridas, {d.event.nunique()} eventos")
    mv = d.groupby(["sport", "event"]).agg(n=("ts", "size"), s0=("spread", "first"), s1=("spread", "last"), t0=("total", "first"), t1=("total", "last"))
    mv = mv[mv.n > 1]; mv["d_spread"] = (mv.s1 - mv.s0).abs(); mv["d_total"] = (mv.t1 - mv.t0).abs()
    print(mv.groupby("sport")[["d_spread", "d_total"]].mean().round(2))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        print(snapshot(), "lineas guardadas")
