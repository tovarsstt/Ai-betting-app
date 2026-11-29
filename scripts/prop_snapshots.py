#!/usr/bin/env python3
"""
prop_snapshots.py — LINEAS REALES de props NFL (DraftKings via ESPN core API, gratis): apertura y actual de ~25 jugadores por mercado y partido.
  * snapshot()  : guarda en data/prop_lines.jsonl (con hora). Corre cada 3 h (LaunchAgent). Es la base para validar mi regresion de props contra el cierre REAL
                  (nflverse no trae lineas historicas de props): despues de cada jornada se compara (mi media - linea) contra el resultado.
  * dk_props(event_id): lineas actuales para un partido (usado por Props Lab).
"""
from __future__ import annotations
import datetime as dt, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import linemate as lmt  # noqa: E402
OUT = ROOT / "data" / "prop_lines.jsonl"
NAMES = ROOT / "data" / "athlete_names.json"
TYPE_COL = {"Total Passing Yards": "passing_yards", "Total Rushing Yards": "rushing_yards", "Total Receiving Yards": "receiving_yards", "Total Receptions": "receptions",
            "Total Carries": "carries", "Total Pass Completions": "completions", "Total Passing Attempts": "attempts", "Total Passing Touchdowns": "passing_tds",
            "Total Passing Interceptions": "interceptions", "Total Sacks": "sacks", "Longest Reception": "long_rec", "Longest Rush": "long_rush"}


def _get(u, tries=2):
    u = u.replace("http://", "https://")
    for _ in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=25))
        except Exception:
            time.sleep(1)
    return None


def norm(s): return re.sub(r"[^a-z]", "", str(s).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", ""))


def _names() -> dict:
    try:
        return json.loads(NAMES.read_text())
    except Exception:
        return {}


LEAGUES = {"nfl": "football/leagues/nfl", "nba": "basketball/leagues/nba", "mlb": "baseball/leagues/mlb", "nhl": "hockey/leagues/nhl", "cfb": "football/leagues/college-football"}
SB = {"nfl": "football/nfl", "nba": "basketball/nba", "mlb": "baseball/mlb", "nhl": "hockey/nhl", "cfb": "football/college-football"}


def prop_items(event_id: str, league: str = "nfl") -> list[dict]:
    base = f"https://sports.core.api.espn.com/v2/sports/{LEAGUES[league]}/events/{event_id}/competitions/{event_id}/odds/100/propBets?lang=en&region=us&limit=300"
    items, page = [], 1
    while True:
        r = _get(base + f"&page={page}")
        if not r:
            break
        items += r.get("items", [])
        if page >= r.get("pageCount", 1):
            break
        page += 1
    return items


def dk_props(event_id: str) -> dict:
    """{(nombre_normalizado, columna_stat): (apertura, actual)} para los mercados con linea numerica."""
    names = _names(); out = {}; need = {}
    rows = []
    for it in prop_items(event_id):
        t = re.sub(r"\s*\(incl\. overtime\)", "", it["type"]["name"])
        col = TYPE_COL.get(t)
        cur = ((it.get("current") or {}).get("target") or {}).get("value")
        if not col or cur is None:
            continue
        aid = re.search(r"athletes/(\d+)", it["athlete"]["$ref"]).group(1)
        rows.append((aid, col, ((it.get("open") or {}).get("target") or {}).get("value"), cur, it["athlete"]["$ref"]))
        if aid not in names:
            need[aid] = it["athlete"]["$ref"]
    if need:
        with ThreadPoolExecutor(8) as ex:
            for aid, a in zip(need, ex.map(lambda r: _get(r), need.values())):
                if a:
                    names[aid] = {"name": a.get("displayName"), "pos": (a.get("position") or {}).get("abbreviation")}
        NAMES.write_text(json.dumps(names))
    for aid, col, op, cur, _ in rows:
        n = (names.get(aid) or {}).get("name")
        if n:
            out[(norm(n), col)] = (op, cur)
    return out


def snapshot_other(league: str, days: int = 2, within_hours: float | None = None) -> int:
    """Otras ligas (NBA/MLB/NHL/CFB): guarda el TIPO crudo de mercado y la linea (sin mapa de columnas): es materia prima para validar mas adelante contra las cajas de ESPN."""
    now = dt.datetime.now(dt.timezone.utc); n = 0
    names = _names()
    for off in range(days):
        day = (dt.date.today() + dt.timedelta(days=off)).strftime("%Y%m%d")
        j = _get(f"https://site.api.espn.com/apis/site/v2/sports/{SB[league]}/scoreboard?limit=300&dates={day}" + ("&groups=80" if league == "cfb" else ""))
        for e in (j or {}).get("events", []):
            if e["status"]["type"]["state"] != "pre":
                continue
            ko = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            if within_hours is not None and not (0 < (ko - now).total_seconds() / 3600 <= within_hours):
                continue
            c = e["competitions"][0]
            h = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]["abbreviation"]; a = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]["abbreviation"]
            items = prop_items(e["id"], league); need = {}
            for it in items:
                if "athlete" not in it:
                    continue
                aid = re.search(r"athletes/(\d+)", it["athlete"]["$ref"]).group(1)
                if aid not in names:
                    need[aid] = it["athlete"]["$ref"]
            if need:
                with ThreadPoolExecutor(8) as ex:
                    for aid, a_ in zip(need, ex.map(lambda r: _get(r), need.values())):
                        if a_:
                            names[aid] = {"name": a_.get("displayName"), "pos": (a_.get("position") or {}).get("abbreviation")}
                NAMES.write_text(json.dumps(names))
            with (ROOT / "data" / f"prop_lines_{league}.jsonl").open("a") as f:
                for it in items:
                    cur = ((it.get("current") or {}).get("target") or {}).get("value")
                    if cur is None:
                        continue
                    aid = re.search(r"athletes/(\d+)", it["athlete"]["$ref"]).group(1) if "athlete" in it else None
                    od = it.get("odds") or {}
                    f.write(json.dumps({"ts": now.isoformat(timespec="seconds"), "league": league, "event": e["id"], "kickoff": e["date"], "home": h, "away": a, "athlete": aid, "name": (names.get(aid) or {}).get("name") if aid else None,
                                        "scope": "player" if aid else "team", "type": it["type"]["name"], "open": ((it.get("open") or {}).get("target") or {}).get("value"), "line": cur,
                                        "price_dec": (od.get("decimal") or {}).get("value"), "price_dec_open": (od.get("decimal") or {}).get("open")}) + "\n"); n += 1
    return n


STALE_HOURS = 12      # --near also takes any upcoming game not photographed in this long, so a sleeping Mac cannot lose a whole slate
PRICES = ROOT / "data" / "prop_prices_linemate.jsonl"


def last_seen(path: Path) -> dict:
    """event id -> newest snapshot time already on disk."""
    out: dict = {}
    if not path.exists():
        return out
    with path.open() as fh:
        for line in fh:
            try:
                r = json.loads(line)
                t = dt.datetime.fromisoformat(r["ts"])
            except (ValueError, KeyError):
                continue
            if r.get("event") and (r["event"] not in out or t > out[r["event"]]):
                out[r["event"]] = t
    return out


def wanted(event: str, kickoff: dt.datetime, now: dt.datetime, within_hours: float | None, seen: dict) -> bool:
    hours = (kickoff - now).total_seconds() / 3600
    if hours <= 0:
        return False
    if within_hours is None or hours <= within_hours:
        return True
    return event not in seen or (now - seen[event]).total_seconds() / 3600 >= STALE_HOURS


def price_rows(trends: list, ts: str) -> list[dict]:
    """ESPN gives NFL prop lines without prices; Linemate's featured markets carry both sides for many books. One row per book, same line only."""
    rows = []
    for t in trends:
        player = (t.get("player") or {}).get("fullName")
        market = t.get("market") or {}
        if not player:
            continue
        for book, sides in (market.get("books") or {}).items():
            over, under = (sides or {}).get("over"), (sides or {}).get("under")
            if not (lmt.same_line(over, t.get("line")) and lmt.same_line(under, t.get("line"))):
                continue
            o, u = lmt._prices(over)["decimal"], lmt._prices(under)["decimal"]
            if o and u:
                rows.append({"ts": ts, "game": t.get("gameId"), "kickoff": t.get("timestamp"), "player": player, "market": market.get("name"),
                             "line": t.get("line"), "book": book, "over": o, "under": u})
    return rows


def snapshot_prices() -> int:
    try:
        rows = price_rows(lmt.trends_raw("nfl"), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    except lmt.LinemateError:
        return 0
    with PRICES.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return len(rows)


def snapshot(days: int = 3, within_hours: float | None = None) -> int:
    now = dt.datetime.now(dt.timezone.utc); n = 0
    names = _names()
    seen = last_seen(OUT) if within_hours is not None else {}
    for off in range(days):
        day = (dt.date.today() + dt.timedelta(days=off)).strftime("%Y%m%d")
        j = _get(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?limit=300&dates={day}")
        for e in (j or {}).get("events", []):
            if e["status"]["type"]["state"] != "pre":
                continue
            c = e["competitions"][0]
            ko = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            if not wanted(e["id"], ko, now, within_hours, seen):
                continue
            h = next(x for x in c["competitors"] if x["homeAway"] == "home")["team"]["abbreviation"]; a = next(x for x in c["competitors"] if x["homeAway"] == "away")["team"]["abbreviation"]
            props = dk_props(e["id"]); names = _names()
            inv = {norm(v["name"]): (aid, v) for aid, v in names.items() if v.get("name")}
            with OUT.open("a") as f:
                for (nm, col), (op, cur) in props.items():
                    aid, meta = inv.get(nm, (None, {}))
                    f.write(json.dumps({"ts": now.isoformat(timespec="seconds"), "event": e["id"], "kickoff": e["date"], "home": h, "away": a, "athlete": aid, "name": meta.get("name"), "pos": meta.get("pos"),
                                        "stat": col, "open": op, "line": cur}) + "\n"); n += 1
    return n


if __name__ == "__main__":
    near = "--near" in sys.argv
    wh = 4.0 if near else None
    print("nfl", snapshot(within_hours=wh), "lineas de props guardadas", "(cerca del kickoff o sin foto reciente)" if near else "")
    print("nfl precios (linemate)", snapshot_prices())
    for lg in ("nba", "mlb", "nhl", "cfb"):
        try:
            print(lg, snapshot_other(lg, within_hours=wh))
        except Exception as e:
            print(lg, "error", repr(e)[:80])
