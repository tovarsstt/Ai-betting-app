#!/usr/bin/env python3
"""
fetch_cfb_history.py [nfl] — FBS (or NFL with first arg "nfl") game results + ESPN-BET/DK open & close spread/total for past seasons (free, no key).
ESPN scoreboard (groups=80 = FBS) per day -> event ids, scores, neutral flag, venue.
ESPN core odds endpoint per event -> opening and closing spread/total. Output: data/cfb_history.jsonl (one game per line).
Resumable: events already in the file are skipped.   Run: python3 scripts/fetch_cfb_history.py 2022 2023 2024 2025 2026
"""
from __future__ import annotations
import json, sys, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request

SPORTS = {   # key -> (espn sport/league path, extra scoreboard params, season start (m, d), season end (m, d), end year offset)
    "cfb": ("football/college-football", "groups=80&", (8, 20), (1, 22), 1),
    "nfl": ("football/nfl", "", (9, 1), (2, 15), 1),
    "nba": ("basketball/nba", "", (10, 15), (6, 25), 1),
    "wnba": ("basketball/wnba", "", (5, 1), (10, 25), 0),
    "mlb": ("baseball/mlb", "", (3, 20), (11, 5), 0),
    "nhl": ("hockey/nhl", "", (10, 1), (6, 28), 1),
}
KEY = next((a for a in sys.argv[1:] if a in SPORTS), "cfb")
NFL = KEY == "nfl"
PATH, XP, S0, S1, EO = SPORTS[KEY]
OUT = Path(__file__).parent.parent / "data" / f"{KEY}_history.jsonl"
SB = "https://site.api.espn.com/apis/site/v2/sports/" + PATH + "/scoreboard?" + XP + "limit=300&dates={a}"
OD = "https://sports.core.api.espn.com/v2/sports/" + PATH.replace("/", "/leagues/", 1) + "/events/{e}/competitions/{e}/odds"


def _get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=25) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def _num(x):
    try:
        return float(x)
    except Exception:
        return None


def odds_for(eid):
    j = _get(OD.format(e=eid))
    if not j or not j.get("items"):
        return {}
    prefer = {"58": 0, "41": 1, "45": 2}                      # ESPN BET, DraftKings, others
    items = sorted(j["items"], key=lambda it: prefer.get(str(it.get("provider", {}).get("id")), 9))
    it = items[0]
    out = {"book": it.get("provider", {}).get("name"), "spread_cur": _num(it.get("spread")), "total_cur": _num(it.get("overUnder"))}
    try:
        h = it["homeTeamOdds"]
        out["home_fav"] = bool(h.get("favorite"))
        for k in ("open", "close"):
            ps = h[k]["pointSpread"]
            out[f"home_spread_{k}"] = _num(str(ps.get("american")).replace("+", "")) if ps.get("american") else None
        tot = it.get("total") or {}
        for k in ("open", "close"):
            o = (tot.get("over") or {}).get(k) or it.get(f"total{k.capitalize()}")
        for k in ("open", "close"):
            t = (it.get("total") or {}).get(k) if isinstance(it.get("total"), dict) else None
            if isinstance(t, dict):
                out[f"total_{k}"] = _num(str(t.get("alternateDisplayValue") or t.get("displayValue", "")).replace("o", "").replace("u", ""))
    except Exception:
        pass
    return out


def windows(year):
    d, end = dt.date(year, *S0), dt.date(year + EO, *S1)
    while d < end:
        yield d.strftime("%Y%m%d"), d.strftime("%Y%m%d")
        d += dt.timedelta(days=1)


def main(years):
    seen = set()
    if OUT.exists():
        seen = {json.loads(l)["id"] for l in OUT.open()}
    with OUT.open("a") as f:
        for y in years:
            evs = []
            for a, b in windows(y):
                if dt.datetime.strptime(a, "%Y%m%d").date() > dt.date.today():
                    break
                j = _get(SB.format(a=a))
                for e in (j or {}).get("events", []):
                    c = e["competitions"][0]
                    if e["status"]["type"]["state"] != "post" or e["id"] in seen:
                        continue
                    h = next(x for x in c["competitors"] if x["homeAway"] == "home")
                    a_ = next(x for x in c["competitors"] if x["homeAway"] == "away")
                    evs.append({"id": e["id"], "season": y, "date": e["date"], "week": (e.get("week") or {}).get("number"),
                                "neutral": bool(c.get("neutralSite")), "conf_game": bool(c.get("conferenceCompetition")),
                                "home": h["team"]["displayName"], "away": a_["team"]["displayName"],
                                "home_id": h["team"]["id"], "away_id": a_["team"]["id"],
                                "hs": _num(h.get("score")), "as": _num(a_.get("score")),
                                "h_rank": (h.get("curatedRank") or {}).get("current"), "a_rank": (a_.get("curatedRank") or {}).get("current"),
                                "season_type": (e.get("season") or {}).get("type"), "venue": (c.get("venue") or {}).get("fullName")})
            with ThreadPoolExecutor(8) as ex:
                for g, o in zip(evs, ex.map(lambda g: odds_for(g["id"]), evs)):
                    g.update(o)
                    f.write(json.dumps(g) + "\n")
            f.flush()
            print(y, len(evs), flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:] if x.isdigit()] or [2025])
