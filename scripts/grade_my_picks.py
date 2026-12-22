#!/usr/bin/env python3
"""grade_my_picks.py: grades the picks logged in data/*_history.jsonl (model, user, tipster) against the final ESPN box scores.
Pick fields: game ("AWAY @ HOME"), market (ml, spread, total, pass_yds, rush_yds, rec_yds, rec, anytime_td), team / pick / player / side / line, p_model, odds.
Results: W, L, PUSH, VOID (player has no stats: books void the prop), PENDING (game not final). Parlays: legs with W/L/VOID/PENDING; VOID legs drop out.

  python3 scripts/grade_my_picks.py data/model_picks_history.jsonl data/user_picks_history.jsonl [--date 2026-12-20]
Network: ESPN public summary only. The history files are private and git-ignored; this script holds no picks."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nfl_sim_service as _ns  # noqa: E402
_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={}"
_TD_CATS = ("rushing", "receiving", "kickReturns", "puntReturns", "interceptions", "defensive")


def _name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", re.sub(r"[^a-z ]", "", s)).strip()


def _num(x) -> float:
    try:
        return float(str(x).replace(",", "").split("/")[0])
    except ValueError:
        return 0.0


def parse_game(d: dict) -> dict:
    comp = d["header"]["competitions"][0]
    final = comp["status"]["type"]["name"] == "STATUS_FINAL"
    score = {_ns._ABBR_ALIASES.get(c["team"]["abbreviation"], c["team"]["abbreviation"]): int(c["score"]) for c in comp["competitors"]} if final else {}
    players: dict[str, dict] = {}
    for t in d.get("boxscore", {}).get("players", []):
        for cat in t.get("statistics", []):
            lab = cat["labels"]
            for a in cat["athletes"]:
                p = players.setdefault(_name(a["athlete"]["displayName"]), {"rush_yds": 0.0, "rec_yds": 0.0, "rec": 0.0, "pass_yds": 0.0, "td": 0.0})
                row = dict(zip(lab, a["stats"]))
                if cat["name"] == "rushing":
                    p["rush_yds"] += _num(row.get("YDS"))
                elif cat["name"] == "receiving":
                    p["rec_yds"] += _num(row.get("YDS")); p["rec"] += _num(row.get("REC"))
                elif cat["name"] == "passing":
                    p["pass_yds"] += _num(row.get("YDS"))
                if cat["name"] in _TD_CATS:
                    p["td"] += _num(row.get("TD"))
    return {"final": final, "score": score, "players": players}


def _verdict(value: float, line: float, over: bool) -> str:
    return "PUSH" if value == line else "W" if (value > line) == over else "L"


def grade(pick: dict, g: dict) -> str:
    if not g["final"]:
        return "PENDING"
    m = pick["market"]
    if m in ("ml", "spread", "total"):
        s = g["score"]
        if m == "total":
            side, line = pick["pick"].split()
            return _verdict(sum(s.values()), float(line), side.lower() == "over")
        team, line = (pick["team"], 0.0) if m == "ml" else (pick["pick"].split()[0], float(pick["pick"].split()[1]))
        opp = next(t for t in s if t != team)
        return _verdict(s[team] - s[opp] + line, 0.0, True) if m == "spread" else _verdict(s[team] - s[opp], 0.0, True) if s[team] != s[opp] else "PUSH"
    p = g["players"].get(_name(pick["player"]))
    if p is None:
        return "VOID"
    if m == "anytime_td":
        return "W" if p["td"] >= 1 else "L"
    return _verdict(p[m], float(pick["line"]), pick.get("side", "over") == "over")


def parlay(legs: list[str]) -> str:
    if "L" in legs:
        return "L"
    if "PENDING" in legs:
        return "PENDING"
    live = [x for x in legs if x != "VOID"]
    return "VOID" if not live else "W" if all(x in ("W", "PUSH") for x in live) else "L"


def _fetch(event_id: str) -> dict:
    with urllib.request.urlopen(_SUMMARY.format(event_id), timeout=25) as r:
        return json.loads(r.read())


def event_ids() -> dict[str, str]:
    import nfl_ticket as T
    return {f"{a} @ {h}": v["event_id"] for (h, a), v in T.espn_lines().items() if v.get("event_id")}


def main(argv: list[str]) -> int:
    date = argv[argv.index("--date") + 1] if "--date" in argv else None
    files = [a for a in argv if not a.startswith("--") and a != date]
    ids, cache, out = event_ids(), {}, []
    for f in files:
        for line in Path(f).read_text().splitlines():
            r = json.loads(line)
            if date and r.get("date") != date:
                continue
            r["source_file"] = Path(f).name
            if "parlay_legs" not in r:
                gid = ids.get(r["game"])
                if gid and gid not in cache:
                    cache[gid] = parse_game(_fetch(gid))
                r["result"] = grade(r, cache[gid]) if gid else "PENDING"
            out.append(r)
        by_id = {r["id"]: r["result"] for r in out if r["source_file"] == Path(f).name and "result" in r}
        for r in out:
            if r["source_file"] == Path(f).name and "parlay_legs" in r:
                r["market"], r["result"] = "parlay", parlay([by_id[i] for i in r["parlay_legs"]])
    for src in sorted({r["source_file"] for r in out}):
        rs = [r for r in out if r["source_file"] == src]
        for mk in ["ALL"] + sorted({r["market"] for r in rs}):
            sub = [r for r in rs if mk == "ALL" or r["market"] == mk]
            c = {k: sum(1 for r in sub if r["result"] == k) for k in ("W", "L", "PUSH", "VOID", "PENDING")}
            done = c["W"] + c["L"]
            ps = [r["p_model"] for r in sub if r["result"] in ("W", "L") and r.get("p_model") is not None]
            avg = f" | P modelo media {sum(ps) / len(ps) * 100:.1f}% vs real {c['W'] / done * 100:.1f}%" if ps and done else ""
            priced = [r for r in sub if r.get("odds_american") and r["result"] in ("W", "L")]
            units = sum((1 + (r["odds_american"] / 100 if r["odds_american"] > 0 else 100 / -r["odds_american"]) - 1) if r["result"] == "W" else -1.0 for r in priced)
            roi = f" | {len(priced)} con cuota: {units:+.2f} unidades" if priced else ""
            print(f"{src:28} {mk:11} W {c['W']:3} L {c['L']:3} push {c['PUSH']} void {c['VOID']} pend {c['PENDING']}{avg}{roi}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
