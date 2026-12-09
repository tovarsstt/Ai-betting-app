#!/usr/bin/env python3
"""
soccer_day.py — a competition's whole day from the MARKET, live-aware.

Per match: devigged DraftKings 1X2 + total (ESPN, free) -> market-anchored lambdas -> live state (score, minute)
-> full-time probabilities with goal-timing-aware remaining goals (soccer_live). Live matches use the PRE-KICKOFF
close (ESPN's 'current' is the in-play line and moves with the score); the model-ratings number is NOT used as the
base: it loses to the closing line (docs/validacion_uefa_20261209.md). Fair odds = 1/p: enter only above them.

Run: python3 scripts/soccer_day.py [uefa.champions] [YYYYMMDD]
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns
import soccer_live as SL
import soccer_markets as SM
import soccer_total_anchor as TA

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def _american(x) -> float | None:
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return None


def pick_odds(leg: dict, state: str) -> float | None:
    """American odds for one side: pregame -> current line; live/finished -> the pre-kickoff close."""
    order = ("current", "close", "open") if state == "pre" else ("close", "open")
    for k in order:
        v = _american((leg.get(k) or {}).get("odds"))
        if v is not None:
            return v
    return None


def parse_minute(clock) -> int:
    m = re.match(r"\s*(\d+)", clock or "")
    return int(m.group(1)) if m else 0


def _prob(a: float) -> float:
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def analyze(ev: dict) -> dict:
    c, st = ev["competitions"][0], ev["status"]
    state = st["type"]["state"]
    side = {x["homeAway"]: x for x in c["competitors"]}
    out = {"ko": ev["date"][11:16] + "Z", "home_team": side["home"]["team"]["displayName"], "away_team": side["away"]["team"]["displayName"],
           "state": state, "minute": parse_minute(st.get("displayClock")), "sh": int(side["home"]["score"]), "sa": int(side["away"]["score"])}
    o = (c.get("odds") or [None])[0]
    if not o:
        return {**out, "error": "sin cuotas en ESPN"}
    try:
        ml = o["moneyline"]
        raw = (_prob(pick_odds(ml["home"], state)), _prob(_american(o["drawOdds"]["moneyLine"])), _prob(pick_odds(ml["away"], state)))
        tot = o["total"]
        line = float(str(((tot["over"].get("close") or tot["over"].get("current")) or {})["line"]).lstrip("o"))
        po, pu = _prob(pick_odds(tot["over"], state)), _prob(pick_odds(tot["under"], state))
    except (KeyError, TypeError, ValueError):
        return {**out, "error": "cuotas incompletas"}
    s = sum(raw)
    lh, la, _ = TA.lambdas({"home": raw[0] / s, "draw": raw[1] / s, "away": raw[2] / s}, line, po / (po + pu))
    mn = 95 if state == "post" else out["minute"]
    up1, up2 = (SL.up_bet_probs(lh, la, by, mn, out["sh"], out["sa"], margin_w=SM.ANCHORED_MARGIN_W) for by in (1, 2))
    out.update(lh=lh, la=la, line=line, vig=s - 1, **SL.live_probs(lh, la, mn, out["sh"], out["sa"], margin_w=SM.ANCHORED_MARGIN_W, rho=SM.ANCHORED_RHO),
               up1_home=up1["home"], up1_away=up1["away"], up2_home=up2["home"], up2_away=up2["away"])
    return out


def run(slug: str, day: str) -> list[dict]:
    evs = ns._fetch(f"{BASE}/{slug}/scoreboard?dates={day}")["events"]
    return sorted((analyze(e) for e in evs), key=lambda r: r["ko"])


def _fmt(r: dict) -> str:
    head = f"{r['ko']} {r['home_team']} {r['sh']}-{r['sa']} {r['away_team']}"
    if r["state"] == "in":
        head += f"  [en juego {int(r['minute'])}']"
    elif r["state"] == "post":
        head += "  [final]"
    if "error" in r:
        return f"{head}\n   {r['error']}"
    pc, fo = (lambda x: f"{x:.0%}"), (lambda x: f"{1 / x:.2f}" if x > 0.001 else "-")
    return (f"{head}\n   1X2 {pc(r['home'])}/{pc(r['draw'])}/{pc(r['away'])} | 1X {pc(r['home_dc'])} (cuota justa {fo(r['home_dc'])}) X2 {pc(r['away_dc'])} ({fo(r['away_dc'])})"
            f" | +1.5 {pc(r['over_1_5'])} ({fo(r['over_1_5'])}) +2.5 {pc(r['over_2_5'])} ({fo(r['over_2_5'])}) +3.5 {pc(r['over_3_5'])} | BTTS {pc(r['btts'])}"
            f" | goles esperados {r['lh']:.2f}-{r['la']:.2f} (vig DK {r['vig']:.1%})"
            f"\n   1X2 (1UP) local {pc(r['up1_home'])} ({fo(r['up1_home'])}) visita {pc(r['up1_away'])} ({fo(r['up1_away'])})"
            f" | 1X2 (2UP) local {pc(r['up2_home'])} ({fo(r['up2_home'])}) visita {pc(r['up2_away'])} ({fo(r['up2_away'])})")


if __name__ == "__main__":
    slug = sys.argv[1] if len(sys.argv) > 1 else "uefa.champions"
    day = sys.argv[2] if len(sys.argv) > 2 else datetime.now(timezone.utc).strftime("%Y%m%d")
    for r in run(slug, day):
        print(_fmt(r))
