#!/usr/bin/env python3
"""clv_log_leg.py - append ONE leg you bet to data/stake_price_log.jsonl in the schema clv_report.py reads.

Why: the log used to be filled only by Ticket Lab on the local machine. This lets a GitHub workflow (typed from a phone) write it in the cloud.
Inputs are validated strictly (they arrive from a workflow form): nothing is written unless every field is valid.

  LEG='DEN -2.5' GAME='PHI @ DEN' ODDS=1.43 P_FAIR=0.55 python3 scripts/clv_log_leg.py --file data/stake_price_log.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from pathlib import Path

SPORTS = frozenset({"nfl"})                                   # clv_report.py only grades NFL spreads
LEG_RE = re.compile(r"[A-Z]{2,4} [+-]\d+(\.\d+)?")             # same shape clv_report.py parses: "DEN -2.5"
GAME_RE = re.compile(r"[A-Z]{2,4} @ [A-Z]{2,4}")               # "AWAY @ HOME", ESPN abbreviations
MIN_ODDS, MAX_ODDS = 1.01, 1000.0


def _number(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a number: {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite: {raw!r}")
    return value


def build_row(sport: str, leg: str, game: str, odds: str, p_fair: str, now: dt.datetime | None = None) -> dict:
    """Validate and return the row; raises ValueError on any invalid field."""
    if sport not in SPORTS:
        raise ValueError(f"sport must be one of {sorted(SPORTS)}: {sport!r}")
    if not LEG_RE.fullmatch(leg or ""):
        raise ValueError(f"leg must look like 'DEN -2.5': {leg!r}")
    if not GAME_RE.fullmatch(game or ""):
        raise ValueError(f"game must look like 'PHI @ DEN': {game!r}")
    odds_value = _number(odds, "odds")
    if not MIN_ODDS <= odds_value <= MAX_ODDS:
        raise ValueError(f"odds must be decimal odds between {MIN_ODDS} and {MAX_ODDS}: {odds!r}")
    p_value = None
    if (p_fair or "").strip():
        p_value = _number(p_fair, "p_fair")
        if not 0.0 < p_value < 1.0:
            raise ValueError(f"p_fair must be strictly between 0 and 1: {p_fair!r}")
    stamp = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S")
    return {"ts": stamp, "sport": sport, "leg": leg, "game": game, "market_home_spread": None, "odds": odds_value, "p_fair": p_value}


def append_leg(path: Path, sport: str, leg: str, game: str, odds: str, p_fair: str) -> dict:
    row = build_row(sport, leg, game, odds, p_fair)             # validate first: a rejected leg must not create the file
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="append one validated leg to the Stake price log")
    ap.add_argument("--file", required=True, type=Path)
    args = ap.parse_args(argv)
    env = os.environ
    try:
        row = append_leg(args.file, env.get("SPORT", "nfl"), env.get("LEG", ""), env.get("GAME", ""), env.get("ODDS", ""), env.get("P_FAIR", ""))
    except ValueError as e:
        sys.stderr.write(f"rejected: {e}\n")
        return 2
    sys.stdout.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
