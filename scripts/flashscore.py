"""
flashscore.py — live scoreboard from Flashscore's internal feed.

UNOFFICIAL. Flashscore has no public API; this hits the JSON-ish feed their
own web/app client uses (global.flashscore.ninja), reverse-engineered from
live responses on 2026-09-08 — not from any published schema. It can break
without notice if they change their format. Used as a SUPPLEMENTARY live
score/status source only — never for pricing (that stays on the fitted
Poisson/ratings models). Cached short-TTL to keep request volume low.

Format, empirically confirmed against real matches (see session notes):
  SA÷{sport_id}¬~  header, then repeating blocks separated by "~":
    ZA÷... = one competition/tournament (ZA=name, ZY=country, ZL=url slug)
    AA÷... = one match under the competition just seen, key fields:
      AA=match id  AD=kickoff (unix seconds)  AB=status code
      AE=home team name  AF=away team name  AG=home score  AH=away score
      JA/JB=home/away team id  WU/WV=home/away url slug
  Status codes: 1=scheduled  2=live/in-progress  3=finished
  (confirmed: status-1 rows carry no score and a future kickoff; status-2
  rows carry a partial score near "now"; status-3 rows carry a full score)

Sport ids (confirmed live 2026-09-08): 1=soccer, 5=american-football,
2=tennis, 3=basketball, 4=hockey, 6=baseball, 7=handball.
"""
from __future__ import annotations

import re
import time
import unicodedata
import urllib.request
from typing import Optional

FEED_URL = "https://global.flashscore.ninja/2/x/feed/f_{sport_id}_0_1_en_1"
# Publicly used by Flashscore's own web client — not a secret, just how the
# feed authenticates the request comes from *a* client. May need updating if
# they rotate it (this whole module is unofficial; see module docstring).
_HEADERS = {"x-fsign": "SW9D1eZo"}

SPORT_IDS = {
    "soccer": 1, "american-football": 5, "nfl": 5,
    "tennis": 2, "basketball": 3, "nba": 3, "hockey": 4, "nhl": 4,
    "baseball": 6, "mlb": 6, "handball": 7,
}

_CACHE: dict[int, tuple[float, str]] = {}
_CACHE_TTL = 120.0  # live scores move fast, but we don't need sub-2min freshness


def _fetch_raw(sport_id: int, timeout: int = 8) -> Optional[str]:
    now = time.time()
    cached = _CACHE.get(sport_id)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1]
    try:
        req = urllib.request.Request(FEED_URL.format(sport_id=sport_id), headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
        _CACHE[sport_id] = (now, raw)
        return raw
    except Exception:
        return cached[1] if cached else None  # serve stale over nothing


_STATUS = {"1": "SCHEDULED", "2": "LIVE", "3": "FINISHED"}


def _field(record: str, code: str) -> Optional[str]:
    m = re.search(rf"(?:^|¬){re.escape(code)}÷([^¬]*)", record)
    return m.group(1) if m else None


def parse_scoreboard(raw: str) -> list[dict]:
    """Pure: raw feed text -> list of match dicts, competition-tagged."""
    if not raw:
        return []
    matches: list[dict] = []
    competition, country = None, None
    for block in raw.split("~"):
        if block.startswith("ZA÷"):
            competition = _field(block, "ZA")
            country = _field(block, "ZY")
            continue
        if not block.startswith("AA÷"):
            continue
        status_code = _field(block, "AB")
        home, away = _field(block, "AE"), _field(block, "AF")
        if not home or not away:
            continue
        kickoff = _field(block, "AD")
        matches.append({
            "match_id": _field(block, "AA"),
            "competition": competition, "country": country,
            "home": home, "away": away,
            "home_score": _field(block, "AG"), "away_score": _field(block, "AH"),
            "status": _STATUS.get(status_code, status_code),
            "kickoff_ts": int(kickoff) if kickoff and kickoff.lstrip("-").isdigit() else None,
        })
    return matches


def get_scoreboard(sport: str) -> list[dict]:
    sport_id = SPORT_IDS.get(sport.lower())
    if sport_id is None:
        return []
    return parse_scoreboard(_fetch_raw(sport_id) or "")


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", (name or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


def find_match(sport: str, team1: str, team2: str) -> Optional[dict]:
    """The scoreboard row for this matchup, or None — never a best guess."""
    t1, t2 = _norm(team1), _norm(team2)
    for m in get_scoreboard(sport):
        h, a = _norm(m["home"]), _norm(m["away"])
        h_hit = h in t1 or t1 in h or (t1 and t1.split()[-1] in h)
        a_hit = a in t2 or t2 in a or (t2 and t2.split()[-1] in a)
        if h_hit and a_hit:
            return m
        # also check swapped order, since callers don't always know home/away
        h_hit2 = h in t2 or t2 in h or (t2 and t2.split()[-1] in h)
        a_hit2 = a in t1 or t1 in a or (t1 and t1.split()[-1] in a)
        if h_hit2 and a_hit2:
            return m
    return None
