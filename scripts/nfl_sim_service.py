#!/usr/bin/env python3
"""
nfl_sim_service.py — app-facing wrapper around the drive-by-drive NFL simulator (scripts/nfl_drive_sim.py).

    team_code(name)                     any spelling of an NFL team -> nflverse code (None if unknown / ambiguous, never guesses)
    simulate_matchup(home, away, ...)   Monte Carlo of one game: win prob, score/margin/total distributions, box stats, drive mix, QBs, injuries
    simulate_slate(n_per_game)          every game on the ESPN scoreboard, compact
    health()                            params file age / season / calibration constant

The simulator NEVER reads betting lines or odds, and this module calls no paid API. Context (home/away, indoor, injuries,
starting QB) comes from free ESPN endpoints only and is cached 30 minutes; every ESPN failure degrades to an explicit note.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).parent
PARAMS_PATH = HERE.parent / "data" / "nfl_drive_sim_params.pkl"

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event}"
ESPN_DEPTH = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons/{season}/teams/{team}/depthcharts"
CTX_TTL = 30 * 60
RES_TTL = 10 * 60
UNAVAILABLE = {"out", "ir", "injured reserve", "doubtful", "suspension", "suspended", "pup", "physically unable to perform", "reserve/pup"}

# ── teams ────────────────────────────────────────────────────────────────────────────────────────
# nflverse code -> (city, nickname). Rams = LA, Washington = WAS in nflverse (ESPN: LAR / WSH).
TEAMS: Dict[str, Tuple[str, str]] = {
    "ARI": ("Arizona", "Cardinals"), "ATL": ("Atlanta", "Falcons"), "BAL": ("Baltimore", "Ravens"), "BUF": ("Buffalo", "Bills"),
    "CAR": ("Carolina", "Panthers"), "CHI": ("Chicago", "Bears"), "CIN": ("Cincinnati", "Bengals"), "CLE": ("Cleveland", "Browns"),
    "DAL": ("Dallas", "Cowboys"), "DEN": ("Denver", "Broncos"), "DET": ("Detroit", "Lions"), "GB": ("Green Bay", "Packers"),
    "HOU": ("Houston", "Texans"), "IND": ("Indianapolis", "Colts"), "JAX": ("Jacksonville", "Jaguars"), "KC": ("Kansas City", "Chiefs"),
    "LA": ("Los Angeles", "Rams"), "LAC": ("Los Angeles", "Chargers"), "LV": ("Las Vegas", "Raiders"), "MIA": ("Miami", "Dolphins"),
    "MIN": ("Minnesota", "Vikings"), "NE": ("New England", "Patriots"), "NO": ("New Orleans", "Saints"), "NYG": ("New York", "Giants"),
    "NYJ": ("New York", "Jets"), "PHI": ("Philadelphia", "Eagles"), "PIT": ("Pittsburgh", "Steelers"), "SEA": ("Seattle", "Seahawks"),
    "SF": ("San Francisco", "49ers"), "TB": ("Tampa Bay", "Buccaneers"), "TEN": ("Tennessee", "Titans"), "WAS": ("Washington", "Commanders"),
}
_ABBR_ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "ARZ": "ARI", "GNB": "GB", "KAN": "KC", "LVR": "LV", "NWE": "NE", "NOR": "NO",
                 "SFO": "SF", "TAM": "TB", "STL": "LA", "SD": "LAC", "OAK": "LV", "WFT": "WAS", "SDG": "LAC", "HST": "HOU", "BLT": "BAL", "CLV": "CLE"}
_EXTRA_NAMES = {"niners": "SF", "forty niners": "SF", "bucs": "TB", "pats": "NE", "cards": "ARI", "jags": "JAX", "redskins": "WAS",
                "washington football team": "WAS", "oakland raiders": "LV", "los angeles rams": "LA", "los angeles chargers": "LAC",
                "la rams": "LA", "la chargers": "LAC", "ny giants": "NYG", "ny jets": "NYJ", "new york giants": "NYG", "new york jets": "NYJ",
                "tampa": "TB", "tb bucs": "TB"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("&", " and "))).strip()


def _build_lookup() -> Dict[str, Optional[str]]:
    """normalised phrase -> code; a phrase claimed by two teams maps to None (ambiguous)."""
    out: Dict[str, Optional[str]] = {}

    def put(key: str, code: str):
        k = _norm(key)
        if not k:
            return
        out[k] = code if out.get(k, code) == code else None
    for code, (city, nick) in TEAMS.items():
        put(code, code)
        put(f"{city} {nick}", code)
        put(nick, code)
        put(city, code)                      # shared cities (Los Angeles, New York) collide -> None
    for a, c in _ABBR_ALIASES.items():
        put(a, c)
    for n, c in _EXTRA_NAMES.items():
        put(n, c)
    return out


_LOOKUP = _build_lookup()


def team_code(name: Any) -> Optional[str]:
    """Any spelling -> nflverse code ('Dallas Cowboys', 'DAL', 'LAR', 'Washington', 'WSH'); None when unknown or ambiguous ('Los Angeles', 'New York')."""
    if not name:
        return None
    return _LOOKUP.get(_norm(name))


# ── lazily loaded simulator + params (thread-safe, first request stays fast after warm-up) ────────
_LOCK = threading.Lock()
_SIM = {"mod": None, "par": None, "loaded_at": None, "mtime": None}


def _load():
    """Params are loaded once and RELOADED when the pickle on disk changes (the backend is long-lived: a rebuild used to need a restart).
    A half-written / unreadable new file keeps the params already in memory."""
    with _LOCK:
        try:
            mt = PARAMS_PATH.stat().st_mtime
        except OSError:
            mt = None
        if _SIM["par"] is None or (mt is not None and mt != _SIM["mtime"]):
            import sys
            sys.path.insert(0, str(HERE))
            import nfl_drive_sim as nds
            try:
                _SIM["mod"], _SIM["par"], _SIM["loaded_at"], _SIM["mtime"] = nds, nds.load_params(PARAMS_PATH), time.time(), mt
            except Exception:
                if _SIM["par"] is None:
                    raise
        return _SIM["mod"], _SIM["par"]


def warm() -> None:
    try:
        nds, par = _load()
        nds.GameSim(par, "DAL", "TB", "x", "y", eff=par["boots"][0], seed=0).play_game()
    except Exception:
        pass


def health() -> dict:
    try:
        p = PARAMS_PATH
        out: dict = {"status": "OK", "params_file": p.name, "params_exists": p.exists()}
        if p.exists():
            out["params_age_days"] = round((time.time() - p.stat().st_mtime) / 86400, 2)
            out["params_size_mb"] = round(p.stat().st_size / 1e6, 1)
        nds, par = _load()
        out.update({"cur_season": par.get("cur_season"), "kappa_td": par.get("kappa_td"), "built": par.get("built"),
                    "n_param_sets": len(par.get("boots") or []), "n_qbs": len(par.get("qb_names") or {}), "n_teams": len(par.get("tempo") or {})})
        return out
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


# ── ESPN context (free endpoints, default UA — Mozilla UAs get 403) ───────────────────────────────
_CACHE: Dict[str, Tuple[float, Any]] = {}
_CLOCK = time.time


def _fetch(url: str, timeout: float = 8.0) -> Any:               # monkeypatched in tests
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def _cached(key: str, ttl: float, fn):
    now = _CLOCK()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    _CACHE[key] = (now, val)
    return val


def _scoreboard() -> dict:
    return _cached("scoreboard", CTX_TTL, lambda: _fetch(ESPN_SCOREBOARD))


def _parse_event(ev: dict) -> Optional[dict]:
    try:
        comp = ev["competitions"][0]
        sides = {c["homeAway"]: c for c in comp["competitors"]}
        h, a = sides["home"], sides["away"]
        return {"event_id": str(ev["id"]), "kickoff": ev.get("date"), "neutral": bool(comp.get("neutralSite")),
                "indoor": (comp.get("venue") or {}).get("indoor"),
                "home": team_code(h["team"].get("abbreviation")) or team_code(h["team"].get("displayName")),
                "away": team_code(a["team"].get("abbreviation")) or team_code(a["team"].get("displayName")),
                "home_espn_id": str(h["team"]["id"]), "away_espn_id": str(a["team"]["id"]),
                "status": ((comp.get("status") or ev.get("status") or {}).get("type") or {}).get("name"),
                "season": ((ev.get("season") or {}).get("year"))}
    except Exception:
        return None


def scoreboard_events() -> List[dict]:
    sb = _scoreboard()
    out = []
    for ev in sb.get("events", []):
        e = _parse_event(ev)
        if e:
            e["season"] = e["season"] or (sb.get("season") or {}).get("year")
            out.append(e)
    return out


def _injuries(event_id: str) -> List[dict]:
    d = _cached(f"summary:{event_id}", CTX_TTL, lambda: _fetch(ESPN_SUMMARY.format(event=event_id)))
    out = []
    for blk in d.get("injuries") or []:
        tcode = team_code((blk.get("team") or {}).get("abbreviation")) or team_code((blk.get("team") or {}).get("displayName"))
        for it in blk.get("injuries") or []:
            ath = it.get("athlete") or {}
            out.append({"team": tcode, "player": ath.get("displayName") or ath.get("fullName"),
                        "pos": (ath.get("position") or {}).get("abbreviation"), "status": it.get("status"),
                        "detail": (it.get("details") or {}).get("type") or (it.get("type") or {}).get("description") or (it.get("type") or {}).get("name")})
    return out


def _depth_qbs(season: Any, espn_team_id: str, max_n: int = 3) -> List[dict]:
    """[{rank, name}] from the ESPN depth chart (offence formation that lists 'qb')."""
    def go():
        d = _fetch(ESPN_DEPTH.format(season=season, team=espn_team_id))
        for item in d.get("items", []):
            qb = (item.get("positions") or {}).get("qb")
            if not qb:
                continue
            rows = sorted(qb.get("athletes", []), key=lambda x: x.get("rank", 99))[:max_n]
            res = []
            for r in rows:
                ref = ((r.get("athlete") or {}).get("$ref") or "").replace("http://", "https://")
                try:
                    nm = _fetch(ref).get("displayName") if ref else None
                except Exception:
                    nm = None
                if nm is None and not res:                  # the depth-chart STARTER could not be named: raise (nothing cached) instead of letting QB2 become the starter unnoticed
                    raise RuntimeError("ESPN depth chart: starting QB name lookup failed")
                res.append({"rank": r.get("rank"), "name": nm})
            return res
        return []
    return _cached(f"depth:{season}:{espn_team_id}", CTX_TTL, go)


def espn_context(home: str, away: str) -> dict:
    """Find the matchup on the scoreboard; return event facts + injuries + depth-chart QBs. Never raises."""
    ctx: dict = {"available": False, "notes": []}
    try:
        events = scoreboard_events()
    except Exception as e:
        ctx["notes"].append(f"ESPN scoreboard unavailable ({repr(e)[:80]})")
        return ctx
    ev = next((e for e in events if {e["home"], e["away"]} == {home, away}), None)
    if not ev:
        ctx["notes"].append("matchup not on the current ESPN scoreboard week; no neutral-site / injury / QB context")
        return ctx
    ctx.update({"available": True, "event": ev, "orientation_matches": (ev["home"] == home)})
    if ev["home"] != home:
        ctx["notes"].append("ESPN lists the teams with the opposite home/away; request orientation kept as given")
    try:
        ctx["injuries"] = _injuries(ev["event_id"])
    except Exception as e:
        ctx["injuries"] = []
        ctx["notes"].append(f"ESPN injuries unavailable ({repr(e)[:80]})")
    ctx["depth_qbs"] = {}
    for side_code, eid in ((ev["home"], ev["home_espn_id"]), (ev["away"], ev["away_espn_id"])):
        try:
            ctx["depth_qbs"][side_code] = _depth_qbs(ev.get("season") or 2026, eid)
        except Exception as e:
            ctx["depth_qbs"][side_code] = []
            ctx["notes"].append(f"ESPN depth chart unavailable for {side_code} ({repr(e)[:80]})")
    return ctx


# ── QB resolution ────────────────────────────────────────────────────────────────────────────────
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", re.I)


def _split_name(name: str) -> Tuple[str, str]:
    """'Dak Prescott' / 'D.Prescott' / 'Prescott' -> (first initial, lastname)."""
    s = _SUFFIX.sub("", str(name)).strip()
    if "." in s and " " not in s.replace(". ", ".").strip():
        first, _, _ = s.partition(".")
        last = s.rsplit(".", 1)[-1]                       # 'C.J.Stroud' -> first initial 'c', last name 'stroud'
        return first[:1].lower(), re.sub(r"[^a-z']", "", last.lower())
    parts = [p for p in re.split(r"\s+", s) if p]
    if len(parts) == 1:
        return "", re.sub(r"[^a-z']", "", parts[0].lower())
    return parts[0][:1].lower(), re.sub(r"[^a-z']", "", parts[-1].lower())


def qb_id_from_name(par: dict, name: str, team: Optional[str]) -> Optional[str]:
    """Map a display name to a gsis id via par['qb_names']/par['qb_team']; None when not found."""
    if not name:
        return None
    names = par.get("qb_names") or {}
    if name in names:
        return name
    fi, last = _split_name(name)
    if not last:
        return None
    cands = []
    for gid, nm in names.items():
        f2, l2 = _split_name(nm)
        if l2 == last and (not fi or f2 == fi):
            cands.append(gid)
    if not cands:
        return None
    on_team = [g for g in cands if (par.get("qb_team") or {}).get(g) == team]
    if len(on_team) == 1:
        return on_team[0]
    pool = on_team or cands
    if len(pool) == 1:
        return pool[0]
    return max(pool, key=lambda g: (par.get("qb_tot") or {}).get(g, 0))      # several same-name QBs: most experienced


def _qb_info(par: dict, gid: Optional[str], fallback_name: Optional[str] = None) -> dict:
    tot = (par.get("qb_tot") or {}).get(gid, 0) if gid else 0
    return {"id": gid, "name": (par.get("qb_names") or {}).get(gid) or fallback_name, "dropbacks": int(tot), "low_sample": bool(tot < 200)}


def choose_qb(par: dict, team: str, override: Optional[str], depth: Optional[List[dict]], injuries: List[dict]) -> dict:
    """Override > ESPN depth chart (first QB not Out/IR/Doubtful) > unverified roster fallback."""
    if override:
        gid = qb_id_from_name(par, override, team)
        info = _qb_info(par, gid, str(override))
        info.update({"source": "request_override", "resolved": gid is not None})
        if gid is None:
            info["warning"] = f"'{override}' not in the model's QB table -> low-sample QB prior used"
        return info
    out_names = {_norm(i["player"]) for i in injuries if i.get("team") == team and i.get("pos") == "QB"
                 and str(i.get("status") or "").lower() in UNAVAILABLE and i.get("player")}
    questionable = {_norm(i["player"]): i["status"] for i in injuries if i.get("team") == team and i.get("pos") == "QB" and i.get("player")}
    skipped = []
    for d in depth or []:
        nm = d.get("name")
        if not nm:
            continue
        if _norm(nm) in out_names:
            skipped.append(nm)
            continue
        gid = qb_id_from_name(par, nm, team)
        info = _qb_info(par, gid, nm)
        info.update({"source": "espn_depth_chart", "resolved": gid is not None, "depth_rank": d.get("rank")})
        if skipped:
            info["skipped_unavailable"] = skipped
        if _norm(nm) in questionable:
            info["injury_status"] = questionable[_norm(nm)]
        if gid is None:
            info["warning"] = f"'{nm}' not in the model's QB table (no NFL dropbacks in the data) -> low-sample QB prior used"
        return info
    # no usable ESPN depth: most-experienced QB the model has on this roster, clearly labelled unverified
    roster = [g for g, t in (par.get("qb_team") or {}).items() if t == team]
    if roster:
        gid = max(roster, key=lambda g: (par.get("qb_tot") or {}).get(g, 0))
        info = _qb_info(par, gid)
        info.update({"source": "roster_fallback_unverified", "resolved": True,
                     "warning": "no ESPN depth chart: assumed the most-experienced QB on the model roster; verify the actual starter"})
        return info
    info = _qb_info(par, None)
    info.update({"source": "none", "resolved": False, "warning": "starting QB unknown -> low-sample QB prior used"})
    return info


# ── simulation ───────────────────────────────────────────────────────────────────────────────────
_SUM_KEYS = ["plays", "att", "comp", "pyds", "rush", "ryds", "sacks", "ints", "fum", "pen", "pen_yds", "fd", "td", "fga", "fgm", "punts",
             "drives", "rz_trips", "rz_td", "t3a", "t3c", "expl", "tos", "top"]
_DRIVE_GROUPS = {"TD": "TD", "DEF_TD": "DEF_TD", "PUNT_TD": "PUNT_TD", "FG": "FG", "MFG": "MISSED_FG", "PUNT": "PUNT", "TURNOVER": "TURNOVER",
                 "DOWNS": "DOWNS", "SAFETY": "SAFETY", "END": "END_OF_GAME", "HALF": "END_OF_HALF"}
_RES: Dict[Tuple, Tuple[float, dict]] = {}


def _q(a: np.ndarray, qs=(5, 25, 50, 75, 95)) -> dict:
    return {f"p{q}": round(float(np.percentile(a, q)), 1) for q in qs}


def _box(sums: Dict[str, float], n: int) -> dict:
    m = {k: v / n for k, v in sums.items()}
    return {
        "plays": round(m["plays"], 1), "pass_att": round(m["att"], 1), "comp_pct": round(100 * sums["comp"] / max(sums["att"], 1), 1),
        "pass_yds": round(m["pyds"], 1), "rush_att": round(m["rush"], 1), "rush_yds": round(m["ryds"], 1),
        "yds_per_rush": round(sums["ryds"] / max(sums["rush"], 1), 2), "sacks_taken": round(m["sacks"], 2), "interceptions": round(m["ints"], 2),
        "fumbles_lost": round(m["fum"], 2), "turnovers": round(m["ints"] + m["fum"], 2), "timeouts_used": round(m["tos"], 2), "penalties": round(m["pen"], 2),
        "penalty_yds": round(m["pen_yds"], 1), "first_downs": round(m["fd"], 1), "tds": round(m["td"], 2),
        "fg_made": round(m["fgm"], 2), "fg_att": round(m["fga"], 2), "punts": round(m["punts"], 2), "drives": round(m["drives"], 2),
        "third_down_pct": round(100 * sums["t3c"] / max(sums["t3a"], 1), 1), "red_zone_trips": round(m["rz_trips"], 2),
        "red_zone_td_pct": round(100 * sums["rz_td"] / max(sums["rz_trips"], 1), 1), "explosive_plays": round(m["expl"], 2),
        "time_of_possession_min": round(m["top"] / 60.0, 1),
    }


METHOD = {
    "model": "drive-by-drive / play-by-play Monte Carlo (nfl_drive_sim.py): down-distance-field-position-clock state, QB/team/opponent effects",
    "trained_on": "nflverse play-by-play 2023-2026, in-season weighted",
    "validation": "out of sample on 2025: margin MAE 10.57 vs 11.05 naive, Brier 0.2347 vs 0.2500 coin-flip",
    "betting_lines_used": False,
    "parameter_uncertainty": "games are split evenly across 24 bootstrap parameter sets; p_home_win_spread shows how much the answer moves between them",
}
RELIABILITY = [
    "Output is a probability model of the game, not a price: compare to the market yourself; no odds were read.",
    "The 2025 out-of-sample edge over a naive baseline is modest (Brier 0.2347 vs 0.2500); treat 5-point probability differences as noise.",
    "QB effects are modelled (low-sample QBs get a shrunk prior); other injuries are NOT individually measurable from play-by-play and are not adjusted for.",
    "Weather, coaching changes, trades and in-week news after the last params build are not captured.",
    "Single-game variance dominates: the margin sd is ~13 points; a 70% side still loses 3 games in 10.",
]
INJURY_NOTE = ("QB absences are modelled (the starting QB is chosen from the ESPN depth chart skipping Out/IR/Doubtful players; a low-sample QB gets a shrunk prior). "
               "Other absences are NOT individually measurable from play-by-play (they are only embedded in recent team form) and no effect size is applied to them.")


_CAL = Path(__file__).resolve().parent.parent / "data" / "sim_calibration.json"


def _tilt_total(H, A, OT, BOOT, seed):
    """Corrige el sesgo medido del simulador en el total pregame (walk-forward 2024-25: real - sim = +3.3 pts, SE 0.7). Remuestrea las simulaciones con pesos exp(lam*T)
    hasta que el total medio suba `total_shift` (bisecccion en lam); conserva marcadores enteros y la forma. No aplica en vivo (start != None)."""
    try:
        shift = float(json.loads(_CAL.read_text()).get("total_shift", 0.0))
    except Exception:
        return H, A, OT, BOOT
    if abs(shift) < 0.05:
        return H, A, OT, BOOT
    T = (H + A).astype(float); Tc = T - T.mean(); target = shift
    lo, hi = -0.5, 0.5
    for _ in range(60):
        lam = (lo + hi) / 2; w = np.exp(lam * Tc); m = float((w * Tc).sum() / w.sum())
        lo, hi = (lam, hi) if m < target else (lo, lam)
    w = np.exp(lam * Tc); w /= w.sum()
    idx = np.random.default_rng(int(seed) + 12345).choice(len(H), size=len(H), p=w)
    return H[idx], A[idx], OT[idx], BOOT[idx]


def _run(par, nds, home, away, qbh, qba, n, neutral, seed, avail=None, start=None) -> dict:
    boots = par.get("boots") or [par["eff"]]
    per = max(-(-n // len(boots)), 1)      # ceil: never fewer than n games
    H, A, OT, BOOT = [], [], [], []
    sums = [Counter(), Counter()]
    drv = [Counter(), Counter()]
    qpts = np.zeros((2, 5))
    scores = Counter()
    for b, eff in enumerate(boots):
        g = nds.GameSim(par, home, away, qbh, qba, eff=eff, seed=seed * 1000 + b, neutral=neutral, avail=avail)
        for _ in range(per):
            o = g.play_game(start=start)
            h, a = o["score"]
            H.append(h)
            A.append(a)
            OT.append(o["ot"])
            BOOT.append(b)
            scores[(h, a)] += 1
            for s in (0, 1):
                st = o["stat"][s]
                for k in _SUM_KEYS:
                    sums[s][k] += st.get(k, 0)
            prev = (int(start["score"][0]), int(start["score"][1])) if start and start.get("score") else (0, 0)      # live: the score already on the board is not points of the first drive's quarter
            for d in o["drives"]:
                tm = 0 if d["team"] == home else 1
                drv[tm][_DRIVE_GROUPS.get(d["result"], d["result"])] += 1
                qi = min(max(int(d.get("q_end", 4)), 1), 5) - 1
                sc = d["score"]
                qpts[0, qi] += sc[0] - prev[0]
                qpts[1, qi] += sc[1] - prev[1]
                prev = sc
    H, A, OT, BOOT = np.array(H), np.array(A), np.array(OT), np.array(BOOT)
    if start is None:
        H, A, OT, BOOT = _tilt_total(H, A, OT, BOOT, seed)
    N = len(H)
    M = H - A
    T = H + A
    pw = (M > 0) + 0.5 * (M == 0)
    per_boot = [float(pw[BOOT == b].mean()) for b in range(len(boots))]
    buckets = {"home_by_1_3": ((M >= 1) & (M <= 3)), "home_by_4_7": ((M >= 4) & (M <= 7)), "home_by_8_14": ((M >= 8) & (M <= 14)), "home_by_15_plus": M >= 15,
               "away_by_1_3": ((M <= -1) & (M >= -3)), "away_by_4_7": ((M <= -4) & (M >= -7)), "away_by_8_14": ((M <= -8) & (M >= -14)), "away_by_15_plus": M <= -15,
               "tie": M == 0}
    res = {
        "n_games": int(N), "n_param_sets": len(boots),
        "p_home_win": round(float(pw.mean()), 4), "p_away_win": round(float(1 - pw.mean()), 4), "p_tie": round(float((M == 0).mean()), 4),
        "p_home_win_spread": {"min": round(min(per_boot), 3), "p10": round(float(np.percentile(per_boot, 10)), 3), "median": round(float(np.median(per_boot)), 3),
                              "p90": round(float(np.percentile(per_boot, 90)), 3), "max": round(max(per_boot), 3), "sd": round(float(np.std(per_boot)), 3)},
        "ot_rate": round(float(OT.mean()), 4),
        "score": {"home": {"mean": round(float(H.mean()), 1), "median": float(np.median(H)), "p10": float(np.percentile(H, 10)), "p90": float(np.percentile(H, 90))},
                  "away": {"mean": round(float(A.mean()), 1), "median": float(np.median(A)), "p10": float(np.percentile(A, 10)), "p90": float(np.percentile(A, 90))}},
        "margin_home_minus_away": {"mean": round(float(M.mean()), 2), "sd": round(float(M.std()), 2), **_q(M)},
        "total": {"mean": round(float(T.mean()), 1), "sd": round(float(T.std()), 2), **_q(T)},
        "margin_pmf": {str(m): round(float((M == m).mean()), 5) for m in range(-45, 46)},       # P(margen local-visita = m): para pricear CUALQUIER linea alterna
        "margin_buckets": {k: round(float(v.mean()), 4) for k, v in buckets.items()},
        "top_scores": [{"home": h, "away": a, "p": round(c / N, 4)} for (h, a), c in scores.most_common(8)],
        "box_stats": {"home": _box(sums[0], N), "away": _box(sums[1], N)},
        "drive_outcomes": {side: {k: round(v / max(sum(drv[i].values()), 1), 4) for k, v in sorted(drv[i].items(), key=lambda kv: -kv[1])}
                           for i, side in enumerate(("home", "away"))},
        "_M": M, "_T": T,
        "points_by_quarter": {side: {("Q1", "Q2", "Q3", "Q4", "OT")[q]: round(float(qpts[i, q] / N), 2) for q in range(5)} for i, side in enumerate(("home", "away"))},
    }
    return res


def simulate_matchup(home: str, away: str, qb_home: Optional[str] = None, qb_away: Optional[str] = None, n: int = 2400,
                     neutral: Optional[bool] = None, seed: int = 0, use_espn: bool = True, use_lineup: bool = True, return_arrays: bool = False, start: Optional[dict] = None) -> dict:
    """Never raises: returns {"status":"ERROR",...} on a bad request."""
    try:
        h, a = team_code(home), team_code(away)
        if not h or not a:
            return {"status": "ERROR", "error": f"unknown or ambiguous team: home={home!r} -> {h}, away={away!r} -> {a}"}
        if h == a:
            return {"status": "ERROR", "error": "home and away are the same team"}
        n = int(min(max(int(n), 200), 20000))
        key = (h, a, qb_home, qb_away, n, neutral, seed, use_espn, use_lineup, return_arrays, json.dumps(start, sort_keys=True, default=str) if start else None)
        hit = _RES.get(key)
        if hit and _CLOCK() - hit[0] < RES_TTL:
            return {**hit[1], "cached": True}
        nds, par = _load()
        ctx = espn_context(h, a) if use_espn else {"available": False, "notes": ["ESPN context disabled for this call"]}
        ev = ctx.get("event") or {}
        injuries = ctx.get("injuries") or []
        neu = bool(neutral) if neutral is not None else bool(ev.get("neutral", False))
        qh = choose_qb(par, h, qb_home, (ctx.get("depth_qbs") or {}).get(h), injuries)
        qa = choose_qb(par, a, qb_away, (ctx.get("depth_qbs") or {}).get(a), injuries)
        lineup, avail = {}, None
        if use_lineup:                       # starters missing vs each team's last game (injury, retirement, trade, benching) — measured effects, see docs
            try:
                import nfl_availability as av
                lineup = av.current_availability([h, a], injuries)
                strip = lambda t: {k: v for k, v in (lineup.get(t, {}).get("counts") or {}).items() if k != "qb_lost"}      # the QB is modelled separately
                avail = {"home": strip(h), "away": strip(a)}
            except Exception as e:
                lineup, avail = {"error": repr(e)[:160]}, None
        t0 = time.time()
        res = _run(par, nds, h, a, qh["id"] or "UNK_HOME_QB", qa["id"] or "UNK_AWAY_QB", n, neu, seed, avail, start)
        arrays = (res.pop("_M"), res.pop("_T"))                       # arreglos crudos (margen local-visita, total): solo si se piden (SGP); nunca viajan por la API
        warnings = [q["warning"] for q in (qh, qa) if q.get("warning")]
        inj = [i for i in injuries if i.get("team") in (h, a)]
        out = {
            "status": "OK", "home": h, "away": a, **res,
            "neutral_site": neu, "neutral_source": "request" if neutral is not None else ("espn" if ev else "default_false"),
            "qbs": {"home": qh, "away": qa},
            "lineup": {t: {"missing_starters_vs_last_game": {k: int(v) for k, v in (lineup.get(t, {}).get("counts") or {}).items() if v},
                           "detail": lineup.get(t, {}).get("detail", {}), "injury_report_week": lineup.get(t, {}).get("injury_report_week")} for t in (h, a)} if lineup and "error" not in lineup else lineup,
            "lineup_applied": avail is not None,
            "injuries": {"items": inj, "qb_items": [i for i in inj if i.get("pos") == "QB"], "note": INJURY_NOTE},
            "context": {"espn_available": bool(ctx.get("available")), "kickoff": ev.get("kickoff"), "indoor": ev.get("indoor"), "event_id": ev.get("event_id"),
                        "notes": ctx.get("notes", [])},
            "method": METHOD, "reliability_notes": RELIABILITY, "warnings": warnings,
            "params_built": par.get("built"), "runtime_s": round(time.time() - t0, 2),
        }
        if return_arrays:
            out["_arrays"] = arrays
        _RES[key] = (_CLOCK(), out)
        return out
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


def simulate_slate(n_per_game: int = 600) -> dict:
    try:
        n_per_game = int(min(max(int(n_per_game), 200), 5000))
        key = ("slate", n_per_game)
        hit = _RES.get(key)
        if hit and _CLOCK() - hit[0] < RES_TTL:
            return {**hit[1], "cached": True}
        events = [e for e in scoreboard_events() if e["home"] and e["away"]]
        _load()
        # warm the ESPN caches concurrently (network bound), then simulate sequentially (CPU bound)
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda e: espn_context(e["home"], e["away"]), events))
        games = []
        for e in events:
            r = simulate_matchup(e["home"], e["away"], n=n_per_game)
            if r.get("status") != "OK":
                games.append({"home": e["home"], "away": e["away"], "status": "ERROR", "error": r.get("error")})
                continue
            games.append({"home": e["home"], "away": e["away"], "kickoff": e.get("kickoff"), "game_status": e.get("status"), "neutral_site": r["neutral_site"],
                          "p_home_win": r["p_home_win"], "p_away_win": r["p_away_win"], "mean_home": r["score"]["home"]["mean"], "mean_away": r["score"]["away"]["mean"],
                          "margin_mean": r["margin_home_minus_away"]["mean"], "total_mean": r["total"]["mean"],
                          "qbs": {"home": r["qbs"]["home"].get("name"), "away": r["qbs"]["away"].get("name")},
                          "qb_low_sample": {"home": r["qbs"]["home"]["low_sample"], "away": r["qbs"]["away"]["low_sample"]},
                          "warnings": r["warnings"], "n_games": r["n_games"]})
        out = {"status": "OK", "n_per_game": n_per_game, "n_events": len(events), "games": games, "method": METHOD, "reliability_notes": RELIABILITY}
        if not events:
            out["note"] = "no NFL games on the ESPN scoreboard (offseason or ESPN unavailable)"
        _RES[key] = (_CLOCK(), out)
        return out
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


if __name__ == "__main__":
    import sys
    r = simulate_matchup(sys.argv[1], sys.argv[2], n=int(sys.argv[3]) if len(sys.argv) > 3 else 1200)
    print(json.dumps(r, indent=1, default=str)[:4000])


def simulate_quarters(home: str, away: str, n: int = 6000, qb_home=None, qb_away=None, seed: int = 7, use_espn: bool = True, start=None) -> dict:
    """Simula n juegos con los MISMOS QB, lesiones y parametros que simulate_matchup, pero devuelve el marcador acumulado al final de cada cuarto (reglamentario) y el final.
    -> {"status","cum": array (n, 8) = [h1,a1,h2,a2,h3,a3,h4,a4], "final": array (n, 2), "ot": array (n,)}. Sirve para mercados de mitades, cuartos, 1x2 reglamentario, OT."""
    try:
        h, a = team_code(home), team_code(away)
        nds, par = _load()
        ctx = espn_context(h, a) if use_espn else {"available": False}
        ev = ctx.get("event") or {}; injuries = ctx.get("injuries") or []
        neu = bool(ev.get("neutral", False))
        qh = choose_qb(par, h, qb_home, (ctx.get("depth_qbs") or {}).get(h), injuries); qa = choose_qb(par, a, qb_away, (ctx.get("depth_qbs") or {}).get(a), injuries)
        avail = None
        try:
            import nfl_availability as av
            lineup = av.current_availability([h, a], injuries)
            strip = lambda t: {k: v for k, v in (lineup.get(t, {}).get("counts") or {}).items() if k != "qb_lost"}
            avail = {"home": strip(h), "away": strip(a)}
        except Exception:
            avail = None
        boots = par.get("boots") or [par["eff"]]
        per = max(-(-int(n) // len(boots)), 1)
        cum, fin, ots = [], [], []
        for b, eff in enumerate(boots):
            g = nds.GameSim(par, h, a, qh["id"] or "UNK_HOME_QB", qa["id"] or "UNK_AWAY_QB", eff=eff, seed=seed * 1000 + b, neutral=neu, avail=avail)
            for _ in range(per):
                o = g.play_game(start=start)
                row = []
                for k in (1, 2, 3, 4):
                    sc = (0, 0)
                    for d in o["drives"]:
                        if d["q_end"] <= k: sc = tuple(d["score"])
                    row += list(sc)
                cum.append(row); fin.append(list(o["score"])); ots.append(int(o["ot"]))
        return {"status": "OK", "home": h, "away": a, "cum": np.array(cum, float), "final": np.array(fin, float), "ot": np.array(ots), "qbs": {"home": qh.get("name"), "away": qa.get("name")}}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}
