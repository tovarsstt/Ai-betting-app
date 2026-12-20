"""
Caveman Edge API — port 8001
Unified model server for NBA, WNBA, NFL, MLB, Tennis, Soccer.
Spawned automatically by server.ts on startup.

POST /predict  {"sport","home_team","away_team","spread","home_odds","away_odds"}
GET  /health
GET  /teams/{sport}
"""
import json, pickle, re, unicodedata
import numpy as np
from pathlib import Path
from typing import Optional
from scipy.stats import norm, poisson as sp_poisson
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

import failure_modes as fmod
import narrative as nv
import soccer_markets as sm
import poisson_model as pm
import poisson_regression as psreg
import ufc_markets as um
import chaos_engine as ce
import staking as stk
import tennis_live as tlive
import soccer_live as slive
import game_weather as gwx
import sofascore as sofa
import player_props as props
import team_off_def as tod
import mlb_game_model as mgm
import volleyball_model as vbm
import lmb_model as lmbm
import cricket_model as ckm
import tennis_games_model as tgm
import linemate as lmt
import betting_insider as tbi
import flashscore as fscore
import market_context as mctx
import win_simulator as wsim
import tennis_scanner as tsc
import period_model as pmod
import club_form as cform
import team_style as tstyle
import tennis_style as tnstyle
import pace_profile as pace
import f1_style as f1
import model_gate as gate
import nfl_week1_prior as nflw1
import line_shop as lshop
from typing import List

BASE = Path(__file__).parent.parent / "data"
app = FastAPI(title="Caveman Edge API", version="2.0")
try:                                                   # engine v2 / per-sport registry / forward ledger (scripts/engine_router.py)
    from engine_router import router as _engine_router
    app.include_router(_engine_router)
except Exception as _e:                                # never take the main API down
    print(f"[EdgeAPI] engine_router not mounted: {_e!r}")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BUNDLES: dict = {}
ALL_RATINGS: dict = {}
RATINGS_META: dict = {}   # freshness stamps (ratings_meta.json) — flag stale ranks
TENNIS_FORM: dict = {}   # H2H / form / psych / clutch — built by fetch_tennis_form.py
TENNIS_SERVE: dict = {}  # ATP+WTA serve/break-point stats — built by fetch_tennis_serve_stats.py
SOCCER_FORM: dict = {}   # national-team form / goals / H2H — built by fetch_soccer_form.py
WNBA_FORM: dict = {}     # form / rest / B2B / H2H — built by fetch_wnba_form.py
WNBA_BOXSCORE_FORM: dict = {}  # shooting/rebounding efficiency — built by fetch_wnba_boxscores.py, DISPLAY ONLY (no backtest yet, see module docstring)
INTL_SOCCER_RATINGS: dict = {}  # data-fit national-team attack/defense/eigen — fit_soccer_ratings.py
CLUB_SOCCER_RATINGS: dict = {}  # data-fit big-5-league club attack/defense/eigen — fit_club_ratings.py
SIGMA = {"NBA": 11.5, "WNBA": 9.5, "NFL": 13.5, "MLB": 3.0, "TENNIS": 30.0, "SOCCER": 2.0, "Tennis": 30.0, "Soccer": 2.0}


def _intl_lambdas(home: str, away: str, neutral: bool):
    """
    (lambda_home, lambda_away) from the Poisson-regression national-team fit
    (fit_soccer_ratings.py — real match data, not a hand-tuned heuristic).
    Returns None if either team is missing from the fit (never invents one).
    """
    teams = INTL_SOCCER_RATINGS.get("teams", {})
    h, a = teams.get(home), teams.get(away)
    if not h or not a or h.get("attack") is None or a.get("attack") is None:
        return None
    mu = INTL_SOCCER_RATINGS.get("mu", 0.0)
    home_adv = 0.0 if neutral else INTL_SOCCER_RATINGS.get("home_advantage", 0.0)
    lh = float(np.exp(mu + home_adv + h["attack"] - a["defense"]))
    la = float(np.exp(mu + a["attack"] - h["defense"]))
    return max(0.15, lh), max(0.15, la)


# ── Rule 19: MEASURED per-league model skill (code, not prose) ───────────────
# Written by scripts/soccer_backtest.py --> data/soccer/model_skill.json. A league
# whose walk-forward accuracy does not beat the always-home baseline by more than
# noise has NO demonstrated skill, and the engine must say so instead of printing
# a confident 1X2 number. Premier League currently fails this test (.4483 vs a
# .4355 baseline on n=290 — inside one standard error).
_SKILL_FILE = BASE / "soccer" / "model_skill.json"
CLUB_MODEL_SKILL: dict = {}


def load_model_skill() -> dict:
    global CLUB_MODEL_SKILL
    try:
        with open(_SKILL_FILE) as f:
            CLUB_MODEL_SKILL = json.load(f)
    except Exception:
        CLUB_MODEL_SKILL = {}
    return CLUB_MODEL_SKILL


def league_skill(league: Optional[str]) -> Optional[dict]:
    """Measured skill for one league, or None when we've never backtested it.
    None means UNKNOWN — it must never be read as 'fine'."""
    if not league:
        return None
    lg = (CLUB_MODEL_SKILL.get("leagues") or {}).get(league)
    if not lg:
        return None
    return {
        "league": league,
        "accuracy": lg.get("accuracy"),
        "baseline": CLUB_MODEL_SKILL.get("always_home_baseline"),
        "edge_vs_baseline": lg.get("edge_vs_baseline"),
        "n_games": lg.get("n"),
        "skill_demonstrated": bool(lg.get("beats_baseline")),
        "measured_from": CLUB_MODEL_SKILL.get("window_from"),
        "warning": (None if lg.get("beats_baseline") else
                    f"1X2 model shows NO demonstrated skill in {league} "
                    f"({lg.get('accuracy')} vs {CLUB_MODEL_SKILL.get('always_home_baseline')} "
                    f"always-home baseline, n={lg.get('n')}) — do not lead a ticket with a "
                    f"model side here; defer to market and take derivatives/props instead"),
    }


# ── Club name resolution ─────────────────────────────────────────────────────
# The fitted ratings key off football-data.co.uk's ABBREVIATED names ("Espanol",
# "Ath Madrid", "Sociedad"), but every caller — the odds feed, the UI, the user —
# writes the real name. A miss did not error: it fell through to the hand-tuned
# heuristic and produced a confident-looking garbage price. Found 2026-08-21
# pricing Espanyol v Real Madrid, where the heuristic read Madrid 83.7% away.
#
# Matching is: exact, then accent/punctuation-normalised, then a curated alias,
# then a UNIQUE token-subset match. Ambiguity refuses rather than guessing —
# attaching the wrong club's ratings to a bet is worse than having no opinion.
_CLUB_ALIASES = {
    # Germany (2026-11-09: ESPN names for promoted sides that were skipped as unmapped)
    "fc cologne": "FC Koln", "1. fc koln": "FC Koln", "1. fc köln": "FC Koln", "fc köln": "FC Koln", "koln": "FC Koln", "cologne": "FC Koln",
    # Spain
    "espanyol": "Espanol", "rcd espanyol": "Espanol",
    "atletico madrid": "Ath Madrid", "atletico de madrid": "Ath Madrid",
    "atlético madrid": "Ath Madrid", "club atletico de madrid": "Ath Madrid",
    "athletic bilbao": "Ath Bilbao", "athletic club": "Ath Bilbao",
    "athletic": "Ath Bilbao", "ath bilbao": "Ath Bilbao",
    "real sociedad": "Sociedad", "rayo vallecano": "Vallecano",
    "real betis": "Betis", "celta vigo": "Celta", "rc celta": "Celta",
    "deportivo la coruna": "Dep. A Coruna", "deportivo": "Dep. A Coruna",
    "racing santander": "Santander", "real oviedo": "Oviedo",
    "real valladolid": "Valladolid", "ud las palmas": "Las Palmas",
    "cd leganes": "Leganes", "ud almeria": "Almeria",
    # England
    "manchester united": "Man United", "man utd": "Man United",
    "manchester city": "Man City", "newcastle united": "Newcastle",
    "tottenham": "Tottenham", "tottenham hotspur": "Tottenham",
    "wolverhampton": "Wolves", "wolverhampton wanderers": "Wolves",
    "nottingham forest": "Nott'm Forest", "brighton": "Brighton",
    "brighton & hove albion": "Brighton", "west ham united": "West Ham",
    "leeds united": "Leeds", "sheffield united": "Sheffield United",
    # Italy
    "internazionale": "Inter", "inter milan": "Inter", "ac milan": "Milan",
    "as roma": "Roma", "ss lazio": "Lazio", "juventus fc": "Juventus",
    "napoli": "Napoli", "hellas verona": "Verona",
    # Germany
    "bayern munich": "Bayern Munich", "bayern munchen": "Bayern Munich",
    "borussia dortmund": "Dortmund", "bayer leverkusen": "Leverkusen",
    "borussia monchengladbach": "M'gladbach", "eintracht frankfurt": "Ein Frankfurt",
    "rb leipzig": "RB Leipzig", "vfb stuttgart": "Stuttgart",
    "werder bremen": "Werder Bremen", "vfl wolfsburg": "Wolfsburg",
    # France
    "paris saint-germain": "Paris SG", "psg": "Paris SG",
    "paris saint germain": "Paris SG", "olympique marseille": "Marseille",
    "olympique lyonnais": "Lyon", "as monaco": "Monaco",
    "lille osc": "Lille", "stade rennais": "Rennes", "ogc nice": "Nice",
}

_CLUB_NOISE = re.compile(r"\b(fc|afc|cf|sc|ac|ud|cd|rc|rcd|ss|as|vfb|vfl|club|de|the)\b")

# Reverse of _CLUB_ALIASES: canonical fitted name (football-data.co.uk's
# abbreviated convention, e.g. "Ath Madrid") -> the human-friendly phrases
# that resolve to it. resolve_club() already uses this for pricing; the
# /club-ratings UI endpoint needs the same table so a search for "Atletico
# Madrid" finds "Ath Madrid" instead of silently coming up empty (found
# 2026-09-09: a real UCL matchup showed no Opponent Defensive Rank for
# Atletico purely because the display endpoint skipped this alias step).
_REVERSE_CLUB_ALIASES: dict[str, list[str]] = {}
for _alias_phrase, _canonical in _CLUB_ALIASES.items():
    _REVERSE_CLUB_ALIASES.setdefault(_canonical, []).append(_alias_phrase)


def _norm_club(name: str) -> str:
    """Lowercase, strip accents, drop punctuation and club-noise words."""
    s = unicodedata.normalize("NFKD", (name or "").lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = _CLUB_NOISE.sub(" ", s)
    return " ".join(s.split())


def resolve_club(name: str, teams: dict):
    """The rated team this name refers to, or None. Never a best guess."""
    if not name or not teams:
        return None
    if name in teams:
        return name
    # Alias lookup happens on BOTH the raw-lowered name and the noise-stripped
    # one. "Athletic Club" normalises to "athletic" because `club` is a noise
    # word, which silently defeated its own alias entry (found 2026-08-22 when
    # ESPN's "Athletic Club" would not map to "Ath Bilbao").
    plain = " ".join(re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower()).split())
    for key in (plain, _norm_club(name)):
        alias = _CLUB_ALIASES.get(key)
        if alias and alias in teams:
            return alias
    target = _norm_club(name)
    if not target:
        return None
    forms = {t: _norm_club(t) for t in teams}
    exact = [t for t, f in forms.items() if f == target]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None                      # genuinely ambiguous — refuse
    tt = set(target.split())
    subset = [t for t, f in forms.items()
              if tt and (tt <= set(f.split()) or set(f.split()) <= tt)]
    return subset[0] if len(subset) == 1 else None


def _club_lambdas(home: str, away: str, neutral: bool):
    """
    (lambda_home, lambda_away) from the Poisson-regression CLUB-league fit
    (fit_club_ratings.py — big-5 domestic leagues, real match data). Fit is
    PER LEAGUE (see fit_club_ratings.py docstring for why), so both teams
    must resolve to the SAME league's pool — cross-league attack/defense
    values aren't on a comparable scale. Returns (lambdas, league_name) or
    (None, None) if no single league has both teams (never invents one).
    """
    for league, data in (CLUB_SOCCER_RATINGS.get("leagues") or {}).items():
        teams = data.get("teams", {})
        hk, ak = resolve_club(home, teams), resolve_club(away, teams)
        h, a = (teams.get(hk) if hk else None), (teams.get(ak) if ak else None)
        if not h or not a or h.get("attack") is None or a.get("attack") is None:
            continue
        mu = data.get("mu", 0.0)
        home_adv = 0.0 if neutral else data.get("home_advantage", 0.0)
        lh = float(np.exp(mu + home_adv + h["attack"] - a["defense"]))
        la = float(np.exp(mu + a["attack"] - h["defense"]))
        return (max(0.15, lh), max(0.15, la)), league
    return None, None

@app.on_event("startup")
def load_all():
    for sport in ["nba", "wnba", "nfl", "mlb", "tennis", "soccer"]:
        p = BASE / f"edge_model_{sport}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                BUNDLES[sport.upper()] = pickle.load(f)
    if (BASE / "all_ratings.json").exists():
        with open(BASE / "all_ratings.json") as f:
            ALL_RATINGS.update(json.load(f))
    # Sanitize NaN values from training output — they poison predictions and
    # crash JSON serialization. A field with NaN is treated as missing.
    for sport_key, teams_map in list(ALL_RATINGS.items()):
        if isinstance(teams_map, dict):
            ALL_RATINGS[sport_key] = {
                team: {k: v for k, v in (ratings or {}).items()
                       if not (isinstance(v, float) and v != v)}
                for team, ratings in teams_map.items()
            }
    if (BASE / "mlb_ratings.json").exists():
        with open(BASE / "mlb_ratings.json") as f:
            ALL_RATINGS["MLB"] = json.load(f)
    load_model_skill()
    load_totals_validation()
    if (BASE / "ratings_meta.json").exists():
        with open(BASE / "ratings_meta.json") as f:
            RATINGS_META.update(json.load(f))
    if (BASE / "soccer" / "international_ratings.json").exists():
        with open(BASE / "soccer" / "international_ratings.json") as f:
            INTL_SOCCER_RATINGS.update(json.load(f))
    if (BASE / "soccer" / "club_ratings.json").exists():
        with open(BASE / "soccer" / "club_ratings.json") as f:
            CLUB_SOCCER_RATINGS.update(json.load(f))
    if (BASE / "tennis_form.json").exists():
        with open(BASE / "tennis_form.json") as f:
            TENNIS_FORM.update(json.load(f))
    if (BASE / "tennis_serve.json").exists():
        with open(BASE / "tennis_serve.json") as f:
            TENNIS_SERVE.update(json.load(f))
    if (BASE / "soccer_form.json").exists():
        with open(BASE / "soccer_form.json") as f:
            SOCCER_FORM.update(json.load(f))
    if (BASE / "wnba_form.json").exists():
        with open(BASE / "wnba_form.json") as f:
            WNBA_FORM.update(json.load(f))
    if (BASE / "wnba_boxscore_form.json").exists():
        with open(BASE / "wnba_boxscore_form.json") as f:
            WNBA_BOXSCORE_FORM.update(json.load(f))
    nfp = len((TENNIS_FORM.get("players") or {}))
    nts = len((TENNIS_SERVE.get("players") or {}))
    nsf = len((SOCCER_FORM.get("teams") or {}))
    ncr = sum(len(l.get("teams", {})) for l in (CLUB_SOCCER_RATINGS.get("leagues") or {}).values())
    nwf = len((WNBA_FORM.get("teams") or {}))
    print(f"[EdgeAPI] {len(BUNDLES)} models: {list(BUNDLES.keys())} | "
          f"tennis {nfp} (serve {nts} ATP) | soccer {nsf} (club {ncr}) | wnba {nwf}")

# ── Team resolution ───────────────────────────────────────────────────────────
NBA_IDS = {
    "atlanta hawks":1610612737,"boston celtics":1610612738,"brooklyn nets":1610612751,
    "charlotte hornets":1610612766,"chicago bulls":1610612741,"cleveland cavaliers":1610612739,
    "dallas mavericks":1610612742,"denver nuggets":1610612743,"detroit pistons":1610612765,
    "golden state warriors":1610612744,"houston rockets":1610612745,"indiana pacers":1610612754,
    "la clippers":1610612746,"los angeles clippers":1610612746,"los angeles lakers":1610612747,
    "memphis grizzlies":1610612763,"miami heat":1610612748,"milwaukee bucks":1610612749,
    "minnesota timberwolves":1610612750,"new orleans pelicans":1610612740,"new york knicks":1610612752,
    "oklahoma city thunder":1610612760,"orlando magic":1610612753,"philadelphia 76ers":1610612755,
    "phoenix suns":1610612756,"portland trail blazers":1610612757,"sacramento kings":1610612758,
    "san antonio spurs":1610612759,"toronto raptors":1610612761,"utah jazz":1610612762,
    "washington wizards":1610612764,
    "hawks":1610612737,"celtics":1610612738,"nets":1610612751,"hornets":1610612766,
    "bulls":1610612741,"cavs":1610612739,"cavaliers":1610612739,"mavs":1610612742,
    "mavericks":1610612742,"nuggets":1610612743,"pistons":1610612765,"warriors":1610612744,
    "gsw":1610612744,"rockets":1610612745,"pacers":1610612754,"clippers":1610612746,
    "lakers":1610612747,"grizzlies":1610612763,"heat":1610612748,"bucks":1610612749,
    "timberwolves":1610612750,"twolves":1610612750,"pelicans":1610612740,"knicks":1610612752,
    "thunder":1610612760,"okc":1610612760,"magic":1610612753,"76ers":1610612755,
    "sixers":1610612755,"suns":1610612756,"blazers":1610612757,"kings":1610612758,
    "spurs":1610612759,"raptors":1610612761,"jazz":1610612762,"wizards":1610612764,
}

def resolve_nba_id(name: str):
    k = name.lower().strip()
    if k in NBA_IDS: return str(NBA_IDS[k])
    for alias, tid in NBA_IDS.items():
        if k in alias or alias in k: return str(tid)
    return None

def get_ratings(sport: str, name: str) -> dict:
    su = sport.upper()
    # all_ratings.json uses mixed-case keys ("Tennis", "Soccer") — find case-insensitively
    src = ALL_RATINGS.get(su) or next(
        (v for k, v in ALL_RATINGS.items() if k.upper() == su), {}
    )
    if su in ("NBA", "WNBA"):
        tid = resolve_nba_id(name)
        r = src.get(tid or "", {})
        return r or {"off_rtg":114.0,"def_rtg":114.0,"net_rtg":0.0,"pace":100.0,"ts_pct":0.565}
    k = name.strip()
    if k in src: return src[k]
    kl = k.lower()
    for ck, cv in src.items():
        if kl in ck.lower() or ck.lower() in kl: return cv
    # Surname-first names defeat substring matching entirely: the feed writes
    # "Wang Xiyu" and a book writes "Xiyu Wang" — neither contains the other, so
    # the lookup missed and the whole match returned NO_DATA (found 2026-08-19 on
    # a real Keys/Wang ticket). Same family as the H2H surname bug. Token-SET
    # equality is order-insensitive but still exact, so it cannot invent a match
    # between two different players.
    kt = set(kl.replace(",", " ").split())
    if len(kt) > 1:
        for ck, cv in src.items():
            if kt == set(ck.lower().replace(",", " ").split()):
                return cv
    # "Surname X." — the format tennis-data.co.uk and most books/feeds use
    # ("Sinner J.", "Tiafoe F."). Neither substring nor token-set matching can
    # reach it, so the engine returned NO_DATA and had no opinion on a match it
    # could price perfectly (found 2026-08-21 while backtesting). Match on
    # surname + first initial, and only when EXACTLY one player fits — two
    # players sharing both is a refusal, not a coin toss.
    if su == "TENNIS":
        toks = [t for t in kl.replace(",", " ").replace(".", " ").split() if t]
        if len(toks) >= 2 and len(toks[-1]) == 1:
            surname, initial = " ".join(toks[:-1]), toks[-1]
            hits = []
            for ck, cv in src.items():
                parts = ck.lower().split()
                if len(parts) < 2:
                    continue
                # Stored "First Surname" (most players) OR "Surname First"
                # (surname-first names like "Wang Xiyu"). Try both readings and
                # insist on a UNIQUE hit across both — ambiguity is a refusal.
                if (" ".join(parts[1:]) == surname and parts[0][:1] == initial) or \
                   (parts[0] == surname and parts[1][:1] == initial):
                    hits.append(cv)
            if len(hits) == 1:
                return hits[0]
    defaults = {
        "NFL":    {"ppg":22.5,"pag":22.5,"net":0.0},
        "MLB":    {"rs":4.5,"ra":4.5,"net":0.0},
        "Soccer": {"attack":1.4,"defense":1.2},
        "Tennis": {"rank":100},
    }
    return defaults.get(su, {})

# ── Feature builders ──────────────────────────────────────────────────────────
def feats_nba(h, a, la=114.0, ha=2.8):
    pa = (h.get("pace",100) + a.get("pace",100)) / 2
    fm = ((h.get("off_rtg",la)*a.get("def_rtg",la)/la - a.get("off_rtg",la)*h.get("def_rtg",la)/la) * (pa/100) + ha)
    return [h.get("off_rtg",la)-a.get("off_rtg",la), h.get("def_rtg",la)-a.get("def_rtg",la),
            h.get("net_rtg",0)-a.get("net_rtg",0), pa,
            h.get("off_rtg",la)-a.get("def_rtg",la), a.get("off_rtg",la)-h.get("def_rtg",la),
            h.get("ts_pct",0.565)-a.get("ts_pct",0.565), ha, fm,
            h.get("off_rtg",la), h.get("def_rtg",la), a.get("off_rtg",la), a.get("def_rtg",la)]

def feats_nfl(h, a):
    hp,ap,hpa,apa = h.get("ppg",22.5),a.get("ppg",22.5),h.get("pag",22.5),a.get("pag",22.5)
    return [hp,hpa,ap,apa,hp-ap,hpa-apa,hp-apa,ap-hpa,2.5]

def feats_mlb(h, a):
    hrs,hra,ars,ara = h.get("rs",4.5),h.get("ra",4.5),a.get("rs",4.5),a.get("ra",4.5)
    return [hrs,hra,ars,ara,hrs-ars,hra-ara,hrs-ara,ars-hra,0.15]

def feats_soccer(h, a):
    ha,hd,aa,ad = h.get("attack",1.4),h.get("defense",1.2),a.get("attack",1.4),a.get("defense",1.2)
    return [ha,hd,aa,ad,ha-aa,hd-ad,ha*ad,aa*hd,0.3]

def feats_tennis(h, a):
    # Features match new train_tennis: abs_rank_gap, surface (0=Hard default)
    gap = abs(a.get("rank",100) - h.get("rank",100))
    return [gap, 0]  # surface=0 (Hard) — unknown at prediction time

BUILDERS = {"NBA":feats_nba,"WNBA":lambda h,a:feats_nba(h,a,107.0,2.2),
            "NFL":feats_nfl,"MLB":feats_mlb,"SOCCER":feats_soccer,"TENNIS":feats_tennis,
            "Soccer":feats_soccer,"Tennis":feats_tennis}

# ── Poisson for Soccer ────────────────────────────────────────────────────────
def poisson_cover(lh: float, la: float, spread: float) -> float:
    # Home covers when margin + spread > 0 (spread is negative for favorites).
    # The old `margin > spread` test had the sign flipped: Swiss -1.75 was
    # scored as "lose by 1 or less" instead of "win by 2+" → 92% vs real ~40%.
    prob = 0.0
    for hg in range(20):
        for ag in range(20):
            if (hg - ag) + spread > 0:
                prob += sp_poisson.pmf(hg, lh) * sp_poisson.pmf(ag, la)
    return prob

# ── Math helpers ──────────────────────────────────────────────────────────────
def implied_prob(o: float) -> float:
    return (-o)/(-o+100) if o < 0 else 100/(o+100)

def ev(mp: float, o: float) -> float:
    d = (o/100+1) if o>=0 else (100/(-o)+1)
    return round(mp*(d-1)-(1-mp), 4)

def kelly(mp: float, o: float, br: float) -> float:
    d = (o/100+1) if o>=0 else (100/(-o)+1)
    b = d - 1
    if b<=0 or mp<=0: return 0
    f = (b*mp-(1-mp))/b
    return round(max(0,min(f/2,0.25))*br, 2)

# ── Pick-quality grade — WIN-PROBABILITY FIRST ────────────────────────────────
# edge_strength (below) scores the EDGE only; it has no win-prob lens, so a thin-edge
# soft favourite reads the same as a lock. This folds in the picked side's WIN
# PROBABILITY (the priority directive) so the two can't be confused. Calibrated from
# the user's settled tennis legs (2026-06-25): <1.50 locks went 6/6, 1.50-1.90 soft
# favs 6/8 — and BOTH misses (Kecmanovic 1.78 ≈56%, Navarro 1.66 ≈60%) were sub-62%
# soft favourites the engine had called safe. A LEAN is never a parlay anchor.
# Alternate handicap lines per margin sport, for the rule-5 market ladder. These
# are the standard key numbers each sport's books actually price — NFL margins
# pile up on 3 and 7, basketball has no such spikes, and MLB/NHL only really have
# the run/puck line. A sport absent here gets ML-only rather than an invented ladder.
ALT_SPREADS = {
    "NFL": (3.0, 7.0, 10.0),
    "NBA": (5.0, 10.0),
    "WNBA": (5.0, 10.0),
    "MLB": (1.5,),
    "NHL": (1.5,),
}

LOCK_PROB = 0.70   # high enough to carry a parlay
PICK_PROB = 0.62   # solid favourite with a real edge

STALE_RANK_GAP = 0.15   # model-vs-market gap where tennis ranks become the suspect
MODEL_SPLIT_GAP = 0.12  # points-vs-serve engine gap that makes a match NO BET


# ── Rule 16: DATA-FRESHNESS GATE (code, not prose) ───────────────────────────
# Until 2026-08-19 the freshness audit existed only on /health, so nothing stopped
# the engine pricing a match off month-old ratings at full confidence — which is
# exactly what happened when ESPN's 403 silently froze tennis ranks. Now every
# prediction carries its own data age AND has its grade capped by it.
FRESHNESS_KEYS = {
    "TENNIS": ("tennis", "tennis_form", "tennis_serve"),
    "SOCCER": ("soccer_club", "soccer_intl"),
    "NFL": ("nfl",),
    "NBA": ("nba",),
    "WNBA": ("wnba",),
    "MLB": ("mlb",),
}

# A grade is only ever lowered, never raised.
_DOWNGRADE = {"LOCK": "PICK", "PICK": "LEAN", "LEAN": "LEAN", "PASS": "PASS"}


def sport_freshness(sport: str) -> Optional[dict]:
    """Worst freshness status across the feeds this sport actually prices on."""
    keys = FRESHNESS_KEYS.get(sport.upper())
    if not keys:
        return None
    try:
        import data_freshness as dfr
        sports = dfr.audit()["sports"]
    except Exception:
        return None
    entries = [dict(sports[k], feed=k) for k in keys if k in sports]
    if not entries:
        return None
    rank = {"MISSING": 0, "SEASON_BOUNDARY": 1, "STALE": 2, "OFFSEASON": 3, "OK": 4}
    worst = min(entries, key=lambda e: rank.get(e.get("status"), 4))
    return {"worst_status": worst.get("status"), "feed": worst["feed"],
            "age_days": worst.get("age_days"), "note": worst.get("note"),
            "feeds": {e["feed"]: {"status": e.get("status"),
                                  "age_days": e.get("age_days")} for e in entries}}


def freshness_guard(sport: str, quality: str, note: str) -> tuple:
    """Cap a pick's grade by the age of the data behind it (rule 16).

    STALE           -> drop one grade, say how old.
    SEASON_BOUNDARY -> cap at LEAN: the ratings describe a roster/league that no
                       longer exists, so a hard model number would be dishonest.
    Returns (quality, note, freshness_dict|None).
    """
    fresh = sport_freshness(sport)
    if not fresh or quality == "PASS":
        return quality, note, fresh
    status = fresh["worst_status"]
    if status == "SEASON_BOUNDARY":
        # A season boundary with a MODELLED prior behind it is not the same as
        # stale data. NFL Week 1 has no current-season games by definition, so
        # capping on "no current-season data" could never clear and would make
        # the engine useless in the week it is most wanted. When a measured
        # preseason prior exists (nfl_week1_prior.py — last season's rating
        # shrunk toward the mean by a REGRESSION on real early-season games),
        # the pick is priced, graded one step down for the wider spread, and
        # labelled so nobody mistakes a prior for in-season form.
        if sport.upper() == "NFL" and nflw1.load_prior():
            capped = _DOWNGRADE.get(quality, quality)
            pr = nflw1.load_prior()
            m = pr.get("measured") or {}
            note = (f"{note} · PRESEASON PRIOR (rule 16): no current-season games "
                    f"yet, so last season's rating is shrunk to "
                    f"{m.get('shrinkage')} of face value by a measured regression "
                    f"(n={m.get('n_games')}), sigma {pr.get('sigma_week1')} pts. "
                    f"Graded one step down for the wider spread.")
            fresh = {**fresh, "preseason_prior": True,
                     "shrinkage": m.get("shrinkage"),
                     "sigma_week1": pr.get("sigma_week1"),
                     "caveat": pr.get("caveat")}
            return capped, note, fresh
        capped = "LEAN" if quality in ("LOCK", "PICK") else quality
        if capped != quality:
            note = (f"{note} · CAPPED (rule 16): {fresh['feed']} data predates the "
                    f"current season — ratings describe a roster that changed; "
                    f"lean market, don't treat this % as hard")
        return capped, note, fresh
    if status in ("STALE", "MISSING"):
        capped = _DOWNGRADE.get(quality, quality)
        age = fresh.get("age_days")
        if capped != quality:
            note = (f"{note} · DOWNGRADED (rule 16): {fresh['feed']} ratings are "
                    f"{age}d old — refresh before trusting this grade")
        return capped, note, fresh
    return quality, note, fresh


def stale_rank_guard(picked_prob: float, market_prob: float,
                     quality: str, note: str) -> tuple:
    """Tennis-only confidence cap (Jul 18 2026: model faded Badosa at 49% while
    the market had her 79% — official ranking points lag comebacks/injuries by
    months, so a hard model-vs-market split on ranks is a DATA smell, not an
    edge). Returns (quality, note, flag|None); grade drops one step, never up."""
    gap = picked_prob - market_prob
    if abs(gap) < STALE_RANK_GAP:
        return quality, note, None
    flag = (f"model {picked_prob:.0%} vs market {market_prob:.0%} ({gap:+.0%}) — "
            f"ranking points lag form/comebacks; trust the market number unless "
            f"you know why the model disagrees")
    capped = {"LOCK": "PICK", "PICK": "LEAN"}.get(quality, quality)
    if capped != quality:
        note += " [capped: stale-rank suspect]"
    return capped, note, flag


def pick_quality(win_prob: Optional[float], best_ev: float, has_edge: bool) -> tuple:
    """Grade a pick by win-prob first, then value. Returns (grade, note).
    LOCK = anchor-grade · PICK = parlay-eligible · LEAN = single/small only · PASS."""
    if not has_edge or win_prob is None:
        return "PASS", "no edge vs the devigged price — force nothing"
    if win_prob >= LOCK_PROB and best_ev > 0:
        return "LOCK", f"~{win_prob*100:.0f}% to win + value — anchor-grade"
    if win_prob >= PICK_PROB and best_ev > 0:
        return "PICK", f"~{win_prob*100:.0f}% favourite with real edge — parlay-eligible"
    return "LEAN", (f"only ~{win_prob*100:.0f}% to win — soft favourite, NOT a lock; "
                    f"single/small stake, never a parlay anchor")

# ── Predict endpoint ──────────────────────────────────────────────────────────
class PredictReq(BaseModel):
    sport: str = "NBA"
    home_team: str
    away_team: str
    spread: float = 0.0
    home_odds: float = -110.0
    away_odds: float = -110.0
    bankroll: float = 1000.0
    # External market context (Linemate ATS/injuries + Betting Insider sharp
    # moves). OFF by default so the raw engine stays pure and offline —
    # server.ts turns it ON for the real pick flow. Cached, so a slate of
    # picks costs one upstream call per TTL window, not one per pick.
    include_context: bool = False
    neutral: bool = False  # neutral venue (World Cup) — no home boost
    surface: Optional[str] = None  # tennis: Hard | Clay | Grass (for surface affinity)
    # Live/in-play tennis — omit both for a pre-match price.
    sets_won_home: Optional[int] = None
    sets_won_away: Optional[int] = None
    best_of: int = 3  # 3 = WTA / most ATP, 5 = ATP majors
    # Tennis context — observed facts only, never guessed (rule 13).
    crowd: Optional[str] = None            # "home" | "away" — whose crowd it is
    recent_sets_home: Optional[int] = None  # sets ground in last ~48h of this event
    recent_sets_away: Optional[int] = None
    # Day-of physical condition (ALL sports) — a CITED public fact only:
    # player/team statement, injury report, MTO, illness in the press.
    # Ignored without condition_note (uncited = doesn't exist, rule 13).
    condition_home: Optional[str] = None   # "minor" | "major"
    condition_away: Optional[str] = None
    condition_note: Optional[str] = None   # the citation (source + what was said)

def _formula_margin(sport: str, h_r: dict, a_r: dict) -> float:
    """Pure-formula margin prediction — used when model is missing or degenerate."""
    if sport in ("NBA", "WNBA"):
        la = 114.0 if sport == "NBA" else 107.0
        ha = 2.8   if sport == "NBA" else 2.2
        return ((h_r.get("off_rtg",la)*a_r.get("def_rtg",la)/la
                 - a_r.get("off_rtg",la)*h_r.get("def_rtg",la)/la) + ha)
    if sport == "NFL":
        return ((h_r.get("ppg",22.5)-h_r.get("pag",22.5))
                - (a_r.get("ppg",22.5)-a_r.get("pag",22.5)) + 2.5)
    if sport == "MLB":
        return ((h_r.get("rs",4.5)-h_r.get("ra",4.5))
                - (a_r.get("rs",4.5)-a_r.get("ra",4.5)) + 0.15)
    return 0.0

def _model_is_usable(bundle: dict, sigma: float) -> bool:
    """Model is usable only when CV MAE is meaningfully below sigma (adds real signal)."""
    if bundle is None: return False
    mae = bundle.get("avg_mae", sigma)
    # Must beat sigma by at least 5% to be considered useful
    return mae < sigma * 0.95

# ── Tennis comparative-profile nudges (H2H / form / psych / clutch) ───────────
# Built by fetch_tennis_form.py from real results. Each signal is centered, so we
# difference home-away and add ONE small, capped logit nudge. The cap means these
# REFINE the points+surface line — they cannot flip a clear favorite (the
# winning-priority rule: don't let noisy form overrule a strong points edge).
TENNIS_AUX_CAP = 0.8
W_H2H, W_FORM, W_PSYCH, W_CLUTCH, W_STREAK = 0.7, 0.6, 0.4, 0.4, 0.02

# ── Tennis context nudges (fatigue / home crowd) — caller supplies OBSERVED
# facts (sets ground through the event, whose crowd it is); the model never
# guesses them. Sized small and capped: crowd worth ~2.5% at evens, fatigue
# ~1.2% per extra recent set, ceiling ~3.7% — they tilt coin flips, not locks.
TENNIS_CROWD_LOGIT = 0.10       # home-crowd edge (Athens-for-Sakkari sized)
TENNIS_FATIGUE_PER_SET = 0.05   # logit per set of recent-workload differential
TENNIS_FATIGUE_CAP = 0.15

# Day-of condition penalties — cited public facts only. Sized from injury-
# report literature bands: "minor"/questionable ~2-3% win prob, "major"/
# playing-hurt ~5-7%. A condition WITHOUT a citation is ignored entirely.
CONDITION_LOGIT = {"minor": 0.10, "major": 0.28}          # tennis, per side
CONDITION_MARGIN_PTS = {                                   # margin sports, per side
    "NBA": {"minor": 1.5, "major": 3.5}, "WNBA": {"minor": 1.5, "major": 3.5},
    "NFL": {"minor": 1.5, "major": 3.5}, "MLB": {"minor": 0.25, "major": 0.6},
}

def _condition_adjust(req: "PredictReq", scale: dict):
    """Signed penalty from the HOME side's perspective + echo detail.
    Returns (0, None) when nothing is set or the note (citation) is missing."""
    if not (req.condition_home or req.condition_away):
        return 0.0, None
    if not req.condition_note:
        return 0.0, {"ignored": "condition set without condition_note — "
                                "uncited facts don't move the line (rule 13)"}
    adj = 0.0
    detail = {"note": req.condition_note}
    if req.condition_home in scale:
        adj -= scale[req.condition_home]
        detail["home"] = req.condition_home
    if req.condition_away in scale:
        adj += scale[req.condition_away]
        detail["away"] = req.condition_away
    return adj, detail

def _tennis_context_logit(crowd: Optional[str],
                          sets_home: Optional[int],
                          sets_away: Optional[int]):
    """(total nudge from home player's side, breakdown) — 0 when nothing supplied."""
    crowd_adj = {"home": TENNIS_CROWD_LOGIT, "away": -TENNIS_CROWD_LOGIT}.get(crowd or "", 0.0)
    fatigue_adj = 0.0
    if sets_home is not None and sets_away is not None:
        raw = -TENNIS_FATIGUE_PER_SET * (sets_home - sets_away)
        fatigue_adj = max(-TENNIS_FATIGUE_CAP, min(TENNIS_FATIGUE_CAP, raw))
    total = crowd_adj + fatigue_adj
    detail = {}
    if crowd_adj: detail["crowd_adj"] = round(crowd_adj, 3)
    if fatigue_adj: detail["fatigue_adj"] = round(fatigue_adj, 3)
    return total, detail

def _tennis_key(name: str) -> Optional[str]:
    """(last surname, first initial) key — mirrors fetch_tennis_form.name_key.
    Assumes Western given-first order; use _resolve_tennis_key for a full
    display name that might be surname-first (see its docstring)."""
    toks = str(name).replace(".", "").split()
    if len(toks) < 2:
        return None
    if len(toks[-1]) == 1:
        return f"{toks[-2].lower()}|{toks[-1][0].lower()}"
    return f"{toks[-1].lower()}|{toks[0][0].lower()}"


def _tennis_key_candidates(name: str) -> list:
    """Both possible keys for a full display name. tennis-data.co.uk always
    stores 'Surname Initial.' unambiguously, so the BUILD side (name_key in
    fetch_tennis_form.py / fetch_tennis_surface.py) is always correct. But a
    full display name like "Zhang Shuai" is ambiguous at LOOKUP time: Western
    order assumes the LAST token is the surname, which is wrong for
    surname-first names (Chinese, Korean, Vietnamese, Hungarian, ...) —
    "Zhang" genuinely IS her surname, so guessing "Shuai" silently breaks
    every H2H/profile lookup for her. Try both orderings."""
    given_first = _tennis_key(name)
    if not given_first:
        return []
    toks = str(name).replace(".", "").split()
    surname_first = f"{toks[0].lower()}|{toks[-1][0].lower()}"
    return [given_first] if given_first == surname_first else [given_first, surname_first]


def _resolve_tennis_key(name: str, *data: dict) -> Optional[str]:
    """Pick whichever key candidate actually exists in the given data dicts
    (checked in order); falls back to the given-first guess when neither
    candidate is present (keeps the old None-safe behaviour for genuinely
    unknown players)."""
    candidates = _tennis_key_candidates(name)
    if not candidates:
        return None
    for cand in candidates:
        if any(cand in d for d in data):
            return cand
    return candidates[0]

def _tennis_v4(req, surf: str) -> Optional[dict]:
    """Calibrated tennis model (tennis_model.py, walk-forward fitted on 2022-26 results, point-in-time features). None when a player is unknown/the model is not built.
    Market odds in the request (American, anything other than the -110/-110 default) switch on the backtested market anchor."""
    try:
        import tennis_model as _tm
        m = _tm.TennisV4.get()
        if not m:
            return None
        odds = None
        ho, ao = float(req.home_odds), float(req.away_odds)
        if not (ho == -110.0 and ao == -110.0) and ho != 0 and ao != 0:
            dec = lambda o: 1 + (o / 100.0 if o > 0 else 100.0 / -o)
            odds = (dec(ho), dec(ao))
        return m.predict(req.home_team, req.away_team, surf, int(getattr(req, "best_of", 3) or 3), odds)
    except Exception:                                          # noqa: BLE001
        return None


def _tennis_aux_logit(home: str, away: str, surf: str):
    """H2H + form + psych + clutch folded into one capped, home-positive logit nudge."""
    players = TENNIS_FORM.get("players") or {}
    h2h = TENNIS_FORM.get("h2h") or {}
    hk, ak = _resolve_tennis_key(home, players, h2h), _resolve_tennis_key(away, players, h2h)
    if not hk or not ak:
        return 0.0, {}
    h, a = players.get(hk) or {}, players.get(ak) or {}
    detail: dict = {}
    nudge = 0.0

    # H2H — surface-specific share if we have it, else overall. Already home-relative.
    pair = (h2h.get(hk) or {}).get(ak)
    if pair:
        share = pair.get(surf, pair.get("all"))
        if share is not None:
            nudge += W_H2H * float(share)
            detail["h2h"] = round(float(share), 3)

    # Differential dims — applied only when BOTH players carry the field.
    def diff(field: str) -> Optional[float]:
        if field in h and field in a:
            return float(h[field]) - float(a[field])
        return None

    d = diff("form")
    if d is not None:
        nudge += W_FORM * d; detail["form_diff"] = round(d, 3)
    d = diff("comeback")
    if d is not None:
        nudge += W_PSYCH * d; detail["psych_diff"] = round(d, 3)
    clutch = [x for x in (diff("decider"), diff("tb")) if x is not None]
    # Real break-point stats (ATP + WTA — fetch_tennis_serve_stats.py) enrich
    # the same clutch bucket: bp_save_pct = held up serving under pressure,
    # bp_convert_pct = won the point returning under pressure. Cross-tour
    # ambiguous keys are dropped at build time, so a hit here is unambiguous.
    serve_players = TENNIS_SERVE.get("players") or {}
    hs, as_ = serve_players.get(hk) or {}, serve_players.get(ak) or {}
    for field in ("bp_save_pct", "bp_convert_pct"):
        if field in hs and field in as_:
            clutch.append(float(hs[field]) - float(as_[field]))
    if clutch:
        cd = sum(clutch) / len(clutch)
        nudge += W_CLUTCH * cd; detail["clutch_diff"] = round(cd, 3)
    if "streak" in h and "streak" in a:
        sd = int(h["streak"]) - int(a["streak"])
        nudge += W_STREAK * sd; detail["streak_diff"] = sd

    if not detail:                      # both known but no profile signal → neutral
        return 0.0, {}
    nudge = max(-TENNIS_AUX_CAP, min(TENNIS_AUX_CAP, nudge))
    detail["aux_logit"] = round(nudge, 3)
    return nudge, detail

# ── Soccer / WC national-team comparative profile (real results, no math change) ─
# The Poisson markets stay market-calibrated; this only ATTACHES the sharp read
# (form, goals trend, H2H) so the analysis layer can use real numbers, not vibes.
SOCCER_ALIASES = {
    "usa": "United States", "united states of america": "United States",
    "korea republic": "South Korea", "korea dpr": "North Korea",
    "cote d'ivoire": "Ivory Coast", "côte d'ivoire": "Ivory Coast",
    "dr congo": "DR Congo", "congo dr": "DR Congo", "czechia": "Czech Republic",
    "türkiye": "Turkey", "turkiye": "Turkey", "china pr": "China",
}

def _soccer_team_key(name: str, teams: dict) -> Optional[str]:
    if name in teams:
        return name
    nl = name.strip().lower()
    al = SOCCER_ALIASES.get(nl)
    if al and al in teams:
        return al
    for t in teams:
        if t.lower() == nl:
            return t
    for t in teams:                       # last resort: substring either direction
        if len(nl) >= 4 and (nl in t.lower() or t.lower() in nl):
            return t
    return None

def _soccer_profile(home: str, away: str):
    """Both-sides profile (rule 13).

    soccer_form.json holds only NATIONAL teams, so club fixtures used to return
    None and every club pick was presented with no profile at all — in the
    user's number-one sport. Club sides now fall back to counted form derived
    from the real result set (club_form.py). National teams keep the existing
    path; the club branch resolves the abbreviated rating names first.
    """
    teams = SOCCER_FORM.get("teams") or {}
    h2h = SOCCER_FORM.get("h2h") or {}
    hk, ak = _soccer_team_key(home, teams), _soccer_team_key(away, teams)
    out: dict = {}
    if hk:
        out["home"] = {"team": hk, **teams[hk]}
    if ak:
        out["away"] = {"team": ak, **teams[ak]}
    if hk and ak:
        rec = (h2h.get(hk) or {}).get(ak)
        if rec:
            out["h2h"] = rec
    if out:
        return out
    # Not national sides — try the club result set, resolving the abbreviated
    # names the fitted ratings use ("Espanol", "Ath Madrid").
    pool = {}
    for lg in (CLUB_SOCCER_RATINGS.get("leagues") or {}).values():
        pool.update(lg.get("teams") or {})
    hc = resolve_club(home, pool) or home
    ac = resolve_club(away, pool) or away
    try:
        return cform.profile(hc, ac)
    except Exception:                                      # noqa: BLE001
        return None

# ── WNBA comparative profile (form / rest / B2B / H2H — real game results) ──────
def _wnba_team_key(name: str, teams: dict) -> Optional[str]:
    if name in teams:
        return name
    nl = name.strip().lower()
    for t in teams:
        if t.lower() == nl:
            return t
    for t in teams:                       # match on nickname (last word), e.g. "Aces"
        if nl in t.lower() or t.lower().split()[-1] == nl.split()[-1]:
            return t
    return None

"""WNBA context margin adjustment — fixed 2026-07-20: rest/B2B/recent-form sat
in wnba_form.json as display-only while the model priced pure season ratings.
Now they nudge the margin, small and capped (user directive: model fatigue and
schedule for every sport). All inputs are observed facts from real games."""
WNBA_B2B_PTS = 2.5       # documented back-to-back penalty (points of margin)
WNBA_REST_PTS = 0.6      # per rest-day differential
WNBA_FORM_W = 0.15       # weight on recent-vs-season margin gap
WNBA_ADJ_CAP = 3.5       # total cap: ~15% win-prob swing at sigma 9.5

def _wnba_margin_adj(home: str, away: str):
    teams = WNBA_FORM.get("teams") or {}
    hk, ak = _wnba_team_key(home, teams), _wnba_team_key(away, teams)
    if not hk or not ak:
        return 0.0, None
    h, a = teams[hk], teams[ak]
    detail = {}
    adj = 0.0
    b2b = (WNBA_B2B_PTS if a.get("b2b") else 0.0) - (WNBA_B2B_PTS if h.get("b2b") else 0.0)
    if b2b:
        adj += b2b; detail["b2b_pts"] = round(b2b, 2)
    try:
        rest = (float(h.get("rest_days", 0)) - float(a.get("rest_days", 0))) * WNBA_REST_PTS
        rest = max(-2.0, min(2.0, rest))
        if rest:
            adj += rest; detail["rest_pts"] = round(rest, 2)
    except (TypeError, ValueError):
        pass
    try:
        form = ((float(h.get("recent_margin", 0)) - float(h.get("avg_margin", 0)))
                - (float(a.get("recent_margin", 0)) - float(a.get("avg_margin", 0)))) * WNBA_FORM_W
        form = max(-2.0, min(2.0, form))
        if form:
            adj += form; detail["form_pts"] = round(form, 2)
    except (TypeError, ValueError):
        pass
    adj = max(-WNBA_ADJ_CAP, min(WNBA_ADJ_CAP, adj))
    return adj, (detail or None)

def _wnba_profile(home: str, away: str):
    teams = WNBA_FORM.get("teams") or {}
    h2h = WNBA_FORM.get("h2h") or {}
    box = WNBA_BOXSCORE_FORM.get("teams") or {}
    hk, ak = _wnba_team_key(home, teams), _wnba_team_key(away, teams)
    out: dict = {}
    if hk:
        out["home"] = {"team": hk, **teams[hk]}
        if hk in box:
            out["home"]["boxscore"] = box[hk]   # display-only — see WNBA_BOXSCORE_FORM comment
    if ak:
        out["away"] = {"team": ak, **teams[ak]}
        if ak in box:
            out["away"]["boxscore"] = box[ak]
    if hk and ak:
        rec = (h2h.get(hk) or {}).get(ak)
        if rec:
            out["h2h"] = rec
    return out or None

def _as_american(o: float) -> float:
    """Coerce a price to AMERICAN, which is what /predict prices on.

    Valid American odds always satisfy |o| >= 100; decimal odds are always
    > 1.0 and in practice < 100. A decimal price slipping in here is silent
    poison — implied_prob(2.10) reads as 0.98, so vig prints ~96%, every EV
    goes hugely negative and every signal degrades to NO_EDGE that LOOKS
    like a legitimate answer. The app's own boards are decimal (/full-board,
    Stake floors), so the mix-up is one keystroke away. Convert instead of
    guessing, and never touch a value that is already American.
    """
    if o is None:
        return o
    return _d2a(o) if 1.0 < abs(o) < 100.0 else o


def _to_decimal(american: float) -> float:
    """American -> decimal, for the win-simulation payout side."""
    o = float(american)
    return (o / 100 + 1) if o >= 0 else (100 / -o + 1)


_DRIVE_SIM_POOL = None


def _nfl_drive_sim_compact(home: str, away: str, neutral: bool = False, budget_s: float = 20.0) -> dict:
    """Compact drive-sim summary for /predict?include_context. Raises on timeout/error (caller wraps)."""
    global _DRIVE_SIM_POOL
    import concurrent.futures as cf
    import nfl_sim_service as ns
    if _DRIVE_SIM_POOL is None:
        _DRIVE_SIM_POOL = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive-sim")
    fut = _DRIVE_SIM_POOL.submit(ns.simulate_matchup, home, away, None, None, 600, True if neutral else None)
    r = fut.result(timeout=budget_s)
    if r.get("status") != "OK":
        return {"error": r.get("error", "drive sim failed")}
    return {"p_home_win": r["p_home_win"], "p_away_win": r["p_away_win"], "p_tie": r["p_tie"],
            "mean_home": r["score"]["home"]["mean"], "mean_away": r["score"]["away"]["mean"],
            "margin_mean": r["margin_home_minus_away"]["mean"], "total_mean": r["total"]["mean"],
            "qbs": {"home": r["qbs"]["home"].get("name"), "away": r["qbs"]["away"].get("name")},
            "qb_low_sample": {"home": r["qbs"]["home"]["low_sample"], "away": r["qbs"]["away"]["low_sample"]},
            "n_games": r["n_games"], "warnings": r["warnings"],
            "note": "play-by-play Monte Carlo (nflverse 2023-26, out-of-sample Brier 0.2347 vs 0.25 coin); reads no betting lines; "
                    "non-QB injuries not modelled; full detail at POST /engine/nfl-sim"}


@app.post("/predict")
def predict(req: PredictReq):
    sport = req.sport.upper()
    # Boundary validation: normalise the incoming prices before any math.
    req.home_odds = _as_american(req.home_odds)
    req.away_odds = _as_american(req.away_odds)
    bundle = BUNDLES.get(sport)
    # Use model's own MAE as sigma if available, else fall back to industry-standard
    sigma = bundle.get("avg_mae", SIGMA.get(sport, 11.5)) if bundle else SIGMA.get(sport, 11.5)

    h_r = get_ratings(sport, req.home_team)
    a_r = get_ratings(sport, req.away_team)
    # NFL before the season produces games: swap in the measured Week-1 prior
    # (prior-season net shrunk toward the mean) rather than last season's raw
    # numbers, which over-predict — measured at 0.66 of face value.
    #
    # BUG (found 2026-09-25 auditing a real Week-4 parlay): this used to apply
    # UNCONDITIONALLY all season, with no check for whether real current-season
    # games already existed — it kept overriding good in-season form with a
    # stale prior clear into the season. Gated to season_games < 2 (Week 1's
    # own definition: "no current-season games") now that train_all_sports.py
    # tracks a real per-team current-season game count.
    NFL_WEEK1_GAMES_CUTOFF = 2
    _w1 = None
    if sport == "NFL":
        h_season_games = (h_r or {}).get("season_games", 0)
        a_season_games = (a_r or {}).get("season_games", 0)
        if h_season_games < NFL_WEEK1_GAMES_CUTOFF or a_season_games < NFL_WEEK1_GAMES_CUTOFF:
            _w1 = nflw1.load_prior()
            if _w1:
                hw = nflw1.week1_net(req.home_team, _w1)
                aw = nflw1.week1_net(req.away_team, _w1)
                if hw is not None and aw is not None:
                    h_r = {**(h_r or {}), "net": hw, "week1_prior": True}
                    a_r = {**(a_r or {}), "net": aw, "week1_prior": True}

    # ── Data gate: unknown teams → NO prediction. With default ratings the
    # model's prob is pure noise; comparing noise to market odds fabricates
    # "EV" and Kelly recommendations from nothing. Refuse honestly instead.
    if not h_r or not a_r:
        hr_i, ar_i = implied_prob(req.home_odds), implied_prob(req.away_odds)
        ht_i, at_i = hr_i / (hr_i + ar_i), ar_i / (hr_i + ar_i)
        return {
            "sport": sport, "home_team": req.home_team, "away_team": req.away_team,
            "predicted_margin": None, "spread": req.spread, "model_edge": None,
            "home_cover_prob": None, "away_cover_prob": None,
            "home_ev_pct": None, "away_ev_pct": None,
            "home_kelly_usd": 0.0, "away_kelly_usd": 0.0,
            "home_true_prob": round(ht_i, 4), "away_true_prob": round(at_i, 4),
            "vig_pct": round((hr_i + ar_i - 1) * 100, 2),
            "bet_signal": "NO_DATA", "edge_strength": "NO_DATA",
            "home_ratings": h_r, "away_ratings": a_r,
            "model_mae": None, "trained_on": 0, "model_loaded": False,
            "model_note": "teams not in training data — only market-implied probs returned, no model opinion",
        }

    # ── Tennis: points-based logistic win-probability model ────────────────────
    # Ranking POINTS carry far more signal than the rank NUMBER (rank-diff was too
    # flat — a 67-spot gap barely moved the line). Use a logistic on the log-points
    # gap; fall back to rank only when a player has no points (off-tour / stale).
    if sport == "TENNIS":
        import math
        h_pts = float(h_r.get("points") or 0)
        a_pts = float(a_r.get("points") or 0)
        if h_pts > 0 and a_pts > 0:
            # SCALE 0.9 on log-points: ~2x points -> 65%, 5x -> 80%, 10x -> 86%.
            logit = (math.log(h_pts) - math.log(a_pts)) * 0.9
            base = "LogisticPoints"
        else:
            h_rank = float(h_r.get("rank", 100))
            a_rank = float(a_r.get("rank", 100))
            logit = (a_rank - h_rank) * 0.010
            base = "LogisticRank_fallback"
        # ── Surface affinity (niche stat — fixes "blind to where it's played") ──
        # surface_aff[surface] is a per-player logit nudge: how much better/worse
        # the player is on THIS surface vs baseline (built by fetch_tennis_surface.py).
        # Grass specialists (e.g. Maria) get a +Grass nudge so the model stops
        # misreading them. No surface data -> nudge 0 (degrades to points-only).
        surf = (req.surface or "Hard").title()
        sb_h = float((h_r.get("surface_aff") or {}).get(surf, 0.0))
        sb_a = float((a_r.get("surface_aff") or {}).get(surf, 0.0))
        surf_adj = sb_h - sb_a
        # ── Comparative profile: H2H + recent form + psych + partial clutch ──────
        aux, aux_detail = _tennis_aux_logit(req.home_team, req.away_team, surf)
        # ── Context: fatigue + home crowd (caller-observed facts, capped) ───────
        ctx, ctx_detail = _tennis_context_logit(req.crowd, req.recent_sets_home,
                                                req.recent_sets_away)
        # ── Day-of condition: cited public facts (statement/MTO/press) only ────
        cond, cond_detail = _condition_adjust(req, CONDITION_LOGIT)
        hcp = 1.0 / (1.0 + math.exp(-(logit + surf_adj + aux + ctx + cond)))
        # ── v4 (2026-11-09): replaces the hand-set points scale. Walk-forward 2024-26: logloss .609-.619 vs .626-.642 for the old points logistic, calibration slope ~1.0
        # (old .72-.84). With market odds in the request the backtested anchor applies (the market carries day-of news; the model coef is ~0 once it is in).
        # v4 already contains surface Elo, form and H2H, so the legacy surface/profile nudges are NOT added on top; observed fatigue/crowd/day-of facts still are.
        v4 = _tennis_v4(req, surf)
        legacy_prob = hcp
        if v4:
            _p = min(max(v4.get("p_anchored", v4["p_model"]), 0.005), 0.995)
            hcp = 1.0 / (1.0 + math.exp(-(math.log(_p / (1 - _p)) + ctx + cond)))
        # ── Engine FUSION (post-mortem 2026-07-19): the blend lens called both
        # Gstaad and Bastad right while each single engine missed one. When the
        # serve model has both players, the headline price IS the 50/50 fuse of
        # points and serve engines; each lens stays visible, and the split
        # router below still fires off the RAW lens gap.
        points_prob = hcp
        serve_prob: Optional[float] = None
        _sm: Optional[dict] = None
        try:
            _sm = tgm.predict(req.home_team, req.away_team)
            _shp = list(_sm.get("match_prob", {}).values())
            if len(_shp) == 2:
                serve_prob = float(_shp[0])
                # fusion weight on the serve engine: 50% legacy; 25% with v4 (not validated point-in-time); 0% when the market anchor is active
                _ws = 0.0 if (v4 and "p_anchored" in v4) else (0.25 if v4 else 0.5)
                hcp = (1 - _ws) * points_prob + _ws * serve_prob
        except Exception:                                      # noqa: BLE001
            pass  # no serve stats — points engine stands alone
        acp = 1.0 - hcp
        pred_margin = (hcp - 0.5) * 10  # proxy for display/edge
        method = (("TennisV4" + ("+MarketAnchor" if (v4 and "p_anchored" in v4) else "")) if v4 else
                  (base + ("+Surface" if surf_adj else "") + ("+Profile" if aux else "")))
        method += ("+Context" if ctx else "") + ("+ServeFused" if (serve_prob is not None and not (v4 and "p_anchored" in v4)) else "")
        extra = {"method": method, "surface": surf,
                 "surface_adj_logit": round(surf_adj, 3),
                 "profile_adj_logit": round(aux, 3),
                 "points_model_home_prob": round(points_prob, 3),
                 "legacy_points_home_prob": round(legacy_prob, 3)}
        if v4:
            extra["v4"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in v4.items()}
        if aux_detail:
            extra["profile"] = aux_detail
        if ctx_detail:
            extra["context_adj_logit"] = round(ctx, 3)
            extra["context"] = ctx_detail
        if cond_detail:
            extra["day_of_condition"] = cond_detail
        # ── Market ladder (user rule: NEVER a bare no-bet — when the obvious
        # pick fails its floor, the best bet in the MATCH is the answer).
        # Every pregame tennis call ranks ALL priceable markets by win prob
        # with the min odds each needs (+5% EV): coin-flip match -> overs and
        # sets rise to the top exactly when the MLs fail.
        try:
            _ps = tlive.implied_set_prob(hcp, req.best_of)
            ladder = {
                "home_ml": hcp, "away_ml": 1 - hcp,
                "home_wins_a_set": 1 - (1 - _ps) ** 2,
                "away_wins_a_set": 1 - _ps ** 2,
            }
            if serve_prob is not None and isinstance(_sm, dict):
                s1 = _sm.get("set1") or {}
                w = s1.get("winner") or {}
                if len(w) == 2:
                    vals = list(w.values())
                    ladder["home_set1"], ladder["away_set1"] = vals[0], vals[1]
                gt = _sm.get("games_total") or {}
                if gt:
                    ladder[f"over_{gt['line']}_games"] = gt["p_over"]
                    ladder[f"under_{gt['line']}_games"] = gt["p_under"]
                # SET handicap — spelled out, because a book lists "Handicap de
                # Set -1.5" right beside "Handicap de Juego -1.5" and they are
                # nothing alike: -1.5 SETS needs a 2-0 win, so a 2-1 victory
                # LOSES it. A real ticket was built on the wrong one.
                sh = _sm.get("set_handicap") or {}
                if sh.get("a_minus_1_5_sets") is not None:
                    ladder["home_-1.5_SETS_(must_win_2-0)"] = sh["a_minus_1_5_sets"]
                    ladder["away_+1.5_SETS"] = 1 - sh["a_minus_1_5_sets"]
                if sh.get("b_minus_1_5_sets") is not None:
                    ladder["away_-1.5_SETS_(must_win_2-0)"] = sh["b_minus_1_5_sets"]
                    ladder["home_+1.5_SETS"] = 1 - sh["b_minus_1_5_sets"]
                # GAMES handicap at the lines books actually post for tennis.
                for line, cov in (_sm.get("game_handicap_ladder") or {}).items():
                    ladder[f"home_{line}_games"] = cov
                    ladder[f"away_{line.replace('-', '+')}_games"] = 1 - cov
            extra["market_ladder"] = [
                {"market": k, "prob": round(p, 3),
                 "min_odds": round(1.05 / p, 2) if p > 0 else None}
                for k, p in sorted(ladder.items(), key=lambda kv: -kv[1])]
        except Exception:                                      # noqa: BLE001
            pass
        # ── Auto availability warning: retirements/walkovers conceded in the
        # last 60 days of results (fetch_tennis_form Comment column) ──────────
        _fp = TENNIS_FORM.get("players") or {}
        for side, nm in (("home", req.home_team), ("away", req.away_team)):
            k = _resolve_tennis_key(nm, _fp)
            rec = _fp.get(k) if k else None
            if rec and rec.get("ret_recent"):
                extra.setdefault("availability_warnings", {})[side] = (
                    f"{nm}: {rec['ret_recent']} retirement/walkover conceded in last 60d"
                    + (f" (last {rec.get('ret_last')})" if rec.get("ret_last") else "")
                    + " — body already failed once recently; check day-of news")
        # ── Live/in-play: re-price off the current set score ──────────────────
        # Pre-match hcp above stays the PREGAME number (method/profile/surface all
        # keep working off it). If the caller supplies a live set score, invert it
        # into a per-set win prob (tennis_live.py) and recompute — the model was
        # blind to match state before this; now a 2-0 leader prices near 1.0
        # instead of showing their pregame number all match long.
        if req.sets_won_home is not None and req.sets_won_away is not None:
            try:
                live = tlive.live_win_prob(hcp, req.sets_won_home, req.sets_won_away,
                                           best_of=req.best_of)
                hcp = live["live_match_prob_home"]
                acp = 1.0 - hcp
                pred_margin = (hcp - 0.5) * 10  # re-proxy off the live prob
                method += "+Live"
                extra["method"] = method
                extra["live"] = live
            except ValueError as e:
                extra["live_error"] = str(e)
        # Rank freshness — honest about stale data; ATP/WTA ranks publish weekly.
        meta = RATINGS_META.get("tennis") or {}
        if meta.get("updated"):
            try:
                from datetime import datetime, timezone
                age = (datetime.now(timezone.utc)
                       - datetime.fromisoformat(meta["updated"])).days
                extra["ranks_updated"] = meta["updated"]
                extra["ranks_age_days"] = age
                if age > 8:
                    extra["ranks_stale"] = (f"ranks {age}d old — refresh "
                                            "(POST /api/refresh-rankings); ATP/WTA update Mondays")
            except (ValueError, TypeError):
                pass
        # ── Serve-model second opinion (Darderi lesson, 2026-07-19): the points
        # model called Rublev-Darderi 53/47 while serve stats said 69/31; the leg
        # died 6-4 6-3. Triangulation is now automatic: if the two engines split
        # by more than MODEL_SPLIT_GAP, flag it — a split match is a NO BET zone,
        # same rule that (manually) cut the Collignon leg in Gstaad.
        if serve_prob is not None:
                extra["serve_model_home_prob"] = round(serve_prob, 3)
                gap = abs(serve_prob - points_prob)
                if gap > MODEL_SPLIT_GAP:
                    # Split = REROUTE, never a bare no-bet (Gstaad lesson: both
                    # user markets won while the match sat "cut"). Price every
                    # derivative under BOTH engines; a market is split-robust
                    # when its WORST lens clears the book price. floor = min
                    # odds at which the worst-case lens is still +EV.
                    robust = {}
                    for mkt, fn in {
                        "home_ml": lambda p: p,
                        "away_ml": lambda p: 1 - p,
                        "home_wins_a_set": lambda p: 1 - tlive.implied_set_prob(1-p, req.best_of)**2,
                        "away_wins_a_set": lambda p: 1 - tlive.implied_set_prob(p, req.best_of)**2,
                    }.items():
                        pp, ps = fn(points_prob), fn(serve_prob)
                        worst = min(pp, ps)
                        blend = (pp + ps) / 2
                        robust[mkt] = {"points": round(pp, 3), "serve": round(ps, 3),
                                       "blend": round(blend, 3),
                                       "worst": round(worst, 3),
                                       "floor_odds": round(1.0 / worst, 2) if worst > 0 else None,
                                       "blend_floor_odds": round(1.0 / blend, 2) if blend > 0 else None}
                    extra["model_split"] = (
                        f"points {points_prob:.2f} vs serve {serve_prob:.2f} (gap {gap:.2f}) — "
                        "REROUTE: headline price is the fuse, but skip split-sensitive "
                        "sides unless book price >= floor_odds (worst-lens +EV)")
                    extra["split_robust_markets"] = robust
        model_used = False
    else:
        # ── Run model only when it adds real signal (MAE < 95% of sigma) ──────
        pred_margin = 0.0
        model_used  = False
        if _model_is_usable(bundle, sigma) and sport in BUILDERS:
            try:
                feats = BUILDERS[sport](h_r, a_r)
                n     = len(bundle["feature_cols"])
                feats = (feats + [0.0]*n)[:n]
                X_sc  = bundle["scaler"].transform(np.array(feats).reshape(1,-1))
                pred_margin = float(bundle["model"].predict(X_sc)[0])
                model_used  = True
            except Exception as e:
                print(f"[EdgeAPI] model error for {sport}: {e}")

        if not model_used:
            pred_margin = _formula_margin(sport, h_r, a_r)

        # ── Cover probability ──────────────────────────────────────────────────
        if sport in ("Soccer", "SOCCER"):
            home_boost = 1.0 if req.neutral else 1.3
            lh = max(0.3, h_r.get("attack",1.4) * a_r.get("defense",1.2) * home_boost)
            la = max(0.3, a_r.get("attack",1.4) * h_r.get("defense",1.2))
            hcp = poisson_cover(lh, la, req.spread)
            extra = {"lambda_home": round(lh,2), "lambda_away": round(la,2), "method": "Poisson"}
        else:
            extra = {}
            # WNBA schedule/form context — rest, B2B, recent form now PRICED,
            # not just displayed (they lived in wnba_form.json unused).
            if sport == "WNBA":
                # Stub-ratings fix (found 2026-07-20): every WNBA team carried
                # the NBA default 114/114 rating — the "model" was a coin flip.
                # When ratings are stubs, the margin comes from REAL season
                # point differentials (wnba_form avg_margin), shrunk 0.7 as a
                # predictor, plus standard WNBA home edge.
                stub = (h_r.get("off_rtg") == 114.0 and h_r.get("def_rtg") == 114.0
                        and a_r.get("off_rtg") == 114.0 and a_r.get("def_rtg") == 114.0)
                if stub:
                    wteams = WNBA_FORM.get("teams") or {}
                    hk_, ak_ = _wnba_team_key(req.home_team, wteams), _wnba_team_key(req.away_team, wteams)
                    if hk_ and ak_:
                        h_m = float(wteams[hk_].get("avg_margin", 0.0))
                        a_m = float(wteams[ak_].get("avg_margin", 0.0))
                        pred_margin = (h_m - a_m) * 0.7 + 2.2
                        extra["wnba_margin_source"] = (
                            f"season point-diff (avg_margin {h_m:+.1f} vs {a_m:+.1f}, "
                            "shrunk 0.7) + 2.2 home — team ratings are stubs")
                wadj, wdetail = _wnba_margin_adj(req.home_team, req.away_team)
                if wadj:
                    pred_margin += wadj
                    extra["wnba_context_pts"] = round(wadj, 2)
                    extra["wnba_context"] = wdetail
            # Day-of condition (cited public facts) — margin sports.
            if sport in CONDITION_MARGIN_PTS:
                cadj, cdetail = _condition_adjust(req, CONDITION_MARGIN_PTS[sport])
                if cdetail:
                    extra["day_of_condition"] = cdetail
                if cadj:
                    pred_margin += cadj
            # Cover condition: margin + spread > 0 (same sign fix as poisson_cover)
            hcp = float(norm.cdf((pred_margin + req.spread) / sigma))
            # ── Period ("quarter/half") markets for basketball ────────────────
            # Derived from the full-game margin: half margin ~ m/2 with sigma/sqrt2,
            # quarter ~ m/4 with sigma/2 (independent-increments approximation —
            # a proxy, stated as such; no fitted per-quarter pace data yet).
            if sport in ("NBA", "WNBA"):
                la_ = 114.0 if sport == "NBA" else 107.0
                # ratings are per-100-possession; scale to real scoreboard points
                # by league-average game total (NBA pace ~ 100 poss, WNBA ~ 75)
                league_total = 228.0 if sport == "NBA" else 161.0
                pace_scale = league_total / (2 * la_)
                h_pts = h_r.get("off_rtg", la_) * a_r.get("def_rtg", la_) / la_ * pace_scale
                a_pts = a_r.get("off_rtg", la_) * h_r.get("def_rtg", la_) / la_ * pace_scale
                p1h = float(norm.cdf((pred_margin / 2) / (sigma / np.sqrt(2))))
                p1q = float(norm.cdf((pred_margin / 4) / (sigma / 2)))
                extra["periods"] = {
                    "p_home_wins_1h": round(p1h, 4),
                    "p_home_wins_1q": round(p1q, 4),
                    "expected_total": round(h_pts + a_pts, 1),
                    "expected_1h_total": round((h_pts + a_pts) / 2, 1),
                    "note": "derived from full-game model (independent-increments proxy) — "
                            "no fitted per-quarter pace yet; treat totals as expectations, not lines",
                }
                # Period markets are basketball-only: they lean on an
                # independent-increments proxy that football/hockey scoring
                # (drives, key numbers, empty net) does not satisfy.
                extra["period_ladder"] = {"home_1h": p1h, "away_1h": 1 - p1h,
                                          "home_1q": p1q, "away_1q": 1 - p1q}

            # ── Market ladder — EVERY margin sport (rule 5) ────────────────────
            # This used to be built ONLY inside the NBA/WNBA branch above, so NFL,
            # MLB and NHL silently got no ladder at all and the engine could only
            # ever answer with the spread the caller happened to ask about — the
            # exact "auto-moneyline / single-market" failure rule 5 exists to stop.
            # Same normal model that already produced hcp; no new assumptions.
            p_ml = float(norm.cdf(pred_margin / sigma))
            ladder_probs = {"home_ml": p_ml, "away_ml": 1 - p_ml}
            for alt in ALT_SPREADS.get(sport, ()):
                # P(home covers -alt) = P(margin > alt)
                ph = float(norm.cdf((pred_margin - alt) / sigma))
                ladder_probs[f"home_{-alt:+g}"] = ph
                ladder_probs[f"away_{alt:+g}"] = 1 - ph
            ladder_probs.update(extra.pop("period_ladder", {}))
            extra["market_ladder"] = [
                {"market": k, "prob": round(p, 3),
                 "min_odds": round(1.05 / p, 2) if p > 0 else None}
                for k, p in sorted(ladder_probs.items(), key=lambda kv: -kv[1])]
        acp = 1.0 - hcp

    # ── Devig + EV + Kelly ─────────────────────────────────────────────────────
    hr, ar = implied_prob(req.home_odds), implied_prob(req.away_odds)
    vig = round((hr+ar-1)*100, 2)
    ht, at = hr/(hr+ar), ar/(hr+ar)  # devigged true probs
    hev, aev = ev(hcp, req.home_odds), ev(acp, req.away_odds)
    hk,  ak  = kelly(hcp, req.home_odds, req.bankroll), kelly(acp, req.away_odds, req.bankroll)

    # ── Signal ─────────────────────────────────────────────────────────────────
    if sport == "TENNIS":
        # Win-probability sport (ATP + WTA): the margin proxy is too compressed for
        # the point-spread thresholds (a 61/39 match → edge ~1.1 → false NO_EDGE).
        # Score off the PROBABILITY edge = model win-prob − devigged market prob,
        # gated by EV. Winning-side-first: pick the side the model rates higher.
        home_edge_p = hcp - ht
        away_edge_p = acp - at
        best_edge_p = max(home_edge_p, away_edge_p)
        best_ev = max(hev, aev)
        edge = round(best_edge_p * 100, 2)  # reported in percentage points
        strength = ("STRONG"   if best_edge_p>=0.10 and best_ev>0.05
                    else "MODERATE" if best_edge_p>=0.05 and best_ev>0.02
                    else "WEAK"     if best_edge_p>=0.02 and best_ev>0
                    else "NO_EDGE")
        signal   = ("HOME_WIN" if home_edge_p>=away_edge_p and home_edge_p>=0.02 and hev>0
                    else "AWAY_WIN" if away_edge_p>home_edge_p and away_edge_p>=0.02 and aev>0
                    else "NO_EDGE")
    else:
        # Edge vs market = predicted margin minus market-expected margin (-spread)
        edge = round(pred_margin + req.spread, 2)
        ea   = abs(edge)
        best_ev = max(hev, aev)
        strength = ("STRONG" if ea>=5.0 and best_ev>0.05
                    else "MODERATE" if ea>=3.0 and best_ev>0.025
                    else "WEAK" if ea>=1.5 and best_ev>0.01
                    else "NO_EDGE")
        signal   = ("HOME_COVER" if edge>1.5 and hev>0 and hev>=aev
                    else "AWAY_COVER" if edge<-1.5 and aev>0 and aev>=hev
                    else "NO_EDGE")

    # ── Pick-quality grade (win-probability first) ───────────────────────────────
    # picked_prob = the model's win/cover prob for the side we're actually backing.
    picked_prob = (hcp if signal in ("HOME_WIN", "HOME_COVER")
                   else acp if signal in ("AWAY_WIN", "AWAY_COVER") else None)
    quality, quality_note = pick_quality(picked_prob, best_ev, signal != "NO_EDGE")
    # Rule 16 — the data behind the grade caps the grade.
    quality, quality_note, _fresh = freshness_guard(sport, quality, quality_note)
    if _fresh:
        extra["data_freshness"] = _fresh
    # Rule 0 — WINNING IS KING. Every graded pick carries a simulated answer to
    # "does this actually win?", driven by the MODEL's probability (not the
    # book's implied price). EV rides along but never sets the verdict.
    # Simulated for EVERY match, not only ones that clear the value gate. A PASS
    # on value still has a win probability, and that is the number the directive
    # ranks on — "does it win?" is asked first, "is it priced well?" second. When
    # there's no bet signal we simulate the side the MODEL favours, and say so.
    if picked_prob is not None:
        sim_prob = picked_prob
        sim_odds = (req.home_odds if signal in ("HOME_WIN", "HOME_COVER")
                    else req.away_odds)
        sim_side = "signalled pick"
    else:
        home_favoured = hcp >= acp
        sim_prob = hcp if home_favoured else acp
        sim_odds = req.home_odds if home_favoured else req.away_odds
        sim_side = (f"model-favoured side ({req.home_team if home_favoured else req.away_team})"
                    " — NO bet signal; shown so the win read exists even on a PASS")
    extra["win_simulation"] = {**wsim.simulate_single(sim_prob, _to_decimal(sim_odds)),
                               "side": sim_side}

    # Rule 28 across every sport — the niche context that matters HERE, which
    # differs completely by sport. Tennis: surface, conditions, stage, nerve.
    # Period sports: pace, quarter shape, start/close, variance.
    try:
        if sport == "TENNIS":
            extra["game_context"] = tnstyle.matchup(
                req.home_team, req.away_team,
                tour="wta" if (h_r or {}).get("tour") == "WTA" else "atp",
                surface=(req.surface or None))
        elif sport in ("NBA", "WNBA", "NFL", "NHL"):
            extra["game_context"] = pace.matchup(req.home_team, req.away_team,
                                                 sport.lower())
    except Exception as ce:                                    # noqa: BLE001
        extra["game_context"] = {"error": str(ce)[:150]}

    # WIN PROBABILITY OF THE PICK ITSELF — not just "who wins the match".
    # A pick can be over 21.5 games, over 2.5 goals, a handicap, a total or a
    # prop; each has its OWN probability of landing, and that is the number the
    # directive ranks on. Every market the model priced gets graded on the same
    # win-first bands, sorted so the most likely PICK is first. This is rule 0
    # (winning is king) applied across rule 5 (scan every market, no auto-ML).
    _ladder = extra.get("market_ladder") or []
    if _ladder:
        graded = []
        for m in _ladder:
            pr = m.get("prob")
            if pr is None:
                continue
            verdict, note = wsim._verdict(float(pr))
            graded.append({
                "market": m.get("market"),
                "win_prob": round(float(pr), 4),
                "verdict": verdict,
                "note": note,
                "loses_pct": round((1 - float(pr)) * 100, 1),
                # Price at which this pick is break-even + 5%: bet only at/above.
                "min_odds": m.get("min_odds"),
            })
        graded.sort(key=lambda g: -g["win_prob"])
        extra["simulated_ladder"] = graded
        if graded:
            extra["most_likely_pick"] = {
                **graded[0],
                "rule": "highest WIN PROBABILITY across every market priced for "
                        "this match — take this over a lower-probability side "
                        "unless the price is genuinely short (rule 0 then 1)",
            }

    # Rule 17 — cited external context (never overrides the engine, rule 15).
    if req.include_context:
        try:
            extra["market_context"] = mctx.match_context(
                sport, req.home_team, req.away_team)
        except Exception as ce:                                # noqa: BLE001
            extra["market_context"] = {"error": str(ce)[:150]}
        # NFL drive-by-drive simulator (no betting lines are read). Best effort,
        # 20 s budget, never allowed to break /predict; absent when include_context is false.
        if sport == "NFL":
            try:
                extra["drive_sim"] = _nfl_drive_sim_compact(req.home_team, req.away_team, req.neutral)
            except Exception as de:                            # noqa: BLE001
                extra["drive_sim"] = {"error": str(de)[:150]}
    if sport == "TENNIS" and picked_prob is not None:
        market_side = ht if signal == "HOME_WIN" else at
        quality, quality_note, stale_flag = stale_rank_guard(
            picked_prob, market_side, quality, quality_note)
        if stale_flag:
            extra["stale_rank_suspect"] = stale_flag

    # Rule 30, ENFORCED. A sport whose model was measured against real prices
    # and lost does not get to issue a standalone selection — the numbers stay
    # for comparison, the call to action is removed.
    return gate.gate(sport, {
        "sport": sport, "home_team": req.home_team, "away_team": req.away_team,
        "predicted_margin": round(pred_margin,2), "spread": req.spread,
        "model_edge": edge,
        "home_cover_prob": round(hcp,4), "away_cover_prob": round(acp,4),
        "home_ev_pct": round(hev*100,2), "away_ev_pct": round(aev*100,2),
        "home_kelly_usd": hk, "away_kelly_usd": ak,
        "home_true_prob": round(ht,4), "away_true_prob": round(at,4),
        "vig_pct": vig,
        "bet_signal": signal, "edge_strength": strength,
        "pick_quality": quality, "quality_note": quality_note,
        "home_ratings": h_r, "away_ratings": a_r,
        "model_mae": round(bundle["avg_mae"] if (bundle and model_used) else sigma, 2),
        "trained_on": bundle["trained_on"] if bundle else 0,
        "model_loaded": model_used,
        "profile": _wnba_profile(req.home_team, req.away_team) if sport == "WNBA" else None,
        # verified-coincidence ledger — tie-breaker display only, never math
        "omens": nv.omens_for(req.home_team, req.away_team, sport=sport.lower()),
        **extra,
    })

# ── Full soccer market board (1X2 / DC / DNB / O-U / BTTS / corners) ───────────
class SoccerMarketReq(BaseModel):
    home_team: str
    away_team: str
    # Default is a NORMAL home-and-away fixture. This used to default True for
    # the World Cup (all neutral grounds); that window closed and the club
    # season is what's wagerable now, so defaulting neutral was silently
    # zeroing each league's fitted home_advantage (La Liga 0.29 ≈ +34% home
    # goal rate). Callers on genuinely neutral ground pass neutral: true.
    neutral: bool = False
    referee: Optional[str] = None   # names the official, for the cards read
    rho: float = sm.DEFAULT_RHO   # Dixon-Coles draw/low-score correction
    simulate: bool = True         # Monte Carlo cross-check + correlated same-game markets
    n_sims: int = Field(120_000, ge=100, le=1_000_000)   # unbounded n_sims let one request pin the single API process
    # Optional book prices (American). Provide to get EV/edge per market.
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    dc_home_draw_odds: Optional[float] = None
    dc_away_draw_odds: Optional[float] = None
    dnb_home_odds: Optional[float] = None
    dnb_away_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None
    btts_no_odds: Optional[float] = None
    league: Optional[str] = Field(None, max_length=40)   # football-data code (E0, SP1...) or Odds API key: league intercept for corners


# ── Totals validation (rule 21) — measured, so the O/U line can be trusted ───
# The tennis games-total model ran 1.7-2.2 games long and cost a settled bet
# before anyone checked. The soccer goals model was put through the same
# walk-forward test (soccer_totals_backtest.py) and came back CLEAN: bias
# -0.012 goals over 1,311 games, every over-line inside noise. That is a result
# worth showing, because "the O/U model has been checked" is exactly what you
# want to know before backing a total.
_TOTALS_CALIB = BASE / "soccer" / "totals_calibration.json"
SOCCER_TOTALS_VALIDATION: dict = {}


def load_totals_validation() -> dict:
    global SOCCER_TOTALS_VALIDATION
    try:
        with open(_TOTALS_CALIB) as f:
            d = json.load(f)
        SOCCER_TOTALS_VALIDATION = {
            "measured_bias_goals": d.get("measured_bias_goals"),
            "n_games": d.get("n_games"),
            "correction_applied": bool(d.get("applied")),
            "offset_goals": d.get("offset_goals", 0.0),
            "window_from": d.get("window_from"),
            "verdict": ("calibrated — no correction needed"
                        if not d.get("applied") else
                        f"corrected by {d.get('offset_goals')} goals"),
            "method": "walk-forward monthly refits — no lookahead",
        }
    except Exception:
        SOCCER_TOTALS_VALIDATION = {}
    return SOCCER_TOTALS_VALIDATION


def grade_soccer_markets(markets: dict) -> list[dict]:
    """Every soccer market graded by P(THE PICK LANDS) — rule 0 across rule 5.

    The pick is not always "who wins": over 2.5 goals, BTTS, a double chance and
    a handicap each have their own probability of landing, and that is the number
    to rank on. Walks the derived board and flattens every real probability into
    one win-first list. Correct-score and corners are deliberately
    EXCLUDED — correct score is a lottery by construction, and the corners fit,
    though calibrated out of sample, was never tested against corner odds.
    """
    rows: list[dict] = []

    def add(name: str, prob):
        try:
            pr = float(prob)
        except (TypeError, ValueError):
            return
        if not 0.0 < pr <= 1.0:
            return
        verdict, note = wsim._verdict(pr)
        rows.append({"market": name, "win_prob": round(pr, 4), "verdict": verdict,
                     "note": note, "loses_pct": round((1 - pr) * 100, 1),
                     "min_odds": round(1.05 / pr, 2)})

    for k, v in (markets.get("1x2") or {}).items():
        add(f"1X2 {k}", v)
    for k, v in (markets.get("double_chance") or {}).items():
        add(f"double chance {k}", v)
    for k, v in (markets.get("draw_no_bet") or {}).items():
        add(f"DNB {k}", v)
    for line, sides in (markets.get("totals") or {}).items():
        for side, pr in (sides or {}).items():
            add(f"{side} {line} goals", pr)
    for k, v in (markets.get("btts") or {}).items():
        add(f"BTTS {k}", v)
    rows.sort(key=lambda r: -r["win_prob"])
    return rows


@app.post("/predict-soccer")
def predict_soccer(req: SoccerMarketReq):
    """
    Full World-Cup-ready soccer board. Unlike /predict (which devigged soccer
    as a 2-way market and ignored the draw), this prices every market from one
    score matrix (with odds: the live model's kickoff matrix, sm.live_score_matrix;
    without odds or with an explicit rho: Poisson + Dixon-Coles), then recommends draw-insured
    plays (Double Chance / Draw No Bet) when the favourite is better but the
    draw is live.
    """
    h_r = get_ratings("Soccer", req.home_team)
    a_r = get_ratings("Soccer", req.away_team)
    have_odds = None not in (req.home_odds, req.draw_odds, req.away_odds)
    intl = _intl_lambdas(req.home_team, req.away_team, req.neutral) if not have_odds else None
    club, club_league = (_club_lambdas(req.home_team, req.away_team, req.neutral)
                          if not have_odds and intl is None else (None, None))
    intl_teams = INTL_SOCCER_RATINGS.get("teams", {})
    # Ratings are ONLY needed for the no-odds fallback. With full 1X2 odds we
    # market-calibrate the lambdas (the sharp price beats any model), so a name
    # mismatch must NOT kill the board — common for WC nations (e.g. odds feed
    # "USA" vs ratings' "United States"). Refuse only when we have neither odds
    # nor ANY ratings source (data-fit or heuristic) to work from.
    if not have_odds and intl is None and club is None and (not h_r or not a_r):
        return {"status": "NO_DATA",
                "note": "no odds and team(s) not in soccer ratings — no model opinion",
                "home_ratings": h_r, "away_ratings": a_r}

    # Goal rates, in priority order:
    #   1. MARKET-CALIBRATED — fit to the devigged 1X2 when full odds exist.
    #      The sharp market beats any model; nothing below this is used if we have odds.
    #   2. DATA-FIT POISSON REGRESSION (INTERNATIONAL) — real match results
    #      (fit_soccer_ratings.py), not a hand-tuned heuristic. National teams only.
    #   3. DATA-FIT POISSON REGRESSION (CLUB) — same fitter, big-5 domestic
    #      leagues (fit_club_ratings.py). Only used when BOTH teams resolve to
    #      the same league's pool — see _club_lambdas docstring.
    #   4. HEURISTIC RATINGS — the old {"attack":1.4,"defense":1.2}-style default,
    #      last resort for a team with no real match history in either fit.
    calibrated = False
    lambda_source = "ratings_heuristic"
    _total_src = None                              # how the goal total was anchored (market-calibrated path only)
    if have_odds:
        dv0 = sm.devig_3way(req.home_odds, req.draw_odds, req.away_odds)
        # total-anchored (estimated from the 1X2 when no totals price): the 1X2-only fit mis-priced Over 2.5 by ~7 pts
        import soccer_total_anchor as _sat
        lh, la, _total_src = _sat.lambdas(dv0, live=(req.rho == sm.DEFAULT_RHO))
        calibrated = True
        lambda_source = "market_calibrated"
    elif intl is not None:
        lh, la = intl
        lambda_source = "data_fit_poisson_regression"
    elif club is not None:
        lh, la = club
        lambda_source = f"data_fit_poisson_regression_club({club_league})"
    else:
        home_boost = 1.0 if req.neutral else 1.3
        lh = max(0.3, h_r.get("attack", 1.4) * a_r.get("defense", 1.2) * home_boost)
        la = max(0.3, a_r.get("attack", 1.4) * h_r.get("defense", 1.2))

    rho_used = sm.ANCHORED_RHO if (calibrated and req.rho == sm.DEFAULT_RHO) else req.rho       # lambdas del mercado -> rho medido (-0.06), no el generico (-0.13)
    live_mat = calibrated and req.rho == sm.DEFAULT_RHO      # lambdas del mercado -> matriz del modelo en vivo al minuto 0 (ver sm.live_score_matrix)
    matrix = sm.live_score_matrix(lh, la) if live_mat else sm.score_matrix(lh, la, rho=rho_used)
    _lg = req.league or _infer_league(req.home_team, req.away_team)
    _form, _ = _league_form(_lg, req.home_team, req.away_team, req.referee, fetch=bool(req.league))
    book = sm.derive_markets(matrix)
    market_odds = sm.MarketOdds(
        home=req.home_odds, draw=req.draw_odds, away=req.away_odds,
        dc_home_draw=req.dc_home_draw_odds, dc_away_draw=req.dc_away_draw_odds,
        dnb_home=req.dnb_home_odds, dnb_away=req.dnb_away_odds,
        over_2_5=req.over_2_5_odds, under_2_5=req.under_2_5_odds,
        btts_yes=req.btts_yes_odds, btts_no=req.btts_no_odds,
    )
    rec = sm.recommend(book, req.home_team, req.away_team, market_odds)

    # 3-way devig + model-vs-market edge when full 1X2 odds are supplied.
    # market_recommendation runs the draw-insurance logic on the SHARP MARKET
    # probabilities — authoritative when ratings are unreliable (WC nat. teams).
    market_3way = None
    market_recommendation = None
    upset = None
    chaos = None
    if None not in (req.home_odds, req.draw_odds, req.away_odds):
        dv = sm.devig_3way(req.home_odds, req.draw_odds, req.away_odds)
        market_3way = {
            "devigged": {k: round(v, 4) for k, v in dv.items() if k != "vig_pct"},
            "vig_pct": dv["vig_pct"],
            "model_edge": {
                "home": round(book.home_win - dv["home"], 4),
                "draw": round(book.draw - dv["draw"], 4),
                "away": round(book.away_win - dv["away"], 4),
            },
        }
        market_recommendation = sm.recommend_1x2(
            dv["home"], dv["draw"], dv["away"], req.home_team, req.away_team,
            req.home_odds, req.draw_odds, req.away_odds,
        )
        fav_dec = sm.american_to_decimal(
            req.home_odds if dv["home"] >= dv["away"] else req.away_odds
        )
        upset = sm.upset_risk(dv["home"], dv["draw"], dv["away"], fav_decimal_odds=fav_dec)
        # Chaos engine read (per-match draw/upset grade + DRAW SCORE) on the
        # devigged market vs the Dixon-Coles model — wires the chaos engine into
        # the live soccer pick. Form (GF/GA) is omitted in this call, so those
        # components are skipped and the score renormalizes; nothing is invented.
        _draw_dec = sm.american_to_decimal(req.draw_odds)
        _ci = ce.MatchInput(
            home=ce.TeamForm(req.home_team, 0, 0, 0),
            away=ce.TeamForm(req.away_team, 0, 0, 0),
            market_home=dv["home"], market_draw=dv["draw"], market_away=dv["away"],
            fav_decimal_odds=fav_dec, draw_decimal_odds=_draw_dec,
            model_home=book.home_win, model_draw=book.draw, model_away=book.away_win,
        )
        _cr = ce.assess_match(_ci)
        chaos = {
            "grade": _cr.grade, "draw_score": _cr.draw_score,
            "favourite": _cr.favourite, "side": _cr.side, "market": _cr.market,
            "value_ok": _cr.value_ok, "evidence": _cr.evidence,
        }

    resp = {
        "status": "OK",
        "home_team": req.home_team, "away_team": req.away_team,
        "neutral_venue": req.neutral,
        "lambda_home": round(lh, 3), "lambda_away": round(la, 3),
        "lambda_source": lambda_source,
        "total_source": _total_src,
        # Rule 19 — what this model has actually been MEASURED to do in this
        # league. None = never backtested here, which is UNKNOWN, not "fine".
        "model_skill": league_skill(club_league),
        # Rule 28 — HOW the sides play, measured: tempo, finishing, game-state
        # split, discipline, set pieces, derby heat, and the referee's own
        # tendency. Description, never fed into the win probability.
        "game_context": (lambda h, a: tstyle.context(h, a, req.referee))(
            resolve_club(req.home_team, {t: v for lg in
                         (CLUB_SOCCER_RATINGS.get("leagues") or {}).values()
                         for t, v in (lg.get("teams") or {}).items()}) or req.home_team,
            resolve_club(req.away_team, {t: v for lg in
                         (CLUB_SOCCER_RATINGS.get("leagues") or {}).values()
                         for t, v in (lg.get("teams") or {}).items()}) or req.away_team),
        "method": ("MarketCalibrated+LiveModelKickoff" if live_mat else
                   f"{'MarketCalibrated' if calibrated else 'Ratings'}Poisson+DixonColes(rho={rho_used})"),
        "data_fit_ratings": ({
            "home": intl_teams.get(req.home_team), "away": intl_teams.get(req.away_team),
            "note": "eigen_rating = Keener eigenvector strength (higher = stronger); "
                    "attack/defense = Poisson regression coefficients on the log scale",
        } if (intl_teams.get(req.home_team) or intl_teams.get(req.away_team)) else
        {
            "league": club_league,
            # Same alias resolution _club_lambdas() used to compute lh/la above —
            # a raw dict lookup on the caller's name here (e.g. "Borussia
            # Dortmund") silently showed null even when the league fit and
            # aliased to "Dortmund" correctly, since only the alias key exists
            # in `teams`. Found 2026-09-08 diagnosing a live parlay leg.
            "home": (lambda _t: _t.get(resolve_club(req.home_team, _t) or ""))(
                CLUB_SOCCER_RATINGS.get("leagues", {}).get(club_league, {}).get("teams", {})),
            "away": (lambda _t: _t.get(resolve_club(req.away_team, _t) or ""))(
                CLUB_SOCCER_RATINGS.get("leagues", {}).get(club_league, {}).get("teams", {})),
            "note": "eigen_rating = Keener eigenvector strength (higher = stronger); "
                    "attack/defense = Poisson regression coefficients on the log scale, "
                    "fit within this league only — not comparable across leagues",
        } if club_league else None),
        "markets": {
            "1x2": {"home": round(book.home_win, 4), "draw": round(book.draw, 4),
                    "away": round(book.away_win, 4)},
            "double_chance": {"1X": round(book.dc_home_draw, 4),
                              "X2": round(book.dc_away_draw, 4),
                              "12": round(book.dc_home_away, 4)},
            "draw_no_bet": {"home": round(book.dnb_home, 4),
                            "away": round(book.dnb_away, 4)},
            "totals": {str(ln): {"over": round(v["over"], 4),
                                 "under": round(v["under"], 4)}
                       for ln, v in book.over_under.items()},
            "btts": {"yes": round(book.btts_yes, 4), "no": round(book.btts_no, 4)},
            "expected_total_goals": round(book.expected_total_goals, 3),
            "corners": sm.estimate_corners(lh, la, league=_lg, form=_form),
            "cards": sm.estimate_cards(lh, la, _form),
            "correct_score": book.correct_score,
        },
        "simulation": sm.simulate_match(lh, la, rho=rho_used, n_sims=req.n_sims) if req.simulate else None,
        "market_3way": market_3way,
        "market_recommendation": market_recommendation,
        "upset_risk": upset,
        "chaos": chaos,
        "failure_modes": {
            "kill_paths": {mk: fmod.match_kill_paths(matrix, mk)
                           for mk in ("ml_home", "ml_away", "under_2_5",
                                      "over_2_5", "btts_no", "dc_1x", "dc_x2")},
            "unmodelled": fmod.unmodelled("soccer"),
        },
        # verified-coincidence ledger — tie-breaker display only, never math
        "omens": nv.omens_for(req.home_team, req.away_team, sport="soccer"),
        "recommendation": rec,
        "profile": _soccer_profile(req.home_team, req.away_team),
        "home_ratings": h_r, "away_ratings": a_r,
    }
    # Rule 0 across rule 5 — grade EVERY market by how often THE PICK lands
    # (over 2.5 goals, BTTS, a double chance and a handicap each have their
    # own win probability; the pick is the MARKET, not automatically a side).
    resp["simulated_ladder"] = grade_soccer_markets(resp["markets"])
    if SOCCER_TOTALS_VALIDATION:
        resp["totals_validation"] = SOCCER_TOTALS_VALIDATION
    if resp["simulated_ladder"]:
        resp["most_likely_pick"] = {
            **resp["simulated_ladder"][0],
            "rule": "highest WIN PROBABILITY across every soccer market priced "
                    "here — winning first, price second (rules 0 then 1)",
        }

    # Rule 30, ENFORCED. This is the engine model_gate.py's docstring calls
    # out by name — soccer was measured against real prices and lost, so it
    # does not get to issue a standalone pick. Numbers stay for comparison
    # under a "_model" key; the call to action is removed.
    resp["model_gate"] = gate.status("SOCCER")
    if not resp["model_gate"]["standalone_allowed"]:
        resp["recommendation_model"] = resp["recommendation"]
        resp["recommendation"] = None
        if resp.get("market_recommendation") is not None:
            resp["market_recommendation_model"] = resp["market_recommendation"]
            resp["market_recommendation"] = None
        if resp.get("most_likely_pick") is not None:
            resp["most_likely_pick_model"] = resp["most_likely_pick"]
            resp["most_likely_pick"] = None
        resp["gate_note"] = (
            "Numbers shown for comparison only. Soccer's model was measured "
            "against real prices and lost, so it does not issue a standalone "
            "pick here (rule 30). Shop the price instead (line_shop.py)."
        )
    return resp


# ── Generic Poisson simulator: any sport, given two scoring rates ──────────────
# Sport-agnostic — soccer has its own /predict-soccer wiring above. This is for
# any other low/moderate-count two-team market (hockey goals, corners, cards...)
# where the CALLER supplies the lambdas (we never fabricate a rate for a sport
# with no data feed here — see global "no invented stats" rule).
class SimulateMatchReq(BaseModel):
    lambda_home: float = Field(..., ge=0, le=30)
    lambda_away: float = Field(..., ge=0, le=30)
    rho: float = Field(0.0, ge=-0.5, le=0.5)   # Dixon-Coles low-score correction; 0 = plain independent Poisson
    n_sims: int = Field(120_000, ge=100, le=1_000_000)
    max_count: int = Field(10, ge=1, le=40)    # highest home/away count the score matrix covers
    seed: Optional[int] = None
    sport: str = "GENERIC"  # label only, no sport-specific behavior


@app.post("/simulate-match")
def simulate_match_generic(req: SimulateMatchReq):
    """
    Sport-agnostic Poisson score matrix + Monte Carlo cross-check. Returns
    correct-score probabilities and simulated 1x2/BTTS/totals from two supplied
    scoring rates — no ratings lookup, no odds required, works for any sport
    with a caller-supplied lambda pair.
    """
    matrix = pm.score_matrix(req.lambda_home, req.lambda_away, max_count=req.max_count, rho=req.rho)
    home, drawp, away = pm.win_draw_loss(matrix)
    sim = pm.simulate_matches(matrix, n_sims=req.n_sims, seed=req.seed)
    return {
        "status": "OK",
        "sport": req.sport,
        "lambda_home": req.lambda_home, "lambda_away": req.lambda_away,
        "rho": req.rho,
        "method": f"Poisson+DixonColes(rho={req.rho})" if req.rho else "Poisson(independent)",
        "closed_form_1x2": {"home": round(home, 4), "draw": round(drawp, 4), "away": round(away, 4)},
        "correct_score": pm.correct_score_probs(matrix, top_n=10),
        "simulation": {
            "n_sims": req.n_sims,
            "simulated_1x2": {
                "home": pm.hit_rate(sim, pm.home_win),
                "draw": pm.hit_rate(sim, pm.draw),
                "away": pm.hit_rate(sim, pm.away_win),
            },
            "simulated_btts_yes": pm.hit_rate(sim, pm.btts_yes),
            "simulated_over_2_5": pm.hit_rate(sim, pm.over(2.5)),
        },
    }


# ── Live soccer pricing: time-decayed Poisson + asian-line EV ─────────────────
class AsianLineReq(BaseModel):
    market: str            # "total" | "handicap_home" | "handicap_away"
    line: float = Field(..., ge=-30, le=30)   # e.g. 4.25 for totals, -3.25 for a handicap
    price: float = Field(..., gt=1, lt=1000)  # DECIMAL price (asian_ev computes price - 1)
    side: str = Field("over", pattern="^(over|under)$")  # totals only; anything else raised ValueError -> 500


class SoccerLiveReq(BaseModel):
    league: str
    home: str
    away: str
    minute: Optional[int] = Field(None, ge=0, le=130)       # omitted -> auto-fetch from ESPN
    added: Optional[float] = Field(None, ge=0, le=20)       # minutes into the added time (minute 45 or 90); omitted -> from ESPN when fetched
    red_home: int = Field(0, ge=0, le=5)
    red_away: int = Field(0, ge=0, le=5)
    score_home: Optional[int] = Field(None, ge=0, le=30)
    score_away: Optional[int] = Field(None, ge=0, le=30)
    tempo_mult: Optional[float] = Field(None, ge=0.3, le=3.0)  # omitted -> derived from live shots-on-target
    total_sot: Optional[int] = Field(None, ge=0, le=100)
    lines: List[AsianLineReq] = Field(default_factory=list, max_length=20)


@app.post("/soccer-live")
def soccer_live_price(req: SoccerLiveReq):
    """
    Live fair probs for a club match (soccer_skill.md in-play discipline:
    remaining goals from the pre-match lambdas by stretch of the match, with
    score and red-card effects, see data/soccer/live_model.json; matrix offset
    by the current score). Prices supplied asian lines in a cold scenario and a
    tempo-adjusted one (bounded run-of-play multiplier from shots-on-target).
    """
    try:
        lam_h, lam_a = slive.lambdas_from_ratings(req.league, req.home, req.away)
    except KeyError as exc:
        return {"status": "NO_RATINGS", "error": str(exc)}

    minute, sh, sa, sot = req.minute, req.score_home, req.score_away, req.total_sot
    added, rh, ra = req.added, req.red_home, req.red_away
    live_meta = None
    if minute is None or sh is None or sa is None:
        try:
            state = slive.fetch_live_state(req.league, req.home)
            minute = state["minute"] if minute is None else minute
            sh = state["score_home"] if sh is None else sh
            sa = state["score_away"] if sa is None else sa
            sot = state["total_sot"] if sot is None else sot
            added = state.get("added") if added is None else added
            rh, ra = max(rh, state.get("red_home", 0)), max(ra, state.get("red_away", 0))
            live_meta = {"status": state["status"], "event": state["event_name"]}
        except Exception as exc:
            return {"status": "NO_LIVE_STATE", "error": str(exc)}

    tempo = req.tempo_mult
    if tempo is None:
        tempo = slive.tempo_multiplier(sot, minute) if sot is not None else 1.0

    probs_cold = slive.live_probs(lam_h, lam_a, minute, sh, sa, added=added, red_home=rh, red_away=ra)
    scenarios = {"cold": 1.0, "tempo": tempo}
    line_evs = []
    for ln in req.lines:
        row = {"market": ln.market, "line": ln.line, "side": ln.side, "price": ln.price}
        for name, mult in scenarios.items():
            totals, margins = slive.total_pmf(lam_h, lam_a, minute, sh, sa, tempo_mult=mult, added=added, red_home=rh, red_away=ra)
            if ln.market == "total":
                row[f"ev_{name}"] = round(slive.asian_ev(totals, ln.line, ln.price, ln.side), 4)
            elif ln.market in ("handicap_home", "handicap_away"):
                pmf = margins if ln.market == "handicap_home" else {-k: v for k, v in margins.items()}
                row[f"ev_{name}"] = round(slive.asian_handicap_ev(pmf, ln.line, ln.price), 4)
            else:
                row["error"] = f"unknown market {ln.market!r}"
                break
        line_evs.append(row)

    return {
        "status": "OK",
        "live": {"minute": minute, "added": added, "red_cards": f"{rh}-{ra}", "score": f"{sh}-{sa}", "total_sot": sot, **(live_meta or {})},
        "lambdas_prematch": {"home": round(lam_h, 3), "away": round(lam_a, 3)},
        "tempo_mult": round(tempo, 3),
        "probs": {k: round(v, 4) for k, v in probs_cold.items()},
        "lines": line_evs,
        "market_anchor_note": (
            "Rule 30: the standalone soccer model loses to the price. Treat model "
            "EV as a flag, not a bet signal — in-play vig runs ~7%+ and the book "
            "sees the run of play before the model does."
        ),
    }


# ── Venue + weather context for outdoor games (NFL/CFB) ────────────────────────
class VenueReq(BaseModel):
    city: str
    state: Optional[str] = None
    indoor: bool = False
    kickoff: str  # ISO 8601, e.g. "2026-09-07T18:00Z"


@app.post("/game-weather")
def game_weather_endpoint(req: VenueReq):
    """
    Wind/cold/precip context at kickoff — a flag for the pick report, never an
    invented probability shift (dome games short-circuit with NONE/no fetch).
    """
    venue = {"fullName": None, "address": {"city": req.city, "state": req.state}, "indoor": req.indoor}
    return gwx.game_weather(venue, req.kickoff)


# ── Chaos slate: per-match chaos grades + slate weather + tiered card ──────────
class ChaosTeam(BaseModel):
    name: str
    gf: float
    ga: float
    gp: int
    strength: Optional[float] = None


class ChaosMatch(BaseModel):
    home: ChaosTeam
    away: ChaosTeam
    market_home: float
    market_draw: float
    market_away: float
    fav_decimal_odds: float
    draw_decimal_odds: Optional[float] = None
    model_home: Optional[float] = None
    model_draw: Optional[float] = None
    model_away: Optional[float] = None
    home_tag: Optional[str] = None
    away_tag: Optional[str] = None
    injury_draw_nudge: Optional[float] = None
    injury_note: Optional[str] = None
    # candidate fields for staking (the pick the engine wants to size)
    win_prob: Optional[float] = None
    decimal_odds: Optional[float] = None
    market: Optional[str] = None
    side: Optional[str] = None


class ChaosSlateReq(BaseModel):
    matches: List[ChaosMatch]
    bankroll: float = 200.0


@app.post("/chaos-slate")
def chaos_slate(req: ChaosSlateReq):
    """
    Deterministic chaos pass over a whole slate: per-match chaos grade + DRAW
    SCORE (cited evidence), the soft slate-weather tilt, and a bankroll-tiered
    card (Normal/Mild/Wild) for the candidates supplied. No invented numbers —
    every score derives from the real inputs passed in.
    """
    results = []
    candidates = []
    for mm in req.matches:
        match = ce.MatchInput(
            home=ce.TeamForm(**mm.home.model_dump()),
            away=ce.TeamForm(**mm.away.model_dump()),
            market_home=mm.market_home, market_draw=mm.market_draw,
            market_away=mm.market_away, fav_decimal_odds=mm.fav_decimal_odds,
            draw_decimal_odds=mm.draw_decimal_odds,
            model_home=mm.model_home, model_draw=mm.model_draw, model_away=mm.model_away,
            home_tag=mm.home_tag, away_tag=mm.away_tag,
            injury_draw_nudge=mm.injury_draw_nudge, injury_note=mm.injury_note,
        )
        res = ce.assess_match(match)
        results.append(res)
        if mm.win_prob is not None and mm.market and mm.side:
            candidates.append(stk.Candidate(
                market=mm.market, side=mm.side, win_prob=mm.win_prob,
                decimal_odds=mm.decimal_odds, chaos_grade=res.grade,
                evidence="; ".join(res.evidence),
            ))

    weather = ce.slate_weather(results)
    card = stk.size_card(candidates, stk.TierConfig(bankroll=req.bankroll))
    return {
        "status": "OK",
        "weather": weather,
        "chaos": [
            {"favourite": r.favourite, "underdog": r.underdog, "grade": r.grade,
             "draw_score": r.draw_score, "side": r.side, "market": r.market,
             "value_ok": r.value_ok, "upset_level": r.upset_level,
             "evidence": r.evidence}
            for r in results
        ],
        "card": [
            {"tier": p.tier, "market": p.candidate.market, "side": p.candidate.side,
             "win_prob": p.candidate.win_prob, "stake_units": p.stake_units,
             "stake_usd": p.stake_usd, "evidence": p.candidate.evidence}
            for p in card
        ],
    }


# ── UFC / MMA full board (ML / method / rounds / distance) ─────────────────────
class UFCReq(BaseModel):
    fighter_a: str
    fighter_b: str
    scheduled_rounds: int = 3       # 3 = prelim/main-card, 5 = main event / title
    # Win-prob source (priority: explicit probs → moneyline → 50/50)
    a_win_prob: Optional[float] = None
    b_win_prob: Optional[float] = None
    ml_a: Optional[float] = None
    ml_b: Optional[float] = None
    # Fighter finish profiles (omit → documented UFC empirical priors, flagged)
    a_finish_rate: Optional[float] = None
    a_ko_share: Optional[float] = None
    a_sub_share: Optional[float] = None
    b_finish_rate: Optional[float] = None
    b_ko_share: Optional[float] = None
    b_sub_share: Optional[float] = None
    # Optional derivative odds for EV
    fav_ko_odds: Optional[float] = None
    fav_dec_odds: Optional[float] = None
    not_distance_odds: Optional[float] = None
    goes_distance_odds: Optional[float] = None


@app.post("/predict-ufc")
def predict_ufc(req: UFCReq):
    """
    Full UFC board from one fight model. No ratings file needed — win prob comes
    from explicit estimates or the devigged moneyline; method/round/distance
    markets use fighter finish profiles when supplied, else documented UFC-wide
    empirical priors (flagged in data_note).
    """
    a = um.Fighter(req.fighter_a, req.a_win_prob, req.a_finish_rate,
                   req.a_ko_share, req.a_sub_share)
    b = um.Fighter(req.fighter_b, req.b_win_prob, req.b_finish_rate,
                   req.b_ko_share, req.b_sub_share)
    moneyline = (req.ml_a, req.ml_b) if None not in (req.ml_a, req.ml_b) else None
    rounds = 5 if req.scheduled_rounds == 5 else 3

    fb = um.build_fight(a, b, scheduled_rounds=rounds, moneyline=moneyline)
    odds = um.UFCOdds(ml_a=req.ml_a, ml_b=req.ml_b, fav_ko=req.fav_ko_odds,
                      fav_dec=req.fav_dec_odds, not_distance=req.not_distance_odds,
                      goes_distance=req.goes_distance_odds)
    rec = um.recommend(fb, odds)

    return {
        "status": "OK",
        "fighter_a": fb.name_a, "fighter_b": fb.name_b,
        "scheduled_rounds": fb.scheduled_rounds,
        "method": "FightModel(finish_split+round_decay)",
        "markets": {
            "moneyline": {fb.name_a: round(fb.p_a, 4), fb.name_b: round(fb.p_b, 4)},
            "method": {
                fb.name_a: {"ko": round(fb.a_ko, 4), "sub": round(fb.a_sub, 4),
                            "dec": round(fb.a_dec, 4)},
                fb.name_b: {"ko": round(fb.b_ko, 4), "sub": round(fb.b_sub, 4),
                            "dec": round(fb.b_dec, 4)},
                "grouped": {"ko_any": round(fb.ko_any, 4),
                            "sub_any": round(fb.sub_any, 4),
                            "decision_any": round(fb.decision_any, 4)},
            },
            "distance": {"goes_distance": round(fb.goes_distance, 4),
                         "not_distance": round(fb.not_distance, 4)},
            "round_totals": fb.round_totals,
            "finish_by_round": fb.finish_by_round,
        },
        "recommendation": rec,
        "used_empirical_priors": fb.used_empirical,
        "failure_modes": {"unmodelled": fmod.unmodelled("ufc")},
        # verified-coincidence ledger — tie-breaker display only, never math
        "omens": nv.omens_for(req.fighter_a, req.fighter_b, sport="ufc"),
    }


# ── Full board (every priceable market) + slate auto-scan ─────────────────────
import scan_slate as ss


def _d2a(d: float) -> float:
    return (d - 1) * 100 if d >= 2 else -100 / (d - 1)


def _infer_league(home: str, away: str) -> Optional[str]:
    """Domestic league from the club ratings when both teams resolve to it (cups and 'Europe' pools skipped)."""
    aliases = sm._corners_model()["aliases"]
    for name, data in (CLUB_SOCCER_RATINGS.get("leagues") or {}).items():
        teams = data.get("teams", {})
        if name in aliases and resolve_club(home, teams) and resolve_club(away, teams):
            return name
    return None


def _league_form(league: Optional[str], home: str, away: str, referee: Optional[str] = None,
                 fetch: bool = True) -> tuple[Optional[dict], str]:
    """football-data form of the league (soccer_league_form.match_form) for corners and cards -> (form or None, why not).
    fetch=False (league inferred, not asked for): cache only, so the main board never waits on football-data."""
    if not league:
        return None, "no league given (pass league: E0, E1, SP1, I1, D1, F1 or the Odds API key)"
    code = sm._corners_model()["aliases"].get(league, league)
    if code not in sm._corners_model()["leagues"]:
        return None, f"league {league} has no football-data model"
    try:
        import soccer_league_form as _lf
        form = _lf.match_form(code, home, away, referee, fetch=fetch)
    except LookupError as e:                     # cache only and not cached yet
        return None, f"football-data for {code}: {e}"
    except Exception as e:                       # football-data offline or malformed: corners fall back to the base model
        return None, f"football-data unavailable for {code}: {type(e).__name__}"
    return (form, "ok") if form else (None, f"team not found with certainty in {code} football-data")


def _h2_ratio(p_win: float, side: str) -> float:
    """razon real/modelo de 'gana por 2+' segun la P de victoria (24,000 partidos de cierre, data/soccer_handicap_cal.json): el modelo Poisson+Dixon-Coles sobreestima la
    diferencia de 2+ goles ~1.1-1.3 pp (ganar por 1 es mas frecuente que lo que dice la matriz)."""
    try:
        import json as _j
        t = _j.loads((Path(__file__).parent.parent / "data" / "soccer_handicap_cal.json").read_text())[side]
        for b in t:
            if b["lo"] <= p_win < b["hi"] and b["model"] > 0 and b["n"] >= 200:
                return max(0.7, min(1.1, b["real"] / b["model"]))
    except Exception:
        pass
    return 1.0


def _to_fair(obj):
    """Turn every model probability in a board into its fair decimal price, so
    the user can compare to the book and fire when the book is >= fair. Only
    real probabilities get a number — nothing is invented."""
    if isinstance(obj, dict):
        return {k: _to_fair(v) for k, v in obj.items()}
    if isinstance(obj, (int, float)) and 0 < obj <= 1:
        return round(1.0 / obj, 2)
    return obj


class FullBoardReq(BaseModel):
    home_team: str = "Home"
    away_team: str = "Away"
    home_odds: float = Field(..., gt=1, lt=1000)   # decimal 1X2 — <= 1 divided by zero (500) or priced garbage
    draw_odds: float = Field(..., gt=1, lt=1000)
    away_odds: float = Field(..., gt=1, lt=1000)
    rho: float = Field(sm.DEFAULT_RHO, ge=-0.5, le=0.5)
    over_odds: Optional[float] = Field(None, gt=1, lt=1000)    # decimal O/U 2.5 (opcional): ancla el total de goles al mercado en vez de estimarlo del 1X2
    under_odds: Optional[float] = Field(None, gt=1, lt=1000)
    ou_line: float = Field(2.5, gt=0, le=20)                   # linea del O/U que se manda (2.5 por defecto)
    league: Optional[str] = Field(None, max_length=40)         # codigo football-data (E0, SP1...) o llave Odds API: corners por liga, forma y tarjetas
    referee: Optional[str] = Field(None, max_length=60)        # arbitro (solo Premier y Championship publican arbitro en football-data)


@app.post("/full-board")
def full_board(req: FullBoardReq):
    """Every market the engine can HONESTLY price from the 1X2, plus a flagged
    corners proxy and explicit NO-DATA markers for cards/props (no invention)."""
    dv = sm.devig_3way(_d2a(req.home_odds), _d2a(req.draw_odds), _d2a(req.away_odds))
    import soccer_total_anchor as _sat
    live = req.rho == sm.DEFAULT_RHO               # por defecto: matriz del modelo en vivo al minuto 0; un rho explicito pide Dixon-Coles
    if req.over_odds and req.under_odds:
        _po = (1 / req.over_odds) / (1 / req.over_odds + 1 / req.under_odds)
        lh, la, _total_src = _sat.lambdas(dv, float(req.ou_line), _po, live=live)
    else:
        lh, la, _total_src = _sat.lambdas(dv, live=live)             # goal total anchored (1X2-only fit put Over 2.5 ~7 pts low)
    mat = sm.live_score_matrix(lh, la) if live else sm.score_matrix(lh, la, rho=req.rho)
    N, M = len(mat), len(mat[0])
    b = sm.derive_markets(mat)
    P = lambda c: round(sum(mat[h][a] for h in range(N) for a in range(M) if c(h, a)), 4)
    _r = (lambda p, side: 1.0) if live else _h2_ratio        # la matriz en vivo ya acierta 'gana por 2+' (22.0% vs 21.7% real); la razon era para Dixon-Coles
    _lg = req.league or _infer_league(req.home_team, req.away_team)
    _form, _form_why = _league_form(_lg, req.home_team, req.away_team, req.referee, fetch=bool(req.league))
    _hm1 = min(0.999, P(lambda h, a: h - a > 1) * _r(b.home_win, "home"))        # gana por 2+ (local), calibrado con datos reales
    _am1 = min(0.999, P(lambda h, a: a - h > 1) * _r(b.away_win, "away"))
    return {
        "status": "OK", "home": req.home_team, "away": req.away_team,
        "total_source": _total_src,
        "expected_total_goals": round(b.expected_total_goals, 3),
        "markets_priced": {
            "1x2": {"home": round(b.home_win, 4), "draw": round(b.draw, 4), "away": round(b.away_win, 4)},
            "double_chance": {"1X": round(b.dc_home_draw, 4), "X2": round(b.dc_away_draw, 4), "12": round(b.dc_home_away, 4)},
            "draw_no_bet": {"home": round(b.dnb_home, 4), "away": round(b.dnb_away, 4)},
            "btts": {"yes": round(b.btts_yes, 4), "no": round(b.btts_no, 4)},
            "totals": {str(ln): v for ln, v in b.over_under.items()},
            "team_goals": {"home_1plus": P(lambda h, a: h >= 1), "home_2plus": P(lambda h, a: h >= 2),
                           "away_1plus": P(lambda h, a: a >= 1), "away_2plus": P(lambda h, a: a >= 2)},
            "handicap": {"home_-1": round(_hm1, 4), "home_+1": P(lambda h, a: h - a > -1),
                         "away_-1": round(_am1, 4), "away_+1": P(lambda h, a: a - h > -1)},
        },
        "corners_proxy": sm.estimate_corners(lh, la, league=_lg, form=_form),
        "cards": sm.estimate_cards(lh, la, _form),
        "fair_odds": _to_fair({
            "1x2": {"home": b.home_win, "draw": b.draw, "away": b.away_win},
            "double_chance": {"1X": b.dc_home_draw, "X2": b.dc_away_draw, "12": b.dc_home_away},
            "draw_no_bet": {"home": b.dnb_home, "away": b.dnb_away},
            "btts": {"yes": b.btts_yes, "no": b.btts_no},
            "totals": {str(ln): v for ln, v in b.over_under.items()},
            "team_goals": {"home_1plus": P(lambda h, a: h >= 1), "home_2plus": P(lambda h, a: h >= 2),
                           "away_1plus": P(lambda h, a: a >= 1), "away_2plus": P(lambda h, a: a >= 2)},
            "handicap": {"home_-1": round(_hm1, 4), "home_+1": P(lambda h, a: h - a > -1),
                         "away_-1": round(_am1, 4), "away_+1": P(lambda h, a: a - h > -1)},
        }),
        "how_to_fire": ("book decimal >= fair_odds = +EV, fire it. within ~3% of "
                        "fair = roughly fair, your call. corners come from a fit on 16,862 "
                        "matches, calibrated but never tested against corner odds. cards/props have NO fair number — never fire "
                        "off an invented one."),
        "needs_data": {
            "cards_bookings": ("priced from football-data league form" if _form else
                               f"no card price: {_form_why} (never invented)"),
            "player_props": "no per-90 player feed — Phase 2 (no fair odds, never invented)",
        },
    }


class SlateGameReq(BaseModel):
    name: str
    h2h: List[float]
    totals: Optional[List[List[float]]] = None
    btts: Optional[List[float]] = None
    dc_x2: Optional[float] = None
    dc_1x: Optional[float] = None


class SlateReq(BaseModel):
    games: List[SlateGameReq]


@app.post("/scan-slate")
def scan_slate_endpoint(req: SlateReq):
    """Rank the best +EV edge per game across a whole slate (same engine)."""
    out = []
    for g in req.games:
        r = ss.scan_game(g.model_dump())
        out.append({
            "name": r["name"], "xg_total": r["xg_total"], "vig_pct": r["devig"]["vig_pct"],
            "edges": [{"market": m, "ev": round(ev, 4), "model_prob": round(p, 4)}
                      for m, ev, p in r["edges"]],
        })
    plays = sorted(
        ({"name": o["name"], **o["edges"][0]} for o in out),
        key=lambda x: x["ev"], reverse=True)
    return {"status": "OK", "value_gate": ss.VALUE_GATE,
            "games": out, "plays": [p for p in plays if p["ev"] >= ss.VALUE_GATE]}


# ── Sofascore — on-demand cross-check tool (unofficial API, see sofascore.py) ──
# NOT wired into the automatic pick pipeline — this is a verification tool for
# spot-checking a model read against a second real source (found valuable
# 2026-07-01 confirming/correcting real H2H claims), not a silent replacement
# for the app's own data-fit models. Every route is best-effort: Sofascore's
# API is unofficial/undocumented and may block datacenter IPs or change
# shape without notice — a failure here means check connectivity/schema
# drift, not that the underlying fact is wrong.
@app.get("/sofascore/player")
def sofascore_player(name: str, pages: int = 2):
    """Search + recent form + current streak for a tennis player."""
    try:
        profile = sofa.player_profile(name, pages=pages)
        if profile is None:
            return {"status": "NOT_FOUND", "note": f"no tennis player matched '{name}'"}
        return {"status": "OK", **profile}
    except Exception as e:
        return {"status": "ERROR", "error": str(e),
                "note": "Sofascore call failed — unofficial API, may be blocked/rate-limited/changed"}


@app.get("/sofascore/h2h")
def sofascore_h2h(home: str, away: str, max_pages: int = 5):
    """Head-to-head record between two players — found by scanning the home
    player's recent match history for a meeting with the away player, then
    pulling that event's career H2H summary."""
    try:
        h_entity = sofa.search_player(home)
        if not h_entity:
            return {"status": "NOT_FOUND", "note": f"no tennis player matched '{home}'"}
        event = sofa.find_shared_event(h_entity["id"], away, max_pages=max_pages)
        if not event:
            return {"status": "NO_MEETING_FOUND",
                     "note": f"no meeting between '{home}' and '{away}' in the last "
                             f"{max_pages} page(s) of {home}'s match history"}
        summary = sofa.h2h_summary(event["id"])
        return {"status": "OK", "event_id": event["id"], **summary}
    except Exception as e:
        return {"status": "ERROR", "error": str(e),
                "note": "Sofascore call failed — unofficial API, may be blocked/rate-limited/changed"}


@app.get("/sofascore/odds/{event_id}")
def sofascore_odds(event_id: int):
    """Pre-match markets (decimal odds) for a specific Sofascore event id —
    get the id from /sofascore/h2h's response for a known matchup."""
    try:
        return {"status": "OK", "markets": sofa.match_odds(event_id)}
    except Exception as e:
        return {"status": "ERROR", "error": str(e),
                "note": "Sofascore call failed — unofficial API, may be blocked/rate-limited/changed"}


@app.get("/sofascore/stats/{event_id}")
def sofascore_stats(event_id: int):
    """Per-match statistics (aces, serve %, points, games) for a specific
    Sofascore event id."""
    try:
        return {"status": "OK", "statistics": sofa.match_statistics(event_id)}
    except Exception as e:
        return {"status": "ERROR", "error": str(e),
                "note": "Sofascore call failed — unofficial API, may be blocked/rate-limited/changed"}


class PlayerPropReq(BaseModel):
    sport: str            # nba | wnba | nfl | soccer | mlb (statsapi game logs)
    player: str
    stat: str             # points/rebounds/assists, shots/shots_on_target, *_yards/tackles/sacks...
    line: float = Field(..., gt=0, le=1000)
    odds_over: Optional[float] = Field(None, gt=1, lt=1000)    # offered decimal price, if user has one
    odds_under: Optional[float] = Field(None, gt=1, lt=1000)
    teammates_out: Optional[List[str]] = Field(None, max_length=30)  # ruled-out teammates -> vacuum model
    opponent: Optional[str] = None             # opposing team -> defense-allowed factor


@app.post("/player-prop")
def player_prop(req: PlayerPropReq):
    """Simulate one player prop from REAL game logs (ESPN / Sofascore, free —
    no quota keys). Live network per call: real usage only, never debug."""
    try:
        return props.simulate_player_prop(
            req.sport, req.player, req.stat, req.line,
            odds_over=req.odds_over, odds_under=req.odds_under,
            teammates_out=req.teammates_out, opponent=req.opponent)
    except Exception as e:
        return {"status": "ERROR", "error": str(e),
                "note": "game-log fetch failed — free public API, may be blocked/changed"}


@app.get("/team-ratings/{sport}")
def team_ratings(sport: str):
    """Offensive/defensive ratings per team (off_rating >1 = strong offense,
    def_rating <1 = strong defense). Served from data/team_off_def.json,
    rebuilt from ESPN when older than 24h."""
    sport = sport.lower()
    if sport not in tod.SPORTS:
        return {"status": "UNSUPPORTED", "known": list(tod.SPORTS)}
    try:
        table = tod.get_table(sport)
        return {"status": "OK", "sport": sport, **table}
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


CLUB_RATINGS_FILE = Path(__file__).parent.parent / "data" / "soccer" / "club_ratings.json"


@app.get("/club-ratings")
def club_ratings():
    """Domestic club soccer attack/defense (Poisson regression, fit per league
    in fit_club_ratings.py) — flattened to one lookup table, team-keyed and
    tagged with its league so the frontend can fuzzy-match a matchup team.
    NOTE sign convention differs from /team-ratings: here higher defense =
    stronger D (it's subtracted from the opponent's expected goals), not a
    ratio-to-league-average like the international off/def table."""
    if not CLUB_RATINGS_FILE.exists():
        return {"status": "NOT_BUILT",
                "note": "run scripts/fit_club_ratings.py after fetch_club_results.py"}
    try:
        raw = json.loads(CLUB_RATINGS_FILE.read_text())
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}

    teams: dict = {}
    for league, block in (raw.get("leagues") or {}).items():
        if league == "Europe":
            continue  # pooled cross-league fit — same teams as the 5 domestic leagues, would just duplicate keys
        for name, t in (block.get("teams") or {}).items():
            if t.get("attack") is None or t.get("defense") is None:
                continue
            teams[f"{league}:{name.lower()}"] = {
                "display": name, "league": league,
                "attack": round(t["attack"], 4), "defense": round(t["defense"], 4),
                "eigen_rating": t.get("eigen_rating"), "n_matches": t.get("n_matches"),
                # human-friendly search phrases for this fitted name — see
                # _REVERSE_CLUB_ALIASES docstring above.
                "aliases": _REVERSE_CLUB_ALIASES.get(name, []),
            }
    return {"status": "OK", "generated_at": raw.get("generated_at"),
            "leagues": [l for l in raw.get("leagues", {}) if l != "Europe"], "teams": teams}


# ── New-coverage models (Jul 17 2026 — sports the coverage gate used to block).
# All pure-local reads of fetched data files; refetch via their fetch_* scripts.
class MLBGameReq(BaseModel):
    home: str
    away: str
    total_line: Optional[float] = None
    spread_home: float = -1.5
    use_probables: bool = True


@app.post("/predict-mlb")
def predict_mlb(req: MLBGameReq):
    """MLB ML / run line / total / team totals — NB matrix (phi fitted on this
    season's games) + probable-starter adjustment. Backtested 2026-05-15+:
    59.0% ML acc with pitchers vs 52.8% without (see mlb_game_model.backtest)."""
    out = mgm.predict(req.home, req.away, req.total_line,
                      req.spread_home, req.use_probables)
    # ── Market ladder (all-sports rule: never a bare pass — rank every
    # priceable market by win prob with its +5% EV floor) ─────────────────────
    try:
        ladder: dict = {}
        ml = out.get("ml") or {}
        if ml:
            ladder["home_ml"], ladder["away_ml"] = ml.get("home"), ml.get("away")
        rl = out.get("run_line") or {}
        for k, v in rl.items():
            if k != "push" and v is not None:
                ladder[f"run_line {k}"] = v
        t = out.get("total") or {}
        if t.get("line") is not None:
            ladder[f"over_{t['line']}"] = t.get("p_over")
            ladder[f"under_{t['line']}"] = t.get("p_under")
        # team totals: the half-line nearest a coin flip is the bettable one
        for side, cdf in (out.get("team_total_cdf") or {}).items():
            if not cdf:
                continue
            line, p_under = min(cdf.items(), key=lambda kv: abs(kv[1] - 0.5))
            ladder[f"{side}_team_under_{line}"] = float(p_under)
            ladder[f"{side}_team_over_{line}"] = 1.0 - float(p_under)
        out["market_ladder"] = [
            {"market": k, "prob": round(float(p), 3),
             "min_odds": round(1.05 / float(p), 2) if p else None}
            for k, p in sorted(ladder.items(), key=lambda kv: -(kv[1] or 0))
            if p is not None]
    except Exception:                                          # noqa: BLE001
        pass
    return out


class VolleyReq(BaseModel):
    team_a: str
    team_b: str
    gender: str = "men"           # men | women


@app.post("/predict-volleyball")
def predict_volleyball(req: VolleyReq):
    """FIVB WR logistic (scale MLE-fitted on real results) + set markets."""
    return vbm.predict(req.team_a, req.team_b, req.gender)


class LMBReq(BaseModel):
    home: str
    away: str


@app.post("/predict-lmb")
def predict_lmb(req: LMBReq):
    """LMB ML + expected runs from statsapi run rates (fitted pyth + real HFA)."""
    return lmbm.predict(req.home, req.away)


class CricketReq(BaseModel):
    team_a: str
    team_b: str
    fmt: str = "t20i"             # t20i | odi | test


@app.post("/cricket-context")
def cricket_context(req: CricketReq):
    """ICC ratings + win prob (logistic MLE-fitted on real results per format;
    a format without a fit still refuses the number and says why)."""
    return ckm.compare(req.team_a, req.team_b, req.fmt)


class TennisGamesReq(BaseModel):
    player_a: str
    player_b: str
    games_line: Optional[float] = None
    handicap_a: Optional[float] = None
    best_of: int = 3
    target_match_prob_a: Optional[float] = None   # pass /predict's prob to calibrate level


class TennisLiveReq(BaseModel):
    player_a: str
    player_b: str
    sets_a: int = 0
    sets_b: int = 0
    games_a: int = 0
    games_b: int = 0
    server: int = 0                       # 0 = player_a serving
    best_of: int = 3
    target_match_prob_a: Optional[float] = None
    pts_a: Optional[str] = None            # puntos del juego en curso: '0','15','30','40','A' (opcional)
    pts_b: Optional[str] = None


class ScanMatch(BaseModel):
    player_a: str
    player_b: str
    match_prob_a: Optional[float] = None
    best_of: int = 3
    ml: Optional[dict] = None
    games_handicap: Optional[dict] = None
    games_total: Optional[dict] = None
    set_handicap: Optional[dict] = None
    wins_a_set: Optional[dict] = None


class ScanBoardReq(BaseModel):
    board: List[ScanMatch]
    min_ev: float = tsc.MIN_EV
    min_win_prob: float = tsc.MIN_WIN_PROB


@app.post("/tennis-scan")
def tennis_scan(req: ScanBoardReq):
    """Scan a whole tennis board for +EV markets, ranked WINNING FIRST.

    Exists because the 2026-08-19 Cincinnati value was in the underdog GAMES
    handicaps, not in any moneyline — found by hand that day. Hand-found edges
    do not scale. This prices ML, both sides of every posted handicap line,
    totals, the set handicap and wins-a-set for every match on the card.
    """
    return tsc.scan_board([m.model_dump(exclude_none=True) for m in req.board],
                          req.min_ev, req.min_win_prob)


@app.post("/tennis-live")
def tennis_live_state(req: TennisLiveReq):
    """Live win probabilities from the ACTUAL score — sets AND games.

    `tennis_live.live_win_prob` only ever read the SET score, so a player 4-3 up
    in the opening set got no adjustment at all (sets still 0-0). This simulates
    the match forward from the real position using measured hold probabilities,
    and prices the markets a live ticket rides on: match, the set in progress,
    and "wins at least one set".
    """
    d = tgm.predict(req.player_a, req.player_b, best_of=req.best_of,
                    target_match_prob_a=req.target_match_prob_a)
    if not isinstance(d, dict) or "serve_point_prob" not in d:
        return {"status": "NO_DATA", "note": "serve stats missing for one player",
                "detail": d}
    ka, kb = d["player_a"], d["player_b"]
    live = tgm.live_state_probs(d["serve_point_prob"][ka], d["serve_point_prob"][kb],
                                req.sets_a, req.sets_b, req.games_a, req.games_b,
                                req.server, req.best_of, pts_a=req.pts_a, pts_b=req.pts_b)
    pre = d.get("match_prob", {}).get(ka)
    return {"status": "OK", "player_a": ka, "player_b": kb,
            "pregame_match_prob_a": pre, **live,
            "swing_vs_pregame": (round(live["match_prob_a"] - pre, 4)
                                 if pre is not None and not live["decided"] else None)}


@app.post("/tennis-games")
def tennis_games(req: TennisGamesReq):
    """Games totals / game handicap simulated from measured serve stats."""
    return tgm.predict(req.player_a, req.player_b, req.games_line,
                       req.handicap_a, req.best_of, req.target_match_prob_a)


# ── Linemate — free multi-book prices, injuries, ATS records (no key) ────────
# Fills gaps the paid Odds API never covered: 32 books instead of 3, real
# per-team ATS/total hit records, and injury lists that include preseason
# coach's-decision inactives. Unofficial upstream — every route degrades to an
# error payload rather than taking the board down with it.

def _linemate(fn, league: str):
    try:
        return {"status": "OK", "league": league, "data": fn(league)}
    except lmt.LinemateError as e:
        return {"status": "UNAVAILABLE", "league": league, "note": str(e), "data": None}


# ── Betting Insider — FREE Pinnacle open/current + real line movement ────────
# The only genuine CLV feed the app has (global rule 4). Covers mlb/nfl/nba/nhl
# only — soccer and tennis raise rather than return a stub.

@app.get("/insider/signals/{sport}")
def insider_signals(sport: str):
    try:
        rows = tbi.signals(sport)
        return {"status": "OK", "sport": sport, "count": len(rows), "data": rows}
    except tbi.BettingInsiderError as e:
        return {"status": "UNAVAILABLE", "sport": sport, "note": str(e), "data": None}


@app.get("/insider/sharp-moves/{sport}")
def insider_sharp_moves(sport: str, min_move_pct: float = 5.0):
    """Props whose PINNACLE price moved >= min_move_pct since open — the sharp
    read. Soft-book drift is noise; Pinnacle moving is signal."""
    try:
        rows = tbi.sharp_moves(sport, min_move_pct)
        return {"status": "OK", "sport": sport, "count": len(rows), "data": rows}
    except tbi.BettingInsiderError as e:
        return {"status": "UNAVAILABLE", "sport": sport, "note": str(e), "data": None}


@app.get("/f1/driver/{name}")
def f1_driver_route(name: str):
    """Reliability, racecraft and grid conversion for one driver."""
    out = f1.driver(name)
    return out or {"error": "NO_PROFILE", "driver": name,
                   "note": f"unknown driver, ambiguous surname, or fewer than "
                           f"{f1.MIN_RACES} races on file"}


@app.get("/f1/circuit/{cid}")
def f1_circuit_route(cid: str):
    """Overtaking difficulty and attrition at one circuit."""
    out = f1.circuit(cid)
    return out or {"error": "NO_PROFILE", "circuit": cid}


@app.get("/f1/teammates/{constructor}")
def f1_teammates_route(constructor: str):
    """Teammate head-to-head — the only F1 comparison that holds the car equal."""
    out = f1.teammates(constructor)
    return out or {"error": "NO_PROFILE", "constructor": constructor}


@app.get("/tennis-style/{player}")
def tennis_style_route(player: str, tour: str = "atp"):
    """Surface / conditions / stage / nerve profile for one player."""
    out = tnstyle.profile(player, tour)
    return out or {"error": "TOO_FEW_MATCHES", "player": player,
                   "note": f"fewer than {tnstyle.MIN_TOTAL} matches on file"}


@app.get("/pace/{sport}/{team}")
def pace_route(sport: str, team: str):
    """Pace, period shape, start/close and variance for a period sport."""
    out = pace.profile(team, sport)
    return out or {"error": "TOO_FEW_GAMES", "team": team, "sport": sport}


@app.get("/pace/{sport}")
def pace_league_route(sport: str):
    """League baseline a team's pace is fast or slow AGAINST."""
    out = pace.league_shape(sport)
    return out or {"error": "NO_DATA", "sport": sport,
                   "note": "run fetch_period_scores.py for this sport"}


@app.get("/style/{team}")
def team_style_route(team: str):
    """Measured playing profile for one club."""
    out = tstyle.style(team)
    return out or {"error": "TOO_FEW_MATCHES", "team": team,
                   "note": f"fewer than {tstyle.MIN_MATCHES} matches on file"}


@app.get("/referee/{name}")
def referee_route(name: str):
    out = tstyle.referee(name)
    return out or {"error": "TOO_FEW_MATCHES", "referee": name}


@app.get("/referees")
def referee_table_route(min_matches: int = 15):
    return {"referees": [r for r in tstyle.referee_table()
                         if r["matches"] >= min_matches]}


@app.get("/line-shop/{target}")
def line_shop_scan(target: str, min_books: int = lshop.MIN_BOOKS,
                   min_edge: float = lshop.DEFAULT_MIN_EDGE):
    """Outlier prices against a MULTI-BOOK consensus — free, no quota.

    Replaces the 3-book Odds API gap scan, which needed two of
    pinnacle/draftkings/fanduel on the same market and so compared ~1 game a
    slate before reporting "market efficient" — a statement about coverage, not
    about the market. Here each book's own price is devigged, the MEDIAN across
    books is the consensus, and the best price is scored against it.
    """
    fn = lshop.scan if target.islower() and target in lmt.LEAGUES else lshop.scan_sport
    return fn(target, min_books=min_books, min_edge=min_edge)


@app.get("/linemate/leagues")
def linemate_leagues():
    return {"leagues": lmt.LEAGUES, "by_sport": lmt.SPORT_LEAGUES,
            "note": "tennis is not covered by Linemate — use the app's tennis engine"}


@app.get("/linemate/trends/{league}")
def linemate_trends(league: str):
    return _linemate(lmt.trends, league)


@app.get("/linemate/injuries/{league}")
def linemate_injuries(league: str):
    return _linemate(lmt.injuries, league)


@app.get("/linemate/records/{league}")
def linemate_records(league: str):
    return _linemate(lmt.team_records, league)


# ── Flashscore — supplementary LIVE scoreboard (unofficial, see flashscore.py
# module docstring). Read-only display source: scores/status only, never fed
# into pricing — the fitted Poisson/ratings models stay the only price source.
@app.get("/flashscore/scoreboard/{sport}")
def flashscore_scoreboard(sport: str):
    if sport.lower() not in fscore.SPORT_IDS:
        return {"status": "UNSUPPORTED", "known": sorted(set(fscore.SPORT_IDS))}
    try:
        matches = fscore.get_scoreboard(sport)
        return {"status": "OK", "sport": sport, "count": len(matches), "matches": matches}
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


@app.get("/flashscore/match")
def flashscore_match(sport: str, home: str, away: str):
    if sport.lower() not in fscore.SPORT_IDS:
        return {"status": "UNSUPPORTED", "known": sorted(set(fscore.SPORT_IDS))}
    try:
        m = fscore.find_match(sport, home, away)
        return {"status": "OK", "match": m} if m else {"status": "NOT_FOUND"}
    except Exception as e:
        return {"status": "ERROR", "error": str(e)}


# ── Feed health — reachability + freshness in one read (rule 16) ─────────────
# Separate from /health because it makes ~9 live network probes; /health must
# stay instant. This is the check that would have caught the month-long tennis
# freeze: /health knew the data was old, only this knows the SOURCE is dead.

# ── External market context — Linemate + Betting Insider, cached ─────────────

@app.get("/context/{sport}/{team}")
def context_team(sport: str, team: str):
    return mctx.team_context(sport, team)


@app.get("/context/{sport}")
def context_match(sport: str, home: str, away: str):
    """Both sides of a fixture plus the sport's sharp movers."""
    return mctx.match_context(sport, home, away)


# ── Win simulation — "does this ticket actually WIN?" (rule 0) ───────────────
# Verdict is set by WIN PROBABILITY. EV is reported and explicitly demoted: a
# fat-EV 20% shot must never read as a good bet.

class SimLeg(BaseModel):
    prob: float        # range checked by wsim (returns an error dict, kept for the response shape)
    decimal: float = Field(1.0, ge=1.0, le=10_000)
    selection: Optional[str] = None
    match: Optional[str] = None


class SimReq(BaseModel):
    legs: List[SimLeg] = Field(..., min_length=1, max_length=30)
    n_sims: int = Field(wsim.DEFAULT_SIMS, ge=100, le=1_000_000)
    seed: Optional[int] = None
    bankroll: Optional[float] = None
    stake: Optional[float] = None


class PeriodReq(BaseModel):
    sport: str = "nfl"
    proj_total: float
    proj_margin_home: float          # HOME minus AWAY; home fav by 6.5 = +6.5
    seed: Optional[int] = None


@app.post("/period-board")
def period_board(req: PeriodReq):
    """Quarter / half / OT / full-game spreads and totals for one fixture.

    Importance-weighted bootstrap over REAL games, so period correlation (game
    script) and integer scoring both survive — the two things an
    independent-increments proxy destroys, and the two things that decide a
    first-quarter −2.5.
    """
    return pmod.board(req.sport, req.proj_total, req.proj_margin_home, req.seed)


class PeriodPriceReq(PeriodReq):
    segment: str = "through_P1"       # P1..P4 / through_Pn / 1H / 2H / FULL
    market: str = "spread"            # spread | total
    line: float = -2.5


@app.post("/period-price")
def period_price(req: PeriodPriceReq):
    """Price ONE period line — e.g. a 1st-quarter −2.5 spread."""
    sim = pmod.simulate(req.sport, req.proj_total, req.proj_margin_home,
                        seed=req.seed)
    if "error" in sim:
        return sim
    out = pmod.price(sim, req.segment, req.market, req.line)
    if "error" not in out:
        v, note = wsim._verdict(out["win_prob"])
        out.update(verdict=v, note=note,
                   p_overtime=sim.get("p_overtime"),
                   historical_games=sim.get("historical_games"))
    return out


@app.post("/simulate-ticket")
def simulate_ticket(req: SimReq):
    out = wsim.simulate_ticket([l.model_dump() for l in req.legs],
                               req.n_sims, req.seed)
    if req.bankroll and req.stake and "win_prob" in out:
        out["season"] = wsim.risk_of_ruin(out["win_prob"], out["combined_odds"],
                                          float(req.stake), float(req.bankroll))
    return out


@app.get("/feed-health")
def feed_health_route():
    import feed_health as fhm
    try:
        return {"status": "OK", **fhm.check()}
    except Exception as e:
        return {"status": "ERROR", "note": str(e), "worst": None, "feeds": {}}


@app.get("/health")
def health():
    import data_freshness as dfr
    try:
        fresh = dfr.audit()
    except Exception as e:                                     # noqa: BLE001
        fresh = {"error": str(e)}
    return {"status": "ok", "models": list(BUNDLES.keys()),
            "ratings": list(ALL_RATINGS.keys()), "data_freshness": fresh}

@app.get("/teams/{sport}")
def teams(sport: str):
    # Ratings keys are mixed-case ("Tennis", "Soccer") — match case-insensitively
    su = sport.upper()
    return ALL_RATINGS.get(su) or next(
        (v for k, v in ALL_RATINGS.items() if k.upper() == su), {})

if __name__ == "__main__":
    uvicorn.run("edge_api:app", host="127.0.0.1", port=8001, reload=False, log_level="warning")
