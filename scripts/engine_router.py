#!/usr/bin/env python3
"""
engine_router.py — exposes engine v2 / engine_all / the forward ledger to the app (FastAPI router, mounted by edge_api.py).

    GET  /engine/health            what is live: v2 on/off, calibration values, numba, freshness of the stored fits
    GET  /engine/registry          per-sport niche registry (family / validated / already-priced / watch / untested)
    POST /engine/analyze           any sport: price every market from (total, p_home) with the sport's calibrated family
    POST /engine/tennis            level-anchored hierarchical tennis sim (+ validated context: rest, load, altitude)
    POST /engine/ticket            independent-leg ticket maths incl. Stake Shield "N of M" and drawdown tail risk
    GET  /engine/forward-ledger    frozen watch-rules scored on never-analysed games (promotion needs n>=150 and Bonferroni p)
    GET  /engine/nfl-sim/health    drive-by-drive NFL simulator: params age / season / calibration constant
    POST /engine/nfl-sim           Monte Carlo of one NFL game (win prob, margin/total distribution, box stats, QBs, injuries) — no lines used
    GET  /engine/nfl-sim/slate     every game on the ESPN scoreboard, compact

    POST /engine/line-model        walk-forward line regression (NFL/CFB/NBA/NHL/MLB/WNBA): empirical fair cover/ML/total probs from the posted line, EV of the offered price
    GET  /engine/line-model/health which sports have a fitted model

Everything degrades to an explicit error payload — a missing data file never takes the main API down.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
DATA = Path(__file__).parent.parent / "data"
router = APIRouter(prefix="/engine", tags=["engine-v2"])


def _warm() -> None:                         # compile the Numba kernel once, off the request path
    try:
        import tennis_vec as tv
        tv.simulate_nb(0.65, 0.62, 2000, (0.05, 0.05), 1)
    except Exception:
        pass


threading.Thread(target=_warm, daemon=True).start()


def _warm_nfl_sim() -> None:                 # load the 13 MB params + compile nothing: first /engine/nfl-sim request stays fast
    try:
        import nfl_sim_service as ns
        ns.warm()
    except Exception:
        pass


threading.Thread(target=_warm_nfl_sim, daemon=True).start()


def _age_days(p: Path) -> Optional[float]:
    return round((time.time() - p.stat().st_mtime) / 86400, 1) if p.exists() else None


@router.get("/health")
def health() -> dict:
    out: dict = {"status": "OK"}
    try:
        import tennis_games_model as tgm
        import tennis_vec as tv
        out["tennis_v2_enabled"] = bool(getattr(tgm, "V2_ENABLED", False))
        out["numba"] = bool(getattr(tv, "HAVE_NUMBA", False))
    except Exception as e:
        out["tennis_v2_enabled"], out["error"] = False, repr(e)[:160]
    for name in ("engine_v2_calibration.json", "sport_math_calibration.json", "tennis_context_coefficients.json", "nfl_wind_totals_model.json", "forward_ledger.json"):
        out[name] = {"age_days": _age_days(DATA / name)}
    try:
        out["engine_v2_calibration"] = json.loads((DATA / "engine_v2_calibration.json").read_text())
    except Exception:
        out["engine_v2_calibration"] = None
    return out


@router.get("/registry")
def registry() -> dict:
    try:
        import engine_all
        return {"status": "OK", "registry": engine_all.REGISTRY}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:200]}


class AnalyzeReq(BaseModel):
    sport: str
    total: float
    p_home: float
    line: Optional[float] = None
    total_line: Optional[float] = None
    p_draw: Optional[float] = None
    wind_mph: Optional[float] = None              # RECORDED scale
    wind_openmeteo: Optional[float] = None        # raw Open-Meteo, converted
    cover_odds: Optional[List[float]] = None      # [home/side A decimal, other side]
    over_odds: Optional[List[float]] = None
    bankroll: float = 60.0


@router.post("/analyze")
def analyze(req: AnalyzeReq) -> dict:
    try:
        import engine_all
        return {"status": "OK", **engine_all.analyze_game(req.sport, req.total, req.p_home, req.line, req.total_line, req.p_draw, req.wind_mph, req.wind_openmeteo,
                                                         tuple(req.cover_odds) if req.cover_odds else None, tuple(req.over_odds) if req.over_odds else None, req.bankroll)}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class TennisReq(BaseModel):
    player_a: str
    player_b: str
    ml_a: float                                    # decimal ML prices (both sides needed to de-vig)
    ml_b: float
    context: Optional[dict] = None                 # rest_days_a/b, games_last7d_a/b, altitude_m, narratives{}
    n: int = 200_000


@router.post("/tennis")
def tennis(req: TennisReq) -> dict:
    try:
        import engine_v2 as E
        S = E.simulate_match(req.player_a, req.player_b, (req.ml_a, req.ml_b), n=req.n, ctx=req.context)
        if S is None:
            return {"status": "NO_DATA", "note": "no serve stats for a player — no data, not estimating"}
        r = S["rows"]
        import numpy as np
        mar, tot = r[:, 5].astype(int) - r[:, 6].astype(int), r[:, 5].astype(int) + r[:, 6].astype(int) + S["off"]
        return {"status": "OK", "engine": "v2", "p_a_wins": float((r[:, 0] == 0).mean()), "p_a_straight_sets": float(((r[:, 1] == 2) & (r[:, 2] == 0)).mean()),
                "p_a_wins_a_set": float(1 - ((r[:, 1] == 0) & (r[:, 2] == 2)).mean()), "expected_total_games": float(np.mean(tot)),
                "games_margin_ladder_a": {f"{L:+g}": float(np.mean(mar + L > 0)) for L in (-5.5, -4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5, 5.5)},
                "serve_sd": S["sd"], "serve_samples_matches": S["n_pts"], "context": S.get("context")}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class LegModel(BaseModel):
    name: str
    p: float
    odds: float


class ShieldModel(BaseModel):
    need: int
    odds: float


class TicketReq(BaseModel):
    legs: List[LegModel]
    stake: float = 10.0
    shield: Optional[ShieldModel] = None


@router.post("/ticket")
def ticket(req: TicketReq) -> dict:
    try:
        import engine_v2 as E
        t = E.ticket([E.Leg(l.name, l.p, l.odds) for l in req.legs], req.stake, (req.shield.need, req.shield.odds) if req.shield else None)
        return {"status": "OK", **{k: v for k, v in t.items()}}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/forward-ledger")
def forward_ledger() -> dict:
    try:
        import forward_tests as F
        led = json.loads((DATA / "forward_ledger.json").read_text())
        return {"status": "OK", "frozen_on": led.get("frozen_on"), "n_games": len(led.get("games", {})), "scoreboard": F.scoreboard(led).splitlines(), "rules": led.get("rules")}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


# ── NFL drive-by-drive simulator (scripts/nfl_drive_sim.py via nfl_sim_service.py) — never reads betting lines ──
class NflSimReq(BaseModel):
    home: str
    away: str
    qb_home: Optional[str] = None                  # name or nflverse gsis id; default = ESPN depth chart starter
    qb_away: Optional[str] = None
    n: int = 2400                                  # clamped to 200..20000
    neutral: Optional[bool] = None                 # default = ESPN neutralSite flag


@router.get("/nfl-sim/health")
def nfl_sim_health() -> dict:
    try:
        import nfl_sim_service as ns
        return ns.health()
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.post("/nfl-sim")
def nfl_sim(req: NflSimReq) -> dict:
    try:
        import nfl_sim_service as ns
        return ns.simulate_matchup(req.home, req.away, qb_home=req.qb_home, qb_away=req.qb_away, n=max(200, min(int(req.n), 20000)), neutral=req.neutral)
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/nfl-sim/slate")
def nfl_sim_slate(n_per_game: int = 600) -> dict:
    try:
        import nfl_sim_service as ns
        return ns.simulate_slate(n_per_game=n_per_game)
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


# ── line regression (scripts/line_regression.py + line_model_service.py) — prices a game from its posted line; never invents a ratings edge ──
class LineModelReq(BaseModel):
    sport: str                                     # nfl | cfb | nba | nhl | mlb | wnba
    home: str
    away: str
    spread: float                                  # HOME perspective at the posted line (negative = home favoured)
    total: Optional[float] = None
    neutral: bool = False
    odds_home_spread: Optional[float] = None       # american or decimal
    odds_away_spread: Optional[float] = None
    odds_over: Optional[float] = None
    odds_under: Optional[float] = None
    ml_home: Optional[float] = None
    ml_away: Optional[float] = None
    rest_home: int = 7
    rest_away: int = 7
    dow: int = 6                                   # 0=Mon .. 6=Sun
    absences: Optional[dict] = None                # NFL: {'home': {'QB1': 1.0}, 'away': {'WR1': 0.5}}  (Out=1, Questionable=0.5; tiers QB1 RB1 WR1 WR2 TE1 OL DL LB1 CB1 S1)


@router.get("/line-model/health")
def line_model_health() -> dict:
    try:
        import line_model_service as lm
        rep = {}
        try:
            rep = json.loads((DATA / "maintenance_report.json").read_text())
        except Exception:
            rep = {"nota": "sin corrida de mantenimiento todavia"}
        return {"status": "OK", "sports": lm.available(), "mantenimiento": {k: rep.get(k) for k in ("corrida", "todo_ok", "edad_horas_archivos")} if rep.get("corrida") else rep}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.post("/line-model")
def line_model(req: LineModelReq) -> dict:
    try:
        import line_model_service as lm
        return lm.predict(req.sport.lower(), req.home, req.away, req.spread, req.total, req.neutral, req.odds_home_spread, req.odds_away_spread,
                          req.odds_over, req.odds_under, req.ml_home, req.ml_away, req.rest_home, req.rest_away, req.dow, absences=req.absences)
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class TennisLineReq(BaseModel):
    p_a: float                                     # P(A gana) del ML sin vig (0-1)
    handicap_a: Optional[float] = None             # juegos que RECIBE A (negativo = los da)
    total_line: Optional[float] = None
    tour: str = "WTA"
    bo: int = 3


@router.post("/tennis-line")
def tennis_line(req: TennisLineReq) -> dict:
    try:
        import tennis_line_model as tl
        return tl.tennis_price(req.p_a, req.handicap_a, req.total_line, req.tour.upper(), req.bo)
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class PropLineReq(BaseModel):
    stat: str                                      # pase_yds_QB carrera_yds_RB recepcion_yds_WR recepcion_yds_TE recepciones_WR recepciones_RB
    ewma_stat: float                               # media movil previa del jugador (vida media 5 juegos)
    ewma_vol: float                                # media movil de volumen (intentos / acarreos / targets)
    line: float
    implied_pts: float = 24.0                      # puntos implicitos del equipo = total/2 + spread_equipo/2
    spread_team: float = 0.0                       # positivo = el equipo es favorito
    opp_def: float = 0.0                           # rating defensivo del rival (EPA/play evitado, + = buena defensa)
    is_home: float = 0.0
    own_qb_out: float = 0.0
    own_ol_out: float = 0.0
    own_wr1_out: float = 0.0
    opp_dl_out: float = 0.0


@router.post("/prop-line")
def prop_line(req: PropLineReq) -> dict:
    try:
        import line_model_service as lm
        return lm.prop_price(**req.dict())
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class PortfolioReq(BaseModel):
    sport: str = "cfb"                             # cfb | nfl | nba | nhl | mlb | wnba (usa line_model_<sport>.json)
    games: Dict[str, float]                        # {id_juego: spread de mercado del equipo (negativo = favorito)}
    tickets: List[dict]                            # [{"stake": 5, "legs": [{"game": id, "handicap": -8.5, "odds": 1.83}]}]  handicap se SUMA al margen del equipo (ML = 0)
    n: int = 100000


@router.post("/portfolio")
def portfolio(req: PortfolioReq) -> dict:
    try:
        import portfolio_check as pc
        return pc.analyze_mc(req.tickets, pc.margins_from_lines(req.games, req.sport, max(10000, min(req.n, 400000))))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class NflTicketReq(BaseModel):
    legs: List[dict]                               # [{"team":"JAX","opp":"PHI","home":"JAX","kind":"spread"|"ml","line":-5.5,"odds":1.59}]
    stake: float
    payout: float
    cashout: Optional[float] = None
    n_sim: int = 6000


@router.post("/nfl-ticket")
def nfl_ticket(req: NflTicketReq) -> dict:
    try:
        import nfl_ticket as nt
        return nt.analyze(req.legs, req.stake, req.payout, req.cashout, max(1000, min(req.n_sim, 20000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class TicketTextReq(BaseModel):
    text: str
    n_sim: int = 6000


@router.post("/live-ticket")
def live_ticket_ep(req: TicketTextReq) -> dict:
    """Re-calcula un ticket NFL en vivo (marcador y reloj reales). Ver scripts/live_ticket.py."""
    try:
        import live_ticket as lt
        return lt.analyze_text(req.text, max(2000, min(req.n_sim, 12000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.post("/live-sgp")
def live_sgp_ep(req: TicketTextReq) -> dict:
    """Re-calcula en vivo un Multi apuesta del mismo partido (NFL) con estado real + estadisticas parciales. Ver scripts/live_sgp.py."""
    try:
        import live_sgp as ls
        return ls.analyze_text(req.text, max(4000, min(req.n_sim, 20000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/stake-kb")
def stake_kb_ep() -> dict:
    """Reglas, categorias de mercado, anulaciones y promos de Stake (leidas de la pagina). Ver scripts/stake_kb.py."""
    import stake_kb as kb
    return kb.KB


@router.post("/stake-board-ev")
def stake_board_ev_ep(req: TicketTextReq) -> dict:
    """Pega el tablero de un partido NFL de Stake: devuelve P, cuota justa y EV de cada linea. Ver scripts/stake_board_ev.py."""
    try:
        import stake_board_ev as sbe
        return sbe.analyze_text(req.text, max(2000, min(req.n_sim, 12000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class PropsReq(BaseModel):
    text: str
    home: str
    away: str
    n_sim: int = 10000


@router.post("/stake-props-ev")
def stake_props_ev_ep(req: PropsReq) -> dict:
    """Pega los props de Stake de un partido: P, cuota justa, EV y escalera de lineas alternas por mercado. Ver scripts/stake_props_ev.py."""
    try:
        import stake_props_ev as spe
        return spe.price(spe.parse_props(req.text), req.home, req.away, max(4000, min(req.n_sim, 20000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.post("/panel-verdict")
def panel_verdict_ep(req: TicketTextReq) -> dict:
    """Panel de agentes en paralelo (precio, modelos, piernas, correlacion, calendario, frescura, historial) + juez. Ver scripts/panel_verdict.py."""
    try:
        import ticket_router as tr, panel_verdict as pv
        out = tr.analyze_any(req.text, max(1000, min(req.n_sim, 20000)))
        return {"status": "OK", "panel": pv.panel(out), "analisis": out}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.post("/analyze-ticket-text")
def analyze_ticket_text(req: TicketTextReq) -> dict:
    try:
        import ticket_router as tr
        return tr.analyze_any(req.text, max(1000, min(req.n_sim, 20000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/nfl-board")
def nfl_board(sim: bool = True, n_sim: int = 1500) -> dict:
    try:
        import nfl_board as nb
        return nb.board(sim, max(1000, min(n_sim, 12000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/cfb-board")
def cfb_board(days: int = 6) -> dict:
    try:
        import cfb_board as cb
        return cb.board(max(1, min(days, 7)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


class TennisBoardReq(BaseModel):
    a: str
    b: str
    odds_a: float                                  # cuota decimal de A (ML)
    odds_b: float


@router.post("/tennis-board")
def tennis_board(req: TennisBoardReq) -> dict:
    try:
        import tennis_board as tb
        return tb.board(req.a, req.b, req.odds_a, req.odds_b)
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/nfl-games")
def nfl_games() -> dict:
    try:
        import nfl_ticket as nt
        L = nt.espn_lines()
        return {"status": "OK", "games": [{"home": h, "away": a, "kickoff": v["kickoff"], "state": v["state"], "home_spread": v["home_spread"], "total": v["total"]} for (h, a), v in sorted(L.items(), key=lambda kv: kv[1]["kickoff"])]}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/nfl-props-board")
def nfl_props_board(home: str, away: str, n_sim: int = 8000) -> dict:
    try:
        import nfl_props_board as pb
        return pb.board(home.upper(), away.upper(), max(2000, min(n_sim, 20000)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/soccer-profile")
def soccer_profile_ep(home: str, away: str, league: str = "E0") -> dict:
    """Perfil de nicho de un partido de futbol (ultimos 6, splits casa/visita, tiros, corners, tarjetas, BTTS, xG). Contexto, no edge. Ver scripts/soccer_profile.py."""
    try:
        import soccer_profile as sp
        return {"status": "OK", **sp.profile(home, away, league)}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/tennis-profile")
def tennis_profile_ep(a: str, b: str, hint: str = "") -> dict:
    """Perfil de un partido de tenis: sede, superficie, velocidad, altitud, saque, hold/break. Ver scripts/tennis_profile.py."""
    try:
        import tennis_profile as tp_
        return {"status": "OK", **tp_.profile(a, b, hint or None)}
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}


@router.get("/soccer-matches")
def soccer_matches(days: int = 2) -> dict:
    try:
        import soccer_matches as sm_
        return sm_.matches(max(1, min(days, 4)))
    except Exception as e:
        return {"status": "ERROR", "error": repr(e)[:300]}
