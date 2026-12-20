"""
Soccer markets engine — Caveman Locks.

Pure math, no network. Given two Poisson scoring rates (lambda_home,
lambda_away) it builds the full bivariate score matrix and derives EVERY
soccer market exactly from it:

    1X2 (home / draw / away)
    Double Chance  — 1X (gana o empata), X2, 12
    Draw No Bet    — apuesta sin empate (draw refunded)
    Over/Under totals (any line)
    BTTS (both teams to score)
    Corners (heuristic — flagged, derived from attacking volume)

Why this exists: the old /predict path devigged soccer as a 2-way market
(home vs away) and never modelled the draw. A "team to WIN" pick then died
on any draw (e.g. Canada). With the full score matrix the draw is priced
explicitly, so we can offer draw-insured markets (DC / DNB) with real edge.

Low-score / draw calibration uses the Dixon-Coles (1997) tau correction so
0-0 and 1-1 are not under-counted by independent Poisson.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import poisson_model as pm

MAX_GOALS = 10
DEFAULT_RHO = -0.13  # Dixon-Coles low-score correction (typical fitted value) - ratings-based lambdas
ANCHORED_RHO = -0.06  # lambdas anclados al mercado (1X2 + O/U 2.5 de cierre de Pinnacle): MLE sobre 6,000 partidos 2019+; con -0.13 el 0-0 salia 8.6% vs 7.2% real (2026-10-11)

# Shared primitives — the generic Poisson engine lives in poisson_model.py so
# other sports can reuse it. Local aliases keep this module's call sites unchanged.
_poisson_pmf = pm.poisson_pmf
_dc_tau = pm.dixon_coles_tau


def _poisson_vector(lam: float, n: int) -> list[float]:
    return [_poisson_pmf(k, lam) for k in range(n + 1)]


def _wld_from_vectors(ph: list[float], pa: list[float]) -> tuple[float, float, float]:
    """Win/draw/loss from two independent Poisson goal vectors (no DC — fast)."""
    home = draw = away = 0.0
    for i, pi in enumerate(ph):
        for j, pj in enumerate(pa):
            p = pi * pj
            if i > j:
                home += p
            elif i == j:
                draw += p
            else:
                away += p
    return home, draw, away


def solve_lambdas_from_1x2(
    p_home: float,
    p_draw: float,
    p_away: float,
    max_goals: int = MAX_GOALS,
) -> tuple[float, float, float]:
    """
    Fit (lambda_home, lambda_away) whose Poisson score matrix reproduces the
    devigged 1X2 probabilities. This calibrates the goal model to the SHARP
    MARKET, so every derived market (totals, BTTS, correct score, team totals)
    is consistent with the price the market set — instead of relying on the
    unreliable national-team ratings. Returns (lh, la, residual).

    Coarse grid → local refine. Objective fits home & away win (draw falls out).
    Plain independent Poisson is used for the fit (the Dixon-Coles draw nudge is
    applied later when the final board is built; it barely moves home/away win).
    """
    coarse = [round(0.10 + 0.05 * k, 3) for k in range(69)]  # 0.10 … 3.50
    vecs = {lam: _poisson_vector(lam, max_goals) for lam in coarse}

    def err(lh_vec: list[float], la_vec: list[float]) -> float:
        h, _, a = _wld_from_vectors(lh_vec, la_vec)
        return (h - p_home) ** 2 + (a - p_away) ** 2

    best = (1e9, 1.3, 1.0)
    for lh in coarse:
        ph = vecs[lh]
        for la in coarse:
            e = err(ph, vecs[la])
            if e < best[0]:
                best = (e, lh, la)

    _, lh0, la0 = best
    fine_h = [round(max(0.05, lh0 - 0.05) + 0.01 * k, 3) for k in range(11)]
    fine_a = [round(max(0.05, la0 - 0.05) + 0.01 * k, 3) for k in range(11)]
    for lh in fine_h:
        ph = _poisson_vector(lh, max_goals)
        for la in fine_a:
            e = err(ph, _poisson_vector(la, max_goals))
            if e < best[0]:
                best = (e, lh, la)

    return best[1], best[2], best[0] ** 0.5


def score_matrix(
    lh: float, la: float, max_goals: int = MAX_GOALS, rho: float = DEFAULT_RHO
) -> list[list[float]]:
    """P(home=i, away=j) for i,j in [0, max_goals], renormalized to sum to 1."""
    return pm.score_matrix(lh, la, max_count=max_goals, rho=rho)


def live_score_matrix(lh: float, la: float) -> list[list[float]]:
    """Kickoff score matrix of the live model (soccer_live, data/soccer/live_model.json): goals by stretch of the match and the
    score effect (trailing side x1.12, leader x0.96). With lambdas anchored to the close (home, away, over 2.5) it prices the
    derived markets better than Dixon-Coles -0.06 on 16,856 matches 2019-26: both teams to score real 53.8%, live 54.0%, DC 51.9%;
    home by 2+ real 21.7%, live 22.0%, DC 23.6%; log-loss summed over 15 derived markets 6.9945 -> 6.9902 (2019-21, outside the fit: 7.0151 -> 7.0122)."""
    import soccer_live as sl
    G = sl.remaining_goal_matrix(lh, la, 0, 0, 0)
    s = sum(map(sum, G))
    return [[p / s for p in row] for row in G]


# ── Market probabilities (all derived from the matrix) ────────────────────────
@dataclass(frozen=True)
class MarketBook:
    """Model probabilities for every supported market. Home perspective."""
    home_win: float
    draw: float
    away_win: float
    dc_home_draw: float   # 1X — home win or draw (gana o empata, home)
    dc_away_draw: float   # X2 — away win or draw (gana o empata, away)
    dc_home_away: float   # 12 — no draw
    dnb_home: float       # home, draw refunded (apuesta sin empate)
    dnb_away: float       # away, draw refunded
    btts_yes: float
    btts_no: float
    over_under: dict[float, dict[str, float]]  # line -> {"over","under"}
    expected_total_goals: float
    correct_score: list[dict]  # top scorelines: [{"score","home","away","prob","fair_decimal_odds"}]


def derive_markets(
    matrix: list[list[float]],
    total_lines: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5),
    correct_score_top_n: int = 10,
) -> MarketBook:
    home_win = draw = away_win = btts_yes = 0.0
    exp_goals = 0.0
    n = len(matrix)
    over = {ln: 0.0 for ln in total_lines}

    for i in range(n):
        for j in range(n):
            p = matrix[i][j]
            if p <= 0:
                continue
            if i > j:
                home_win += p
            elif i == j:
                draw += p
            else:
                away_win += p
            if i >= 1 and j >= 1:
                btts_yes += p
            exp_goals += p * (i + j)
            for ln in total_lines:
                if (i + j) > ln:
                    over[ln] += p

    no_draw = home_win + away_win
    return MarketBook(
        home_win=home_win,
        draw=draw,
        away_win=away_win,
        dc_home_draw=home_win + draw,
        dc_away_draw=away_win + draw,
        dc_home_away=no_draw,
        dnb_home=home_win / no_draw if no_draw > 0 else 0.0,
        dnb_away=away_win / no_draw if no_draw > 0 else 0.0,
        btts_yes=btts_yes,
        btts_no=1.0 - btts_yes,
        over_under={
            ln: {"over": over[ln], "under": 1.0 - over[ln]} for ln in total_lines
        },
        expected_total_goals=exp_goals,
        correct_score=pm.correct_score_probs(matrix, top_n=correct_score_top_n),
    )


# ── Monte Carlo cross-check + correlated same-game markets ─────────────────────
def simulate_match(
    lh: float,
    la: float,
    rho: float = DEFAULT_RHO,
    n_sims: int = 120_000,
    seed: Optional[int] = None,
) -> dict:
    """
    Monte Carlo sample from the same Dixon-Coles matrix the closed-form markets
    are priced off. The 1x2/BTTS/totals here should match derive_markets()
    closely (sanity check on the matrix) — the real value is the correlated
    same-game numbers derive_markets() can't give directly, e.g. P(home win
    AND BTTS yes) evaluated jointly instead of multiplying marginals.
    """
    matrix = score_matrix(lh, la, rho=rho)
    sim = pm.simulate_matches(matrix, n_sims=n_sims, seed=seed)
    return {
        "n_sims": n_sims,
        "simulated_1x2": {
            "home": pm.hit_rate(sim, pm.home_win),
            "draw": pm.hit_rate(sim, pm.draw),
            "away": pm.hit_rate(sim, pm.away_win),
        },
        "simulated_btts_yes": pm.hit_rate(sim, pm.btts_yes),
        "simulated_over_2_5": pm.hit_rate(sim, pm.over(2.5)),
        "top_simulated_scores": sorted(
            (
                {"score": f"{h}-{a}", **pm.hit_rate(sim, pm.exact_score(h, a))}
                for h, a in {(int(hh), int(aa)) for hh, aa in zip(sim.home_goals, sim.away_goals)}
            ),
            key=lambda c: c["prob"],
            reverse=True,
        )[:5],
        "correlated": {
            "home_win_and_btts_yes": pm.combo_hit_rate(sim, [pm.home_win, pm.btts_yes]),
            "away_win_and_btts_yes": pm.combo_hit_rate(sim, [pm.away_win, pm.btts_yes]),
            "over_2_5_and_btts_yes": pm.combo_hit_rate(sim, [pm.over(2.5), pm.btts_yes]),
        },
    }


# ── Odds helpers ──────────────────────────────────────────────────────────────
def american_to_decimal(odds: float) -> float:
    if odds >= 0:
        return odds / 100.0 + 1.0
    return 100.0 / abs(odds) + 1.0


def decimal_to_american(dec: float) -> int:
    if dec <= 1.0:
        return 0
    if dec >= 2.0:
        return int(round((dec - 1.0) * 100))
    return int(round(-100.0 / (dec - 1.0)))


def fair_odds(prob: float) -> dict:
    """Fair (vig-free) price for a model probability."""
    if prob <= 0:
        return {"decimal": None, "american": None}
    dec = 1.0 / prob
    return {"decimal": round(dec, 3), "american": decimal_to_american(dec)}


def price_to_decimal(odds: float) -> float:
    """Accept American OR decimal book prices. Valid American odds are always
    |odds| >= 100, so anything in (1, 100) is a decimal price (e.g. a LatAm
    book's 1.42). Without this, decimal input devigged to ~equal thirds — a
    silently fake board."""
    if 1.0 < odds < 100.0:
        return odds
    return american_to_decimal(odds)


def devig_3way(home_odds: float, draw_odds: float, away_odds: float) -> dict:
    """Proportional devig of a 3-way market into fair probabilities."""
    raw = [
        1.0 / price_to_decimal(home_odds),
        1.0 / price_to_decimal(draw_odds),
        1.0 / price_to_decimal(away_odds),
    ]
    overround = sum(raw)
    if overround <= 0:
        return {"home": 0.0, "draw": 0.0, "away": 0.0, "vig_pct": 0.0}
    return {
        "home": raw[0] / overround,
        "draw": raw[1] / overround,
        "away": raw[2] / overround,
        "vig_pct": round((overround - 1.0) * 100, 2),
    }


def devig_2way(odds_a: float, odds_b: float) -> dict:
    """Proportional devig of a 2-way market (ML in NBA/NFL/MLB/NHL/tennis).
    Accepts American or decimal prices, same as devig_3way."""
    raw = [1.0 / price_to_decimal(odds_a), 1.0 / price_to_decimal(odds_b)]
    overround = sum(raw)
    if overround <= 0:
        raise ValueError("invalid 2-way prices")
    return {
        "a": raw[0] / overround,
        "b": raw[1] / overround,
        "vig_pct": round((overround - 1.0) * 100, 2),
    }


def ev_pct(model_prob: float, american_odds: float) -> float:
    """Expected value as a fraction of stake for a 1-unit bet."""
    dec = price_to_decimal(american_odds)
    return round(model_prob * (dec - 1.0) - (1.0 - model_prob), 4)


# ── Corners (heuristic — NOT from goal matrix; flagged honestly) ──────────────
_CORNERS: dict | None = None


def _corners_model() -> dict:
    global _CORNERS
    if _CORNERS is None:
        import json
        from pathlib import Path
        _CORNERS = json.loads((Path(__file__).resolve().parent.parent / "data" / "soccer" / "corners_model.json").read_text())
    return _CORNERS


def _nb_pmf(k: int, mu: float, r: float) -> float:
    """Negative binomial with mean mu and shape r (variance mu + mu^2 / r)."""
    return math.exp(math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) + r * math.log(r / (r + mu)) + k * math.log(mu / (r + mu)))


def _match_prices(lh: float, la: float) -> tuple[float, float]:
    """x1 = log(P home / P away), x2 = logit P(over 2.5), read off the live model's kickoff matrix."""
    m = live_score_matrix(lh, la)
    N = len(m)
    ph = sum(m[i][j] for i in range(N) for j in range(N) if i > j)
    pa = sum(m[i][j] for i in range(N) for j in range(N) if i < j)
    po = sum(m[i][j] for i in range(N) for j in range(N) if i + j > 2.5)
    return math.log(ph / pa), math.log(po / (1 - po))


def estimate_corners(lh: float, la: float, league: str | None = None, form: dict | None = None) -> dict:
    """
    Total and team corners from a negative binomial fit on 16,862 matches (data/soccer/corners_model.json, scripts/build_soccer_corners_model.py):
    league intercept + the match's prices (home/away win and over 2.5, read off the live model's kickoff matrix of lh, la).
    Corners barely follow the goal total: the old proxy (3.57 corners per goal of lambda, Poisson) was worse than a coin on
    totals (test 2024-27 log-loss over 9.5: 0.7277; this fit 0.6853). Team corners are overdispersed (home variance 8.7 on a mean of 5.4).
    league: football-data code (E0, E1, SP1, I1, D1, F1) or Odds API key; anything else uses the pooled intercept.
    form: soccer_league_form.match_form output; adds each team's corners for/against vs expected (test 2024-27: total lines -0.013 log-loss).
    """
    P = _corners_model()
    lg = P["aliases"].get(league, league) if league else None
    lg = lg if lg in P["leagues"] else None
    x1, x2 = _match_prices(lh, la)
    x = (x1, x2, abs(x1))
    use_form = bool(form) and "form" in P

    def dist(key: str):
        p = P[key]
        eta = (p["a"][lg] if lg else p["a_pooled"]) + sum(b * v for b, v in zip(p["b"], x))
        r = p["r"]
        if use_form:                    # team corner form (soccer_league_form): offset over the base
            fp = P["form"][key]
            eta += fp["c"] + sum(b * form[c] for b, c in zip(fp["b"], fp["x"]))
            r = fp["r"]
        mu = math.exp(eta)
        return mu, [_nb_pmf(k, mu, r) for k in range(60)]

    def lines(pmf, ls):
        return {str(L): {"over": round(1 - sum(pmf[:int(L) + 1]), 4), "under": round(sum(pmf[:int(L) + 1]), 4)} for L in ls}

    mu_t, pt = dist("total")
    team = {}
    for side in ("home", "away"):
        mu, pm = dist(side)
        team[side] = {"expected": round(mu, 2), **lines(pm, (3.5, 4.5, 5.5))}
    return {
        "method": "negative_binomial_fit",
        "league": lg,
        "expected_total_corners": round(mu_t, 1),
        "lines": lines(pt, (8.5, 9.5, 10.5, 11.5)),
        "team": team,
        "form": use_form,
        "note": "fit on 16,862 matches 2019-27 (six leagues), calibrated out of sample; never tested against corner odds",
    }


_CARDS: dict | None = None


def estimate_cards(lh: float, la: float, form: dict | None) -> dict | None:
    """
    Total yellow cards (as football-data records them: a red does not add) from a negative binomial fit on 15,002 matches
    (data/soccer/cards_model.json, scripts/build_soccer_form_models.py): the league's recent rate (it drifts a lot: Serie A 5.09 a
    match in 2019-20, 3.29 in 2026-27), how close the match is (closer = more cards), the referee where published, and each team's
    own and drawn yellows vs expected. Needs form (soccer_league_form.match_form): without the league's recent rate it returns None.
    """
    global _CARDS
    if not form:
        return None
    if _CARDS is None:
        import json
        from pathlib import Path
        _CARDS = json.loads((Path(__file__).resolve().parent.parent / "data" / "soccer" / "cards_model.json").read_text())
    P = _CARDS
    x1, x2 = _match_prices(lh, la)
    v = {"lg_rate": math.log(math.exp(form["lg_hy"]) + math.exp(form["lg_ay"])), "abs_x1": abs(x1), "x2": x2,
         **{k: form[k] for k in ("ref", "h_card_for", "h_card_drawn", "a_card_for", "a_card_drawn")}}
    mu = math.exp(P["c"] + sum(b * v[x] for b, x in zip(P["b"], P["x"])))
    pmf = [_nb_pmf(k, mu, P["r"]) for k in range(40)]
    return {
        "method": "negative_binomial_fit_with_league_form",
        "expected_yellow_cards": round(mu, 2),
        "lines": {str(L): {"over": round(1 - sum(pmf[:int(L) + 1]), 4), "under": round(sum(pmf[:int(L) + 1]), 4)} for L in (2.5, 3.5, 4.5, 5.5)},
        "referee": form.get("referee"),
        "note": "yellow cards only, as football-data counts them; books that count a red as 2 differ. Calibrated out of sample, never tested against card odds",
    }


# ── Recommendation: draw-insurance over straight win ──────────────────────────
# The Canada lesson: a "better" team that doesn't WIN still loses a straight
# Win/ML ticket on a draw. When the favorite is better but not dominant and the
# draw is live, the draw-insured markets (Double Chance, Draw No Bet) keep the
# read alive. Ranking obeys CLAUDE.md: win-probability first, edge second.
STRONG_FAV_WIN = 0.60   # at/above this, straight Win/ML is the play
MATERIAL_DRAW = 0.26    # draw this likely = live risk, prefer Double Chance
TIGHT_MARGIN = 0.12     # |p_win - p_lose| below this + high draw = Draw No Bet
MIN_VALUE_EV = 0.02     # EV floor to call a straight-win ticket "value"


@dataclass(frozen=True)
class MarketOdds:
    """Optional book prices (American). None = unknown, edge not computed."""
    home: Optional[float] = None
    draw: Optional[float] = None
    away: Optional[float] = None
    dc_home_draw: Optional[float] = None
    dc_away_draw: Optional[float] = None
    dnb_home: Optional[float] = None
    dnb_away: Optional[float] = None
    over_2_5: Optional[float] = None
    under_2_5: Optional[float] = None
    btts_yes: Optional[float] = None
    btts_no: Optional[float] = None


def _pick(label: str, side: str, prob: float, odds: Optional[float], why: str) -> dict:
    out = {
        "market": label,
        "side": side,
        "model_prob": round(prob, 4),
        "fair_odds": fair_odds(prob),
        "rationale": why,
    }
    if odds is not None:
        out["book_odds_american"] = odds
        out["ev_pct"] = round(ev_pct(prob, odds) * 100, 2)
        out["value"] = out["ev_pct"] > 0
    return out


def recommend(
    book: MarketBook,
    home_team: str,
    away_team: str,
    odds: Optional[MarketOdds] = None,
) -> dict:
    """
    Pick the best market for the favourite, preferring draw-insured plays when
    the draw is live. Returns a primary pick, a higher-payout value alternative
    (straight win, only if it has real EV), plus totals and BTTS leans.
    """
    odds = odds or MarketOdds()
    home_is_fav = book.home_win >= book.away_win
    fav = home_team if home_is_fav else away_team
    dog = away_team if home_is_fav else home_team

    p_win = book.home_win if home_is_fav else book.away_win
    p_lose = book.away_win if home_is_fav else book.home_win
    p_draw = book.draw
    p_dc = book.dc_home_draw if home_is_fav else book.dc_away_draw   # 1X / X2
    p_dnb = book.dnb_home if home_is_fav else book.dnb_away
    o_win = odds.home if home_is_fav else odds.away
    o_dc = odds.dc_home_draw if home_is_fav else odds.dc_away_draw
    o_dnb = odds.dnb_home if home_is_fav else odds.dnb_away

    win_ev = ev_pct(p_win, o_win) if o_win is not None else None

    # ── Decision tree ────────────────────────────────────────────────────────
    if p_win >= STRONG_FAV_WIN:
        primary = _pick(
            "Win (ML)", fav, p_win, o_win,
            f"{fav} wins {p_win:.0%} of sims — dominant enough to back straight.",
        )
    elif abs(p_win - p_lose) < TIGHT_MARGIN and p_draw >= MATERIAL_DRAW:
        primary = _pick(
            "Draw No Bet (apuesta sin empate)", fav, p_dnb, o_dnb,
            f"Tight match ({p_win:.0%} vs {p_lose:.0%}) with a {p_draw:.0%} draw. "
            f"DNB refunds the draw — only loses if {dog} actually wins.",
        )
    elif p_draw >= MATERIAL_DRAW:
        primary = _pick(
            "Double Chance (gana o empata)", f"{fav} or Draw", p_dc, o_dc,
            f"{fav} is better but only wins {p_win:.0%}; draw is live at {p_draw:.0%}. "
            f"Double Chance cashes on win OR draw ({p_dc:.0%}) — the Canada-draw insurance.",
        )
    else:
        primary = _pick(
            "Win (ML)", fav, p_win, o_win,
            f"{fav} wins {p_win:.0%} with a low {p_draw:.0%} draw — straight win is clean.",
        )

    # ── Higher-payout value alternative: straight win, only if real EV ────────
    value_alt = None
    if primary["market"] != "Win (ML)":
        if win_ev is not None and win_ev >= MIN_VALUE_EV:
            value_alt = _pick(
                "Win (ML) — higher payout", fav, p_win, o_win,
                f"Straight win carries +{win_ev*100:.1f}% EV — take it for the bigger "
                f"return if you can stomach the {p_draw:.0%} draw risk.",
            )
        elif win_ev is None:
            value_alt = _pick(
                "Win (ML) — higher payout", fav, p_win, o_win,
                f"Bigger return than the insured play; needs win odds to confirm value.",
            )

    # ── Totals lean: most confident O/U 2.5 side ──────────────────────────────
    ou25 = book.over_under.get(2.5, {"over": 0.0, "under": 0.0})
    over_side = ou25["over"] >= ou25["under"]
    tot_prob = ou25["over"] if over_side else ou25["under"]
    tot_odds = odds.over_2_5 if over_side else odds.under_2_5
    totals_lean = _pick(
        "Total Goals 2.5", "Over 2.5" if over_side else "Under 2.5", tot_prob, tot_odds,
        f"Model expects {book.expected_total_goals:.2f} goals → "
        f"{'Over' if over_side else 'Under'} 2.5 at {tot_prob:.0%}.",
    )

    # ── BTTS lean ──────────────────────────────────────────────────────────────
    btts_yes_side = book.btts_yes >= book.btts_no
    btts_prob = book.btts_yes if btts_yes_side else book.btts_no
    btts_odds = odds.btts_yes if btts_yes_side else odds.btts_no
    btts_lean = _pick(
        "Both Teams To Score", "Yes" if btts_yes_side else "No", btts_prob, btts_odds,
        f"BTTS {'Yes' if btts_yes_side else 'No'} at {btts_prob:.0%}.",
    )

    return {
        "favorite": fav,
        "underdog": dog,
        "win_draw_lose": {
            "win": round(p_win, 4),
            "draw": round(p_draw, 4),
            "lose": round(p_lose, 4),
        },
        "primary_pick": primary,
        "value_alternative": value_alt,
        "totals_lean": totals_lean,
        "btts_lean": btts_lean,
    }


def recommend_1x2(
    p_home: float,
    p_draw: float,
    p_away: float,
    home_team: str,
    away_team: str,
    odds_home: Optional[float] = None,
    odds_draw: Optional[float] = None,
    odds_away: Optional[float] = None,
) -> dict:
    """
    Draw-insurance recommendation from explicit 1X2 probabilities (e.g. the
    devigged market) rather than the goal model. Use this when the rating model
    is unreliable for the teams (World Cup national sides) — the sharp market is
    the better probability estimate, and the value-add is the DC/DNB/ML choice.
    Same thresholds and win-prob-first ranking as recommend().
    """
    home_is_fav = p_home >= p_away
    fav = home_team if home_is_fav else away_team
    dog = away_team if home_is_fav else home_team
    p_win = p_home if home_is_fav else p_away
    p_lose = p_away if home_is_fav else p_home
    p_dc = p_win + p_draw
    p_dnb = p_win / (p_win + p_lose) if (p_win + p_lose) > 0 else 0.0
    o_win = odds_home if home_is_fav else odds_away

    if p_win >= STRONG_FAV_WIN:
        primary = _pick("Win (ML)", fav, p_win, o_win,
                        f"{fav} {p_win:.0%} per market — strong enough to back straight.")
    elif abs(p_win - p_lose) < TIGHT_MARGIN and p_draw >= MATERIAL_DRAW:
        primary = _pick("Draw No Bet (apuesta sin empate)", fav, p_dnb, None,
                        f"Tight ({p_win:.0%} vs {p_lose:.0%}) + {p_draw:.0%} draw — DNB refunds the draw.")
    elif p_draw >= MATERIAL_DRAW:
        primary = _pick("Double Chance (gana o empata)", f"{fav} or Draw", p_dc, None,
                        f"{fav} better but only {p_win:.0%}; draw live at {p_draw:.0%} → win-or-draw {p_dc:.0%}.")
    else:
        primary = _pick("Win (ML)", fav, p_win, o_win,
                        f"{fav} {p_win:.0%}, draw only {p_draw:.0%} — straight win is clean.")

    return {
        "source": "market_devig",
        "favorite": fav, "underdog": dog,
        "win_draw_lose": {"win": round(p_win, 4), "draw": round(p_draw, 4),
                          "lose": round(p_lose, 4)},
        "double_chance": {"fav_or_draw": round(p_dc, 4)},
        "draw_no_bet": {"fav": round(p_dnb, 4)},
        "primary_pick": primary,
    }


# ── Upset / public-trap detector ──────────────────────────────────────────────
# The Canada lesson, generalized: the public backs a "name" favourite like an
# 80% lock, but the sharp market only has them ~55%, with a live draw and a dog
# that has real equity (Panama-Ghana, Brazil-Morocco). We already trust the
# market prob, not the narrative — this makes the gap LOUD and sizes for it.
UPSET_DRAW_LIVE = 0.24    # draw this likely under a favourite = trap vector
UPSET_DOG_EQUITY = 0.27   # underdog win prob the public is laying into
UPSET_NONWIN = 0.42       # P(favourite does NOT win) — the real risk number
CHALK_ILLUSION_GAP = 0.10  # priced like a bigger lock than the true prob


def upset_risk(
    p_home: float,
    p_draw: float,
    p_away: float,
    fav_decimal_odds: Optional[float] = None,
    public_pct_on_fav: Optional[float] = None,   # 0-1, when a bet% feed exists
    line_drifting_against_fav: Optional[bool] = None,  # RLM signal, when known
) -> dict:
    """
    Score how much a consensus favourite is overrated / upset-prone, from the
    devigged market. Structural signals (draw, dog equity, non-win, chalk) work
    with no extra feeds; public% and reverse-line-movement strengthen it when
    available. Returns level (LOW/ELEVATED/HIGH), reasons, and protective action.
    """
    home_fav = p_home >= p_away
    p_fav = p_home if home_fav else p_away
    p_dog = p_away if home_fav else p_home
    non_win = round(1.0 - p_fav, 4)  # draw + dog win

    score = 0
    reasons: list[str] = []

    if p_fav < 0.62 and p_draw >= UPSET_DRAW_LIVE:
        score += 2
        reasons.append(
            f"Favourite only {p_fav:.0%} with a live {p_draw:.0%} draw — the Canada draw pattern."
        )
    if p_dog >= UPSET_DOG_EQUITY:
        score += 1
        reasons.append(
            f"Underdog has real {p_dog:.0%} win equity — not the lock the public sees."
        )
    if non_win >= UPSET_NONWIN:
        score += 1
        reasons.append(
            f"Favourite FAILS to win {non_win:.0%} of the time (draw {p_draw:.0%} + loss {p_dog:.0%})."
        )
    if fav_decimal_odds and fav_decimal_odds > 1.0:
        raw_implied = 1.0 / fav_decimal_odds
        if raw_implied - p_fav >= CHALK_ILLUSION_GAP and p_fav < 0.65:
            score += 1
            reasons.append(
                f"Priced like a {raw_implied:.0%} lock but true win is {p_fav:.0%} — overrated chalk."
            )
    if public_pct_on_fav is not None and public_pct_on_fav >= 0.70 and p_fav < 0.65:
        score += 2
        reasons.append(
            f"{public_pct_on_fav:.0%} of the public on the favourite vs {p_fav:.0%} true win — public trap."
        )
    if line_drifting_against_fav:
        score += 2
        reasons.append(
            "Line drifting AGAINST the favourite despite public money — reverse line movement (sharps fading)."
        )

    level = "HIGH" if score >= 4 else "ELEVATED" if score >= 2 else "LOW"
    if level == "LOW":
        action = "No upset flag — favourite is genuinely strong; back it normally."
    else:
        action = (
            "Do NOT lay the straight Win at full stake. Insure the draw "
            "(Double Chance / Draw No Bet) or take the dog at +value; if betting "
            "the favourite to win, cut to 0.5u."
        )

    return {
        "level": level,
        "score": score,
        "favourite_true_win": round(p_fav, 4),
        "non_win_prob": non_win,
        "reasons": reasons,
        "protective_action": action,
    }

