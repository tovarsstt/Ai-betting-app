"""Live in-play soccer pricing: remaining goals from the pre-match lambdas, offset by the current score.

Implements the LIVE / IN-PLAY DISCIPLINE from skills/betting/soccer_skill.md:
the pre-match model expires at kickoff; the live fair price comes from the
remaining part of the pre-match lambdas. The remaining part follows
data/soccer/live_model.json (fitted on 11,088 matches 2021-26, see its note):
goals by stretch of the match (first minutes slow, added time of each half a
stretch of its own), the trailing side scores more and the leader less, and a
red card moves the rates. Exact forward recursion over the score grid
(no Monte Carlo). Out of sample it beats the flat clock at every minute.

Usage:
    from soccer_live import lambdas_from_ratings, live_probs
    lam_h, lam_a = lambdas_from_ratings("Serie A", "Lecce", "Roma")
    live_probs(lam_h, lam_a, minute=21, score_home=0, score_away=1)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CLUB_RATINGS = os.path.join(DATA_DIR, "soccer", "club_ratings.json")

REGULATION_MIN = 90
STOPPAGE_MIN = 5  # old flat-clock allowance; the added time now comes from live_model.json
MAX_GOALS = 12
LIVE_MODEL = os.path.join(DATA_DIR, "soccer", "live_model.json")
STEP_MIN = 0.5
_LM: dict | None = None


def _live_model() -> dict:
    global _LM
    if _LM is None:
        with open(LIVE_MODEL) as f:
            _LM = json.load(f)
    return _LM


def _axis_pos(minute: int, added: float | None = None) -> float:
    """Clock -> model axis (1st half 0-45, its added time 45-46, 2nd half 46-91, its added time 91-92).
    minute 45 or 90 with `added` minutes into the added time; a minute past 90 without `added` is read as added time."""
    if added is None and minute > REGULATION_MIN:
        minute, added = REGULATION_MIN, minute - REGULATION_MIN
    if added and minute in (45, REGULATION_MIN):
        cdf = _live_model()["stoppage_cdf_1h" if minute == 45 else "stoppage_cdf_2h"]
        x = min(max(added - 0.5, 0.0), 10.0)                 # displayed +k = k-th minute of added time
        k = int(x)
        share = 1.0 if added >= 10 else cdf[k] + (cdf[min(k + 1, 10)] - cdf[k]) * (x - k)
        return (45.0 if minute == 45 else 91.0) + min(share, 1.0)
    return float(minute) if minute <= 45 else float(minute) + 1.0


def remaining_share(minute: int, added: float | None = None) -> float:
    """Share of a match's goals still to come at this clock (level score, 11 v 11)."""
    t, out = _axis_pos(minute, added), 0.0
    for (lo, hi), wb in zip(_live_model()["edges"], _live_model()["w"]):
        out += wb * max(0.0, hi - max(t, lo)) / (hi - lo)
    return out


def _forward(
    lam_home_full: float, lam_away_full: float, minute: int, score_home: int, score_away: int,
    added: float | None, red_home: int, red_away: int, tempo_mult: float, absorb_lead: int | None = None,
) -> tuple[np.ndarray, float]:
    """Exact forward recursion over the grid of MORE goals (home i, away j) in 0.5 min steps; the rate of each side moves with
    the score (diff clipped at +-2) and the red cards already shown. absorb_lead: mass that reaches a home lead of that size
    is taken out and returned as the second value (P(home ever leads by it))."""
    M = _live_model()
    sm = {int(k): v for k, v in M["score_mult"].items()}
    rm = {int(k): v for k, v in M["red_mult"].items()} | {0: 1.0}
    K = MAX_GOALS + 1
    I, J = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    lead = score_home + I - score_away - J
    dif = np.clip(lead, -2, 2)
    rate_h = lam_home_full * tempo_mult * rm[max(-1, min(1, red_away - red_home))] * np.vectorize(sm.get)(dif)
    rate_a = lam_away_full * tempo_mult * rm[max(-1, min(1, red_home - red_away))] * np.vectorize(sm.get)(-dif)
    G = np.zeros((K, K))
    G[0, 0] = 1.0
    hit = 0.0
    t = _axis_pos(minute, added)
    for (lo, hi), wb in zip(M["edges"], M["w"]):
        t = max(t, lo)
        while t < hi - 1e-9:
            dt = min(STEP_MIN, hi - t)
            ph = 1.0 - np.exp(-rate_h * wb / (hi - lo) * dt)
            pa = 1.0 - np.exp(-rate_a * wb / (hi - lo) * dt)
            N = G * (1 - ph) * (1 - pa)
            N[1:, :] += (G * ph * (1 - pa))[:-1, :]
            N[:, 1:] += (G * (1 - ph) * pa)[:, :-1]
            N[1:, 1:] += (G * ph * pa)[:-1, :-1]
            if absorb_lead is not None:
                up = lead >= absorb_lead
                hit += float(N[up].sum())
                N[up] = 0.0
            G, t = N, t + dt
    return G, hit


def remaining_goal_matrix(
    lam_home_full: float, lam_away_full: float, minute: int, score_home: int, score_away: int,
    added: float | None = None, red_home: int = 0, red_away: int = 0, tempo_mult: float = 1.0,
) -> list[list[float]]:
    """P(home scores i MORE, away j MORE) from this clock to the final whistle (see _forward)."""
    return _forward(lam_home_full, lam_away_full, minute, score_home, score_away, added, red_home, red_away, tempo_mult)[0].tolist()


def lambdas_from_ratings(league: str, home: str, away: str) -> tuple[float, float]:
    """Pre-match lambdas from the fitted per-league Poisson ratings.

    Raises KeyError on any name miss — an alias miss must never fall through
    to a silent heuristic price (reference_club_name_aliases lesson).
    """
    with open(CLUB_RATINGS) as f:
        leagues = json.load(f)["leagues"]
    pool_name = RATINGS_POOL.get(league, league)
    if pool_name not in leagues:
        raise KeyError(f"league not fitted: {pool_name!r} (have {sorted(leagues)})")
    lg = leagues[pool_name]
    teams = lg["teams"]
    missing = [t for t in (home, away) if t not in teams]
    if missing:
        raise KeyError(f"team(s) not in {league} ratings: {missing}")
    lam_h = math.exp(lg["mu"] + lg["home_advantage"] + teams[home]["attack"] - teams[away]["defense"])
    lam_a = math.exp(lg["mu"] + teams[away]["attack"] - teams[home]["defense"])
    return lam_h, lam_a


def _poisson_pmf(lam: float, kmax: int) -> list[float]:
    pmf = [math.exp(-lam)]
    for k in range(1, kmax + 1):
        pmf.append(pmf[-1] * lam / k)
    return pmf


def live_probs(
    lam_home_full: float,
    lam_away_full: float,
    minute: int,
    score_home: int,
    score_away: int,
    added: float | None = None,
    red_home: int = 0,
    red_away: int = 0,
) -> dict[str, float]:
    """Full-time market probabilities conditioned on the live state (clock, score, red cards)."""
    if minute < 0 or score_home < 0 or score_away < 0:
        raise ValueError("minute and scores must be non-negative")
    G = remaining_goal_matrix(lam_home_full, lam_away_full, minute, score_home, score_away, added, red_home, red_away)
    frac_left = remaining_share(minute, added)

    p_home = p_draw = p_away = 0.0
    exp_rem = 0.0
    p_away_m15 = 0.0  # away -1.5 handicap
    p_home_m15 = 0.0
    over = {1.5: 0.0, 2.5: 0.0, 3.5: 0.0}
    p_btts = 0.0
    for i, row in enumerate(G):
        for j, p in enumerate(row):
            exp_rem += (i + j) * p
            gh, ga = score_home + i, score_away + j
            if gh > ga:
                p_home += p
                if gh - ga >= 2:
                    p_home_m15 += p
            elif gh == ga:
                p_draw += p
            else:
                p_away += p
                if ga - gh >= 2:
                    p_away_m15 += p
            tot_goals = gh + ga
            for line in over:
                if tot_goals > line:
                    over[line] += p
            if gh >= 1 and ga >= 1:
                p_btts += p

    # renormalize the truncated matrix
    mass = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / mass, p_draw / mass, p_away / mass

    no_push = 1.0 - p_draw
    return {
        "home": p_home,
        "draw": p_draw,
        "away": p_away,
        "home_dnb": p_home / no_push if no_push > 0 else 0.0,
        "away_dnb": p_away / no_push if no_push > 0 else 0.0,
        "home_dc": p_home + p_draw,   # 1X
        "away_dc": p_away + p_draw,   # X2
        "home_minus_1_5": p_home_m15 / mass,
        "away_minus_1_5": p_away_m15 / mass,
        "over_1_5": min(1.0, over[1.5] / mass),
        "over_2_5": min(1.0, over[2.5] / mass),
        "over_3_5": min(1.0, over[3.5] / mass),
        "under_2_5": max(0.0, 1.0 - over[2.5] / mass),
        "under_3_5": max(0.0, 1.0 - over[3.5] / mass),
        "btts": min(1.0, p_btts / mass),
        "exp_goals_remaining": exp_rem / mass,
        "minute": float(minute),
        "frac_left": frac_left,
    }


BASELINE_SOT_PER_MIN = 0.09   # ~8.5 combined shots-on-target per 95 min
TEMPO_PRIOR_MIN = 90          # shrinkage: prior worth 90 min of baseline
TEMPO_FLOOR, TEMPO_CEIL = 0.7, 1.5


def tempo_multiplier(total_sot: int, minute: int) -> float:
    """Bounded run-of-play multiplier for remaining lambdas.

    Shrinks the observed combined shots-on-target rate toward the league
    baseline (prior worth TEMPO_PRIOR_MIN minutes) so early-game noise can't
    explode the estimate; clamped to [0.7, 1.5].
    """
    if minute <= 0:
        return 1.0
    expected = BASELINE_SOT_PER_MIN * (minute + TEMPO_PRIOR_MIN)
    observed = total_sot + BASELINE_SOT_PER_MIN * TEMPO_PRIOR_MIN
    return min(TEMPO_CEIL, max(TEMPO_FLOOR, observed / expected))


def asian_ev(pmf: dict[int, float], line: float, price: float, side: str) -> float:
    """EV per unit staked for an asian total/handicap line vs an integer pmf.

    pmf maps final integer outcome (total goals, or signed margin) -> prob.
    Quarter lines (x.25 / x.75) split into the two adjacent half-lines, so
    over X.25 half-LOSES on exactly X and over X.75 half-WINS on exactly X+1.
    """
    if side not in ("over", "under"):
        raise ValueError(f"side must be 'over' or 'under', got {side!r}")

    def half_ev(sub_line: float) -> float:
        if side == "over":
            p_win = sum(p for k, p in pmf.items() if k > sub_line)
        else:
            p_win = sum(p for k, p in pmf.items() if k < sub_line)
        p_push = sum(p for k, p in pmf.items() if k == sub_line)
        p_lose = 1.0 - p_win - p_push
        return p_win * (price - 1.0) - p_lose

    if round(line * 4) % 2 == 1:  # quarter line
        return 0.5 * half_ev(line - 0.25) + 0.5 * half_ev(line + 0.25)
    return half_ev(line)


def asian_handicap_ev(margin_pmf: dict[int, float], handicap: float, price: float) -> float:
    """EV for backing a team at an asian handicap (e.g. -3.25) at `price`.

    margin_pmf maps final (team goals - opponent goals) -> prob. The bet wins
    when margin + handicap > 0, so it is `asian_ev` with line = -handicap.
    """
    return asian_ev(margin_pmf, -handicap, price, "over")


def total_pmf(
    lam_home_full: float,
    lam_away_full: float,
    minute: int,
    score_home: int,
    score_away: int,
    tempo_mult: float = 1.0,
    added: float | None = None,
    red_home: int = 0,
    red_away: int = 0,
) -> tuple[dict[int, float], dict[int, float]]:
    """(total-goals pmf, home-minus-away margin pmf) conditioned on live state (same model as live_probs, rates x tempo_mult)."""
    G = remaining_goal_matrix(lam_home_full, lam_away_full, minute, score_home, score_away, added, red_home, red_away, tempo_mult)
    mass = sum(map(sum, G))
    totals: dict[int, float] = {}
    margins: dict[int, float] = {}
    for i, row in enumerate(G):
        for j, p in enumerate(row):
            p /= mass
            gh, ga = score_home + i, score_away + j
            totals[gh + ga] = totals.get(gh + ga, 0.0) + p
            margins[gh - ga] = margins.get(gh - ga, 0.0) + p
    return totals, margins


def _ever_lead_raw(lam_home_full: float, lam_away_full: float, by: int, minute: int, score_home: int, score_away: int,
                   added: float | None = None, red_home: int = 0, red_away: int = 0) -> float:
    return _forward(lam_home_full, lam_away_full, minute, score_home, score_away, added, red_home, red_away, 1.0, absorb_lead=by)[1]


def ever_leads_prob(
    lam_home_full: float,
    lam_away_full: float,
    by: int = 1,
    minute: int = 0,
    score_home: int = 0,
    score_away: int = 0,
    added: float | None = None,
    red_home: int = 0,
    red_away: int = 0,
) -> float:
    """P(home team's lead reaches `by` at ANY point) — the 1UP / 2UP markets.

    Stake's "1x2 (1UP)" pays the moment your side goes a goal ahead, even if
    the match is later drawn or lost, so it CANNOT be read off the final-score
    matrix. Exact: the live model's recursion with the mass that reaches the
    lead taken out as it gets there. 1UP gets the logit shift of
    live_model.json (ever_lead_logit_shift: the Poisson from the close
    under-states it ~2 points, stable 2021-24 and 2024-26); 2UP has none.
    """
    if by < 1:
        raise ValueError("by must be at least 1")
    if score_home - score_away >= by:
        return 1.0
    p = _ever_lead_raw(lam_home_full, lam_away_full, by, minute, score_home, score_away, added, red_home, red_away)
    c = _live_model().get("ever_lead_logit_shift", {}).get(str(by), 0.0)
    if c == 0.0 or not 0.0 < p < 1.0:
        return p
    return 1.0 / (1.0 + math.exp(-(math.log(p / (1.0 - p)) + c)))


def lambdas_from_market(p_home: float, p_draw: float, p_away: float) -> tuple[float, float]:
    """Back out (lambda_home, lambda_away) that reproduce devigged 1X2 probs.

    For a match where one side is missing from the fitted ratings, the market
    is the only honest source — this converts its 1X2 into the goal rates the
    rest of the engine needs, instead of inventing a rating.
    """
    total = p_home + p_draw + p_away
    if abs(total - 1.0) > 0.02:
        raise ValueError(f"probs must be devigged and sum to 1 (got {total:.3f})")

    def probs(lh: float, la: float) -> tuple[float, float, float]:
        # independent Poisson at kickoff: the definition the live model's lambdas were fitted with (Pinnacle close -> lambdas)
        ph, pa = _poisson_pmf(lh, MAX_GOALS), _poisson_pmf(la, MAX_GOALS)
        h = sum(ph[i] * pa[j] for i in range(len(ph)) for j in range(len(pa)) if i > j)
        d = sum(ph[i] * pa[i] for i in range(min(len(ph), len(pa))))
        m = sum(ph) * sum(pa)
        return h / m, d / m, (m - h - d) / m

    # 2-D bisection on (total goals, goal difference): both are monotone in
    # the pair, so a coarse grid + refinement converges quickly and reliably.
    best, best_err = (1.3, 1.3), 9.9
    for tot in [x / 10 for x in range(15, 45)]:          # 1.5 – 4.4 expected goals
        for share in [x / 100 for x in range(20, 81)]:   # home's share of them
            lh, la = tot * share, tot * (1 - share)
            ph, pd, pa = probs(lh, la)
            err = (ph - p_home) ** 2 + (pd - p_draw) ** 2 + (pa - p_away) ** 2
            if err < best_err:
                best, best_err = (lh, la), err
    return best


ESPN_LEAGUE_CODES = {
    "Serie A": "ita.1",
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Bundesliga": "ger.1",
    "Ligue 1": "fra.1",
    "Champions League": "uefa.champions",
    "Europa League": "uefa.europa",
}
# UEFA cup matches cross leagues, so they price off the pooled "Europe" fit
# (anchored by real cross-league results — see fit_club_ratings.py).
RATINGS_POOL = {
    "Champions League": "Europe",
    "Europa League": "Europe",
}


def fetch_live_state(league: str, team_hint: str) -> dict[str, object]:
    """Live minute / score / shots-on-target for the match containing team_hint.

    Free ESPN endpoints only (default urllib UA — ESPN 403s Mozilla UAs).
    Raises KeyError when the league has no ESPN code, LookupError when no
    match on today's board contains team_hint.
    """
    import urllib.request

    code = ESPN_LEAGUE_CODES.get(league)
    if code is None:
        raise KeyError(f"no ESPN code for league {league!r}")
    base = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}"
    with urllib.request.urlopen(urllib.request.Request(f"{base}/scoreboard"), timeout=10) as r:
        board = json.load(r)
    events = [e for e in board.get("events", []) if team_hint.lower() in e["name"].lower()]
    if not events:
        raise LookupError(f"no live/scheduled match for {team_hint!r} in {league}")
    ev = events[0]
    comp = ev["competitions"][0]
    clock = str(ev["status"].get("displayClock", "0'")).replace("'", "")
    try:
        minute = int(clock.split("+")[0])
    except ValueError:
        minute = 0
    try:
        added = float(clock.split("+")[1]) if "+" in clock else None   # "90'+3'" -> 3 minutes into the added time
    except ValueError:
        added = None
    if "HALFTIME" in str(ev["status"]["type"].get("name", "")).upper():
        minute, added = 45, 10.0                                        # the first half's added time is over
    scores = {c["homeAway"]: int(c.get("score", 0) or 0) for c in comp["competitors"]}
    side_of = {(c.get("team") or {}).get("id"): c["homeAway"] for c in comp["competitors"]}
    reds = {"home": 0, "away": 0}
    for d in comp.get("details") or []:
        side = side_of.get((d.get("team") or {}).get("id"))
        if d.get("redCard") and side:
            reds[side] += 1
    total_sot = None
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{base}/summary?event={ev['id']}"), timeout=10
        ) as r:
            summary = json.load(r)
        sot = 0
        for team in summary.get("boxscore", {}).get("teams", []):
            for stat in team.get("statistics", []):
                if stat.get("name") == "shotsOnTarget":
                    sot += int(float(stat.get("displayValue", 0)))
        total_sot = sot
    except Exception:
        pass  # stats feed is best-effort; pricing works without it
    return {
        "minute": minute,
        "added": added,
        "red_home": reds["home"],
        "red_away": reds["away"],
        "score_home": scores.get("home", 0),
        "score_away": scores.get("away", 0),
        "total_sot": total_sot,
        "status": ev["status"]["type"]["description"],
        "event_name": ev["name"],
    }


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Live soccer fair probs (time-decayed Poisson)")
    ap.add_argument("league")
    ap.add_argument("home")
    ap.add_argument("away")
    ap.add_argument("--minute", type=int, required=True)
    ap.add_argument("--score", required=True, help="home-away, e.g. 0-1")
    args = ap.parse_args()
    sh, sa = (int(x) for x in args.score.split("-"))
    lam_h, lam_a = lambdas_from_ratings(args.league, args.home, args.away)
    probs = live_probs(lam_h, lam_a, args.minute, sh, sa)
    print(json.dumps(probs, indent=2))


if __name__ == "__main__":
    _main()
