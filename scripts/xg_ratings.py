#!/usr/bin/env python3
"""xg_ratings.py - club attack/defense ratings that learn from shots on target, not only goals.

Walk-forward test (9,565 big-5 matches, 2021-08 -> 2026-12, ratings refit every month on past matches only, closing odds as the
yardstick; docs/validacion_uefa_20261209.md): 1X2 log-loss 0.9905 (goals only, 730-day memory) -> 0.9852. Paired bootstrap difference
-0.0053, 95% CI [-0.0075, -0.0030]; -0.0054 in 2021-24 and -0.0051 in 2024-26. The market is still 0.9680: this is a better
standalone model, not a better price than the closing line. Goals-only variants with shorter memory / stretch did NOT help.

Target per team-match = (1 - SHOT_W) * goals + SHOT_W * goals_per_sot * shots_on_target (falls back to goals when SOT is blank).
Quasi-Poisson ridge fit, exponential time decay (HALFLIFE days), per league. Lambdas are stretched around the league centre by
STRETCH because shot-based ratings are too compressed (top-quintile favourites won 72% vs 66% predicted before the stretch).

  python3 scripts/xg_ratings.py        # reads data/soccer/match_stats.csv (fetch_match_stats.py), writes data/soccer/club_ratings_xg.json
"""
from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HALFLIFE = 270.0
RIDGE = 1.0
SHOT_W = 0.5
STRETCH = 1.2
CENTRE_OFFSET = 0.1          # centre = mu + CENTRE_OFFSET (about half the home advantage)
MIN_MATCHES = 200            # fewer matches than this in a league: no ratings written
DATA = Path(__file__).resolve().parent.parent / "data" / "soccer"
SRC, OUT = DATA / "match_stats.csv", DATA / "club_ratings_xg.json"
# match_stats.csv mixes football-data names with three ESPN-style ones (1 match each); club_ratings.json keeps football-data names
CANON = {"Atl. Madrid": "Ath Madrid", "Rayo Vallecano": "Vallecano", "Dep. A Coruna": "La Coruna"}


def _num(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def fit(rows: list[dict], as_of: date, halflife: float = HALFLIFE, ridge: float = RIDGE, shot_w: float = SHOT_W) -> dict:
    """rows: date, home_team, away_team, home_goals, away_goals, home_sot, away_sot. Only matches before as_of are used."""
    ms = [r for r in rows if r["date"] < as_of]
    if not ms:
        return {"teams": {}, "mu": 0.0, "home_advantage": 0.0, "goals_per_sot": 0.0, "n_matches": 0}
    with_sot = [r for r in ms if _num(r.get("home_sot")) is not None and _num(r.get("away_sot")) is not None]
    sot_total = sum(_num(r["home_sot"]) + _num(r["away_sot"]) for r in with_sot)
    cg = (sum(float(r["home_goals"]) + float(r["away_goals"]) for r in with_sot) / sot_total) if sot_total else 0.0
    teams = sorted({r["home_team"] for r in ms} | {r["away_team"] for r in ms})
    ix = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    hi = np.array([ix[r["home_team"]] for r in ms])
    ai = np.array([ix[r["away_team"]] for r in ms])

    def target(goals, sot):
        s = _num(sot)
        return float(goals) if (shot_w == 0 or s is None) else (1 - shot_w) * float(goals) + shot_w * cg * s

    yh = np.array([target(r["home_goals"], r.get("home_sot")) for r in ms])
    ya = np.array([target(r["away_goals"], r.get("away_sot")) for r in ms])
    wt = np.array([0.5 ** (max(0, (as_of - r["date"]).days) / halflife) for r in ms])

    def f(x):
        mu, ha, at, df = x[0], x[1], x[2:2 + T], x[2 + T:]
        lh, la = np.exp(mu + ha + at[hi] - df[ai]), np.exp(mu + at[ai] - df[hi])
        nll = np.sum(wt * (lh - yh * np.log(lh))) + np.sum(wt * (la - ya * np.log(la))) + ridge * (np.sum(at ** 2) + np.sum(df ** 2))
        rh, ra = wt * (lh - yh), wt * (la - ya)
        g = np.zeros(2 + 2 * T)
        g[0], g[1] = rh.sum() + ra.sum(), rh.sum()
        np.add.at(g, 2 + hi, rh)
        np.add.at(g, 2 + ai, ra)
        np.add.at(g, 2 + T + ai, -rh)
        np.add.at(g, 2 + T + hi, -ra)
        g[2:2 + T] += 2 * ridge * at
        g[2 + T:] += 2 * ridge * df
        return nll, g

    x0 = np.zeros(2 + 2 * T)
    x0[0], x0[1] = math.log(max(0.5, float(np.mean(np.r_[yh, ya])))), 0.25
    x = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    n = {t: 0 for t in teams}
    for r in ms:
        n[r["home_team"]] += 1
        n[r["away_team"]] += 1
    return {"teams": {t: {"attack": round(float(x[2 + i]), 4), "defense": round(float(x[2 + T + i]), 4), "n_matches": n[t]} for t, i in ix.items()},
            "mu": round(float(x[0]), 4), "home_advantage": round(float(x[1]), 4), "goals_per_sot": round(cg, 4), "n_matches": len(ms)}


def stretch_lambdas(mu: float, home_adv: float, log_lh: float, log_la: float, k: float = STRETCH) -> tuple[float, float]:
    """Stretch both log-lambdas around the league centre. k=1 returns exp(log_lh), exp(log_la) unchanged."""
    c = mu + CENTRE_OFFSET
    return math.exp(c + k * (log_lh - c)), math.exp(c + k * (log_la - c))


def build_payload(rows: list[dict], as_of: date, min_matches: int = MIN_MATCHES) -> dict:
    leagues = {}
    for lg in sorted({r["league"] for r in rows}):
        sub = [r for r in rows if r["league"] == lg]
        fitted = fit(sub, as_of)
        if fitted["n_matches"] >= min_matches:
            leagues[lg] = {**fitted, "stretch": STRETCH, "halflife": HALFLIFE, "ridge": RIDGE, "shot_w": SHOT_W}
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "football-data.co.uk (shots on target)",
            "method": f"QuasiPoissonRidge(halflife={HALFLIFE}d, ridge={RIDGE}, shot_w={SHOT_W}) stretch={STRETCH}", "leagues": leagues}


def load_rows(path: Path = SRC) -> list[dict]:
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("home_goals") in (None, ""):
            continue
        out.append({"date": date.fromisoformat(r["date"]), "league": r["league"], "home_team": CANON.get(r["home_team"], r["home_team"]), "away_team": CANON.get(r["away_team"], r["away_team"]),
                    "home_goals": r["home_goals"], "away_goals": r["away_goals"], "home_sot": r.get("home_sot"), "away_sot": r.get("away_sot")})
    return out


if __name__ == "__main__":
    payload = build_payload(load_rows(), as_of=date.today())
    OUT.write_text(json.dumps(payload, indent=1))
    print({k: (v["n_matches"], v["home_advantage"]) for k, v in payload["leagues"].items()}, "->", OUT)
