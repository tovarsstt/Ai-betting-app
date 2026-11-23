"""
soccer_stacking.py — stacked ensemble for club-soccer 1X2, Caveman Locks.

Follows the 3-experts-plus-a-decider structure from the source video, using
signals already fit elsewhere in this repo where they exist:

    1. Poisson attack/defense   (poisson_regression.py -> score matrix 1X2,
       reused here via soccer_backtest.game_probs) — "team strength"
    2. Keener eigenvector strength (eigen_ratings.py — fit into every
       ratings file alongside Poisson but only ever displayed, never turned
       into a match probability) — a second, independently-derived read on
       the same "team strength" idea (not the video's literal 2013 pi-ratings
       system — that would be a new model built from scratch; this reuses
       what's already fitted and tested here)
    3. Recent counted form      (club_form.py — real points/goals from the
       last RECENT_N games, no model, just arithmetic)
    4. Match context             (rest_days_before() below — days since each
       side's last match on file; a short gap already implies a midweight
       game preceded this one, so this single number covers both halves of
       the video's "rest days + played midweek" variable)

The 5th layer LEARNS how much to trust each signal, per match, from real
graded history — instead of averaging them blind or picking one by hand.
Two algorithms are supported: multinomial logistic regression (fast, the
original pass) and XGBoost (the video's own cited benchmark winner over a
neural net). Same walk-forward discipline as soccer_backtest.py either way:
the meta-model must only ever be fit on rows dated before the match it's
pricing (see soccer_stacking_backtest.py for the monthly refit loop), or
it's just a fancier way to cheat with hindsight.

If a fold doesn't have enough graded rows (MIN_TRAIN_ROWS) or doesn't span
all three outcomes, fit_meta() refuses to fit rather than return a model
"learned" from noise — predict_blended() then falls back to the Poisson-only
read, which is the existing, already-validated baseline.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import date as _date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from soccer_backtest import game_probs

MIN_TRAIN_ROWS = 150   # per-fold floor before trusting a learned blend over Poisson alone
EIGEN_FLOOR = 1e-6     # guards log(0) on a team with a near-zero eigen rating

MetaModel = "LogisticRegression | XGBClassifier"   # documentation only — either exposes predict_proba/classes_


@dataclass(frozen=True)
class StackFeatures:
    poisson: tuple[float, float, float]   # (home, draw, away) from the Poisson matrix
    eigen_diff: Optional[float]           # log(eigen_home / eigen_away); None if either unrated
    form_diff: Optional[float]            # (home net goal rate) - (away net goal rate); None if either uncounted
    context_diff: Optional[float]         # home_rest_days - away_rest_days; None if either has no prior match on file


def eigen_feature(league: dict, home: str, away: str) -> Optional[float]:
    """log-ratio of Keener eigen ratings — the single feature that lets the
    meta-model use the strength signal Poisson doesn't capture the same way."""
    teams = league.get("teams", {})
    eh = teams.get(home, {}).get("eigen_rating")
    ea = teams.get(away, {}).get("eigen_rating")
    if not eh or not ea or eh <= 0 or ea <= 0:
        return None
    return math.log(max(eh, EIGEN_FLOOR) / max(ea, EIGEN_FLOOR))


def form_feature(home_form: Optional[dict], away_form: Optional[dict]) -> Optional[float]:
    """Net recent goal-rate differential from club_form.team_form() dicts —
    counted fact, not a model. Caller supplies the two team_form() results so
    this stays pure and I/O-free (easy to unit test, and reuses the already-
    walk-forward-safe as_of cutoff in club_form)."""
    if not home_form or not away_form:
        return None
    h_net = home_form["recent_gf_pg"] - home_form["recent_ga_pg"]
    a_net = away_form["recent_gf_pg"] - away_form["recent_ga_pg"]
    return h_net - a_net


def context_feature(home_rest: Optional[int], away_rest: Optional[int]) -> Optional[float]:
    """Rest-days differential — positive means the home side is fresher.
    None if either side has no prior match on file (season/dataset opener)."""
    if home_rest is None or away_rest is None:
        return None
    return float(home_rest - away_rest)


def rest_days_before(team: str, match_date: str, rows: list[dict]) -> Optional[int]:
    """Days since `team`'s most recent match strictly before match_date, from
    the same rows club_form.load_results() returns. None on that team's first
    match on file — no invented prior."""
    prior_dates = [
        r["date"] for r in rows
        if r["date"] < match_date and (r["home_team"] == team or r["away_team"] == team)
    ]
    if not prior_dates:
        return None
    last = max(prior_dates)
    return (_date.fromisoformat(match_date) - _date.fromisoformat(last)).days


def build_features(
    league: dict,
    home: str,
    away: str,
    home_form: Optional[dict],
    away_form: Optional[dict],
    home_rest: Optional[int] = None,
    away_rest: Optional[int] = None,
) -> Optional[StackFeatures]:
    """None when Poisson itself can't price the game (unfitted team) — same
    refusal soccer_backtest.game_probs already makes. Eigen/form/context can
    be missing individually (new club, no results yet) without blocking the
    Poisson-only fallback."""
    poisson = game_probs(league, home, away)
    if poisson is None:
        return None
    return StackFeatures(
        poisson=poisson,
        eigen_diff=eigen_feature(league, home, away),
        form_diff=form_feature(home_form, away_form),
        context_diff=context_feature(home_rest, away_rest),
    )


def to_vector(f: StackFeatures) -> Optional[list[float]]:
    """None if eigen, form, or context is missing — a partial feature row
    would silently tell the meta-model that signal is zero, not unknown, so
    it's excluded from training and from prediction (predict_blended falls
    back instead)."""
    if f.eigen_diff is None or f.form_diff is None or f.context_diff is None:
        return None
    return [f.poisson[0], f.poisson[1], f.poisson[2], f.eigen_diff, f.form_diff, f.context_diff]


def fit_meta(
    rows: list[tuple[list[float], int]],
    min_rows: int = MIN_TRAIN_ROWS,
    algorithm: str = "logistic",
):
    """Meta-blend over the 4 base signals (label: 0=home, 1=draw, 2=away).
    Refuses to fit below min_rows or when the fold doesn't contain all 3
    classes — a blend "learned" from too little data or a degenerate class
    split is noise, not a model.

    algorithm="logistic" (default): multinomial logistic regression — sklearn's
    lbfgs solver goes multinomial automatically for a 3-class target, no
    multi_class param needed (removed in sklearn >=1.7).
    algorithm="xgboost": gradient-boosted trees — the algorithm the source
    video's own benchmark research cites as beating a neural net on this
    exact task; can capture interactions a linear blend can't.
    """
    if len(rows) < min_rows:
        return None
    y = np.array([r[1] for r in rows])
    if len(set(y.tolist())) < 3:
        return None
    X = np.array([r[0] for r in rows])
    if algorithm == "xgboost":
        model = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        )
    else:
        model = LogisticRegression(max_iter=2000)
    model.fit(X, y)
    return model


def predict_blended(meta_model, features: StackFeatures) -> tuple[float, float, float]:
    """Blended (home, draw, away). Falls back to the Poisson-only read when
    there's no meta-model (undertrained fold) or this game is missing a base
    signal (new club, no eigen/form/context yet) — the existing, validated
    baseline, never a guess."""
    vec = to_vector(features)
    if meta_model is None or vec is None:
        return features.poisson
    probs = meta_model.predict_proba(np.array([vec]))[0]
    by_class = dict(zip(meta_model.classes_, probs))
    return (
        float(by_class.get(0, 0.0)),
        float(by_class.get(1, 0.0)),
        float(by_class.get(2, 0.0)),
    )
