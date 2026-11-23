"""
Tests for soccer_stacking.py — pure math + tiny synthetic folds, no CSV/network.
Mirrors test_soccer_backtest.py's style: fixed fixtures, no refits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from soccer_stacking import (
    MIN_TRAIN_ROWS,
    StackFeatures,
    build_features,
    context_feature,
    eigen_feature,
    fit_meta,
    form_feature,
    predict_blended,
    rest_days_before,
    to_vector,
)

LEAGUE = {
    "mu": 0.1, "home_advantage": 0.2,
    "teams": {
        "A": {"attack": 0.3, "defense": 0.1, "eigen_rating": 0.08},
        "B": {"attack": -0.1, "defense": -0.2, "eigen_rating": 0.02},
        "C": {"attack": None, "defense": None, "eigen_rating": None},
    },
}


def test_eigen_feature_positive_when_home_stronger():
    assert eigen_feature(LEAGUE, "A", "B") > 0
    assert eigen_feature(LEAGUE, "B", "A") < 0


def test_eigen_feature_none_when_team_missing_or_zero():
    assert eigen_feature(LEAGUE, "A", "C") is None
    assert eigen_feature(LEAGUE, "A", "Z") is None


def test_form_feature_positive_when_home_in_better_form():
    home_form = {"recent_gf_pg": 2.0, "recent_ga_pg": 0.5}
    away_form = {"recent_gf_pg": 1.0, "recent_ga_pg": 1.5}
    assert form_feature(home_form, away_form) > 0
    assert form_feature(away_form, home_form) < 0


def test_form_feature_none_when_either_side_missing():
    home_form = {"recent_gf_pg": 2.0, "recent_ga_pg": 0.5}
    assert form_feature(home_form, None) is None
    assert form_feature(None, None) is None


def test_context_feature_positive_when_home_fresher():
    assert context_feature(7, 3) > 0
    assert context_feature(3, 7) < 0


def test_context_feature_none_when_either_side_has_no_prior_match():
    assert context_feature(None, 5) is None
    assert context_feature(5, None) is None


def test_rest_days_before_counts_gap_to_most_recent_prior_match():
    rows = [
        {"date": "2026-01-01", "home_team": "A", "away_team": "B"},
        {"date": "2026-01-10", "home_team": "C", "away_team": "A"},
    ]
    assert rest_days_before("A", "2026-01-17", rows) == 7   # most recent, not the first


def test_rest_days_before_none_on_first_match_on_file():
    rows = [{"date": "2026-01-10", "home_team": "C", "away_team": "B"}]
    assert rest_days_before("A", "2026-01-17", rows) is None


def test_build_features_none_for_unfitted_team():
    assert build_features(LEAGUE, "A", "Z", None, None) is None
    assert build_features(LEAGUE, "A", "C", None, None) is None  # poisson needs attack/defense


def test_build_features_carries_poisson_even_without_form_or_context():
    f = build_features(LEAGUE, "A", "B", None, None)
    assert f is not None
    assert abs(sum(f.poisson) - 1.0) < 1e-6
    assert f.eigen_diff is not None   # both teams rated in LEAGUE
    assert f.form_diff is None        # no form dicts supplied
    assert f.context_diff is None     # no rest-day args supplied


def test_to_vector_requires_eigen_form_and_context():
    complete = StackFeatures(poisson=(0.5, 0.25, 0.25), eigen_diff=0.3, form_diff=0.4, context_diff=1.0)
    incomplete = StackFeatures(poisson=(0.5, 0.25, 0.25), eigen_diff=None, form_diff=0.4, context_diff=1.0)
    assert to_vector(complete) == [0.5, 0.25, 0.25, 0.3, 0.4, 1.0]
    assert to_vector(incomplete) is None


def _synthetic_training_rows(n_per_class: int = 60) -> list[tuple[list[float], int]]:
    """Rows where the base signals cleanly separate the 3 classes — a working
    fit_meta() should recover that separation, not just avoid crashing."""
    rows = []
    for _ in range(n_per_class):
        rows.append(([0.70, 0.20, 0.10, 1.2, 0.8, 2.0], 0))    # home signals dominant -> home win
        rows.append(([0.30, 0.45, 0.25, 0.0, 0.0, 0.0], 1))    # balanced + tight -> draw
        rows.append(([0.10, 0.20, 0.70, -1.2, -0.8, -2.0], 2))  # away signals dominant -> away win
    return rows


def test_fit_meta_returns_none_below_min_rows():
    rows = _synthetic_training_rows(n_per_class=2)
    assert len(rows) < MIN_TRAIN_ROWS
    assert fit_meta(rows) is None


def test_fit_meta_returns_none_when_only_one_class_present():
    rows = [([0.7, 0.2, 0.1, 1.0, 1.0, 1.0], 0) for _ in range(MIN_TRAIN_ROWS + 10)]
    assert fit_meta(rows) is None


def test_fit_meta_recovers_separable_signal():
    rows = _synthetic_training_rows()
    model = fit_meta(rows)
    assert model is not None
    p_home = predict_blended(model, StackFeatures((0.7, 0.2, 0.1), 1.2, 0.8, 2.0))
    p_away = predict_blended(model, StackFeatures((0.1, 0.2, 0.7), -1.2, -0.8, -2.0))
    assert p_home[0] > p_home[1] and p_home[0] > p_home[2]   # home class wins out
    assert p_away[2] > p_away[0] and p_away[2] > p_away[1]   # away class wins out
    assert abs(sum(p_home) - 1.0) < 1e-6


def test_fit_meta_xgboost_also_recovers_separable_signal():
    rows = _synthetic_training_rows()
    model = fit_meta(rows, algorithm="xgboost")
    assert model is not None
    p_home = predict_blended(model, StackFeatures((0.7, 0.2, 0.1), 1.2, 0.8, 2.0))
    p_away = predict_blended(model, StackFeatures((0.1, 0.2, 0.7), -1.2, -0.8, -2.0))
    assert p_home[0] > p_home[1] and p_home[0] > p_home[2]
    assert p_away[2] > p_away[0] and p_away[2] > p_away[1]
    assert abs(sum(p_home) - 1.0) < 1e-4   # xgboost softprob, looser float tolerance


def test_predict_blended_falls_back_to_poisson_without_meta_model():
    f = StackFeatures(poisson=(0.55, 0.25, 0.20), eigen_diff=0.3, form_diff=0.1, context_diff=1.0)
    assert predict_blended(None, f) == f.poisson


def test_predict_blended_falls_back_to_poisson_without_full_features():
    f = StackFeatures(poisson=(0.55, 0.25, 0.20), eigen_diff=None, form_diff=0.1, context_diff=1.0)
    rows = _synthetic_training_rows()
    model = fit_meta(rows)
    assert predict_blended(model, f) == f.poisson
