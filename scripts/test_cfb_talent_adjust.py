"""Tests for cfb_talent_adjust.py — pure math on small synthetic talent data."""
import math

from cfb_talent_adjust import (
    TALENT_SCALE,
    fit_talent_regression,
    shrink_toward_talent_prior,
    talent_adjusted_rate,
    talent_percentiles,
)


def test_talent_percentiles_zscores_around_the_real_mean():
    comps = {"A": 900, "B": 700, "C": 500, "D": 300}
    z = talent_percentiles(comps)
    assert z["A"] > z["B"] > z["C"] > z["D"]
    assert abs(sum(z.values())) < 1e-9   # z-scores sum to ~0


def test_talent_percentiles_handles_uniform_field():
    comps = {"A": 500, "B": 500, "C": 500}
    z = talent_percentiles(comps)
    assert all(v == 0.0 for v in z.values())


def test_talent_percentiles_single_team_is_neutral():
    assert talent_percentiles({"A": 900}) == {"A": 0.0}


def test_talent_adjusted_rate_boosts_the_more_talented_side():
    boosted = talent_adjusted_rate(2.5, own_talent_z=1.5, opp_talent_z=-1.5)
    assert boosted > 2.5


def test_talent_adjusted_rate_reduces_the_less_talented_side():
    reduced = talent_adjusted_rate(2.5, own_talent_z=-1.5, opp_talent_z=1.5)
    assert reduced < 2.5


def test_talent_adjusted_rate_neutral_on_equal_talent():
    same = talent_adjusted_rate(2.5, own_talent_z=0.5, opp_talent_z=0.5)
    assert same == 2.5


def test_talent_adjusted_rate_passthrough_when_talent_unknown():
    assert talent_adjusted_rate(2.5, own_talent_z=None, opp_talent_z=1.0) == 2.5
    assert talent_adjusted_rate(2.5, own_talent_z=1.0, opp_talent_z=None) == 2.5


def test_talent_adjusted_rate_never_goes_negative():
    # An extreme, unrealistic gap shouldn't produce a negative scoring rate.
    floored = talent_adjusted_rate(2.5, own_talent_z=-20.0, opp_talent_z=20.0)
    assert floored >= 0.0


def test_talent_adjusted_rate_matches_the_old_linear_form_for_small_gaps():
    # exp(x) ~= 1+x for small x -> validated small-gap matchups (e.g. the
    # real Georgia z=2.60 vs Oklahoma z=1.85 gap of 0.75) shouldn't move much
    # from the previous linear behavior.
    gap = 0.75
    linear = 1.0 + TALENT_SCALE * gap
    exponential = talent_adjusted_rate(1.0, own_talent_z=gap, opp_talent_z=0.0)
    assert abs(exponential - linear) < 0.01


def test_talent_adjusted_rate_grows_the_correction_for_a_big_gap_instead_of_capping_it():
    # At a big gap the exponential form pulls further ahead of the old linear
    # form rather than staying pinned to it — the actual fix for
    # under-correcting extreme mismatches.
    gap = 4.0
    linear = 1.0 + TALENT_SCALE * gap
    exponential = talent_adjusted_rate(1.0, own_talent_z=gap, opp_talent_z=0.0)
    assert exponential > linear


def test_fit_talent_regression_recovers_a_known_linear_relationship():
    # y = 2 + 3*z exactly -> OLS should recover intercept=2, slope=3.
    pairs = [(-1.0, -1.0), (0.0, 2.0), (1.0, 5.0), (2.0, 8.0)]
    intercept, slope = fit_talent_regression(pairs)
    assert abs(intercept - 2.0) < 1e-9
    assert abs(slope - 3.0) < 1e-9


def test_fit_talent_regression_falls_back_to_the_mean_with_no_variation():
    pairs = [(0.5, 3.0), (0.5, 5.0)]
    intercept, slope = fit_talent_regression(pairs)
    assert intercept == 4.0
    assert slope == 0.0


def test_fit_talent_regression_empty_input():
    assert fit_talent_regression([]) == (0.0, 0.0)


def test_shrink_toward_talent_prior_leans_on_the_prior_for_a_single_game_sample():
    # Howard-shaped case: talent_z=-0.4, 1 real game showing an extreme
    # allowed rate of 6.0, real fitted prior line ~3.8 - 1.5*z.
    shrunk = shrink_toward_talent_prior(
        team_value=6.0, talent_z=-0.4, n_games=1,
        intercept=3.8, slope=-1.5, prior_games=6.0)
    prior = 3.8 + -1.5 * -0.4
    assert prior < shrunk < 6.0   # pulled toward the prior, not fully there


def test_shrink_toward_talent_prior_trusts_a_large_sample():
    shrunk = shrink_toward_talent_prior(
        team_value=6.0, talent_z=-0.4, n_games=160,
        intercept=3.8, slope=-1.5, prior_games=6.0)
    assert shrunk > 5.9


def test_shrink_toward_talent_prior_passthrough_when_talent_unknown():
    assert shrink_toward_talent_prior(6.0, None, 1, 3.8, -1.5) == 6.0


def test_shrink_toward_talent_prior_untouched_at_or_above_min_reliable_games():
    # A normal 2-4-game early-season sample (this week's real ceiling for
    # most FBS teams) is trusted outright, even if it wildly outperforms the
    # talent-conditioned prior — that outperformance IS the real signal
    # (the Indiana Hoosiers case).
    assert shrink_toward_talent_prior(
        team_value=5.667, talent_z=1.041, n_games=3,
        intercept=2.338, slope=1.298, min_reliable_games=2) == 5.667
