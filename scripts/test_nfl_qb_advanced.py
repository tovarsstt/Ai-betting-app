"""Tests for nfl_qb_advanced.py — pure math on small synthetic PBP rows."""
from nfl_qb_advanced import qb_advanced_stats


def _pass(yards_gained=8.0, complete=1, pass_touchdown=0, interception=0,
          sack=0, air_yards=5.0, epa=0.3):
    return dict(play_type="pass", yards_gained=yards_gained, complete_pass=complete,
                pass_touchdown=pass_touchdown, interception=interception, sack=sack,
                air_yards=air_yards, epa=epa)


def test_none_on_no_pass_plays():
    assert qb_advanced_stats([dict(play_type="run")]) is None


def test_any_a_matches_pfr_formula_on_a_simple_case():
    # 2 completions of 10 yards each, no TD/INT/sack: ANY/A = 20/2 = 10.0
    plays = [_pass(yards_gained=10.0), _pass(yards_gained=10.0)]
    r = qb_advanced_stats(plays)
    assert r["any_a"] == 10.0
    assert r["attempts"] == 2
    assert r["sacks"] == 0


def test_any_a_rewards_touchdowns_and_penalizes_interceptions():
    base = [_pass(yards_gained=10.0), _pass(yards_gained=10.0)]
    with_td = base + [_pass(yards_gained=0.0, pass_touchdown=1, complete=1)]
    with_int = base + [_pass(yards_gained=0.0, interception=1, complete=0)]
    r_base = qb_advanced_stats(base)
    r_td = qb_advanced_stats(with_td)
    r_int = qb_advanced_stats(with_int)
    assert r_td["any_a"] > r_base["any_a"]
    assert r_int["any_a"] < r_base["any_a"]


def test_sack_counts_toward_denominator_and_its_negative_yards():
    # 1 completion of 10 yards, 1 sack for -7: attempts=1, sacks=1, plays=2.
    plays = [_pass(yards_gained=10.0), _pass(yards_gained=-7.0, complete=0, sack=1, air_yards=None)]
    r = qb_advanced_stats(plays)
    assert r["attempts"] == 1
    assert r["sacks"] == 1
    assert r["plays"] == 2
    assert r["any_a"] == round((10.0 - 7.0) / 2, 2)


def test_completion_pct_excludes_sacks_from_denominator():
    plays = [_pass(complete=1), _pass(complete=0), _pass(sack=1, complete=0, air_yards=None)]
    r = qb_advanced_stats(plays)
    assert r["attempts"] == 2   # 3 plays minus 1 sack
    assert r["completion_pct"] == 0.5


def test_adot_only_averages_targets_with_air_yards_and_skips_sacks():
    plays = [_pass(air_yards=10.0), _pass(air_yards=20.0), _pass(sack=1, air_yards=None, complete=0)]
    r = qb_advanced_stats(plays)
    assert r["adot"] == 15.0


def test_adot_none_when_no_targets_have_air_yards():
    plays = [_pass(sack=1, air_yards=None, complete=0)]
    r = qb_advanced_stats(plays)
    assert r["adot"] is None


def test_adot_ignores_pandas_nan_not_just_none():
    # pandas DataFrame.to_dict("records") leaves missing numerics as NaN
    # (a float), not None — `x is not None` lets a NaN through and any sum()
    # over it silently becomes NaN. Confirmed bug 2026-09-25 on real data
    # (every real QB's aDOT printed "nan").
    nan = float("nan")
    plays = [_pass(air_yards=10.0), _pass(air_yards=nan, sack=1, complete=0)]
    r = qb_advanced_stats(plays)
    assert r["adot"] == 10.0
