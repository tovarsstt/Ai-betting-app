"""tipster_track: grading, flat-stake ROI, and the prospective-vs-retro split (no network, temp files only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tipster_track as tt


def _pick(**kw):
    base = dict(tipster="T", player="A", stat="recY", side="over", line=50.5, odds=1.9, p_sim=0.5,
                prospective=True, posted=True, actual=None, result=None)
    base.update(kw)
    return base


def test_grade_over_wins_when_actual_exceeds_line_and_under_wins_when_below():
    assert tt.grade(_pick(side="over", line=50.5), 60)["result"] == "win"
    assert tt.grade(_pick(side="under", line=50.5), 40)["result"] == "win"
    assert tt.grade(_pick(side="over", line=50.5), 40)["result"] == "loss"


def test_grade_exact_line_is_a_push():
    assert tt.grade(_pick(line=50.0), 50)["result"] == "push"


def test_grade_returns_a_new_dict_without_mutating_the_input():
    p = _pick()
    g = tt.grade(p, 70)
    assert p["result"] is None and g["actual"] == 70


def test_summary_counts_only_prospective_picks_toward_the_target():
    ps = [tt.grade(_pick(), 60), tt.grade(_pick(prospective=False), 60)]
    s = tt.summary(ps)
    assert s["prospective"]["n"] == 1 and s["retro"]["n"] == 1


def test_summary_flat_roi_uses_decimal_odds_and_skips_picks_without_odds():
    ps = [tt.grade(_pick(odds=2.0), 60), tt.grade(_pick(odds=2.0), 40), tt.grade(_pick(odds=None), 60)]
    s = tt.summary(ps)["prospective"]
    assert s["wins"] == 2 and s["losses"] == 1
    assert s["roi"] == 0.0 and s["n_roi"] == 2


def test_summary_expected_wins_sums_sim_probabilities_of_decided_picks():
    ps = [tt.grade(_pick(p_sim=0.6), 60), tt.grade(_pick(p_sim=0.3), 40)]
    s = tt.summary(ps)["prospective"]
    assert abs(s["expected_wins"] - 0.9) < 1e-9


def test_summary_includes_picks_the_tipster_omitted_from_his_story():
    ps = [tt.grade(_pick(posted=True), 60), tt.grade(_pick(posted=False), 40)]
    s = tt.summary(ps)["prospective"]
    assert s["n"] == 2 and s["wins"] == 1 and s["omitted"] == 1


def test_wilson_interval_widens_with_small_samples():
    lo1, hi1 = tt.wilson(7, 10)
    lo2, hi2 = tt.wilson(70, 100)
    assert (hi1 - lo1) > (hi2 - lo2)


def test_save_and_load_roundtrip(tmp_path):
    f = tmp_path / "p.jsonl"
    tt.append(f, _pick(id=1))
    tt.append(f, _pick(id=2))
    assert [p["id"] for p in tt.load(f)] == [1, 2]


FULL = {("DET", "Amon-Ra St. Brown"): {"passY": 0.0, "rushY": 0.0, "recY": 92.0, "td": 1},
        ("DET", "Jahmyr Gibbs"): {"passY": 0.0, "rushY": 70.0, "recY": 20.0, "td": 0},
        ("BUF", "James Cook"): {"passY": 0.0, "rushY": 96.0, "recY": 21.0, "td": 1},
        ("CHI", "James Cook"): {"passY": 0.0, "rushY": 5.0, "recY": 0.0, "td": 0}}


def test_actual_for_matches_first_initial_and_last_name_ignoring_punctuation():
    assert tt.actual_for(_pick(player="A. St. Brown", stat="recY"), FULL) == 92.0
    assert tt.actual_for(_pick(player="Amon-Ra St. Brown", stat="recY"), FULL) == 92.0


def test_actual_for_combines_rush_and_rec_and_reads_anytime_td():
    assert tt.actual_for(_pick(player="J. Gibbs", stat="rush+recY"), FULL) == 90.0
    assert tt.actual_for(_pick(player="A. St. Brown", stat="atd", line=0.5), FULL) == 1.0


def test_actual_for_returns_none_when_unsupported_missing_or_ambiguous():
    assert tt.actual_for(_pick(player="A. St. Brown", stat="passTD"), FULL) is None
    assert tt.actual_for(_pick(player="Z. Nobody", stat="recY"), FULL) is None
    assert tt.actual_for(_pick(player="J. Cook", stat="rushY"), FULL) is None      # two Cooks: never guess
    assert tt.actual_for(_pick(player="J. Cook", stat="rushY", game="BUF"), FULL) == 96.0


def test_autograde_grades_only_pending_picks_it_can_resolve():
    ps = [_pick(id=1, player="A. St. Brown", stat="recY", line=80), _pick(id=2, player="Z. Nobody"),
          tt.grade(_pick(id=3, player="A. St. Brown", stat="recY", line=80), 10)]
    out, done = tt.autograde(ps, FULL)
    assert [p["result"] for p in out] == ["win", None, "loss"] and done == [1]


def test_american_to_decimal_converts_plus_and_minus_prices():
    assert tt.american_to_decimal(380) == 4.80
    assert tt.american_to_decimal(-155) == round(1 + 100 / 155, 4)
    assert tt.american_to_decimal(-450) == round(1 + 100 / 450, 4)
    assert tt.american_to_decimal(23750) == 238.5


def test_american_to_decimal_rejects_prices_inside_the_dead_zone():
    import pytest
    for bad in (0, 50, -50, 99, -99):
        with pytest.raises(ValueError):
            tt.american_to_decimal(bad)


def test_add_cli_converts_american_odds_to_decimal(tmp_path):
    f = tmp_path / "p.jsonl"
    tt.main(["--file", str(f), "add", "--date", "2026-12-17", "--player", "A", "--stat", "recY", "--side", "over", "--line", "40.5", "--american", "-155"])
    assert tt.load(f)[0]["odds"] == round(1 + 100 / 155, 4)
