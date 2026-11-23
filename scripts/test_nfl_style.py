"""Tests for nfl_style.py — pure math on small synthetic play-by-play rows."""
from nfl_style import defense_profile, latest_coach, offense_profile


def _play(play_type="pass", down=1, yardline_100=60, shotgun=0, epa=0.0,
          success=0, yards_gained=5, home_coach=None, away_coach=None,
          home_team=None, away_team=None):
    return dict(play_type=play_type, down=down, yardline_100=yardline_100,
                shotgun=shotgun, epa=epa, success=success, yards_gained=yards_gained,
                home_coach=home_coach, away_coach=away_coach,
                home_team=home_team, away_team=away_team)


def test_offense_profile_none_on_no_scrimmage_plays():
    assert offense_profile([_play(play_type="kickoff"), _play(play_type="punt")]) is None


def test_offense_profile_pass_rush_rate():
    plays = [_play("pass")] * 6 + [_play("run")] * 4
    p = offense_profile(plays)
    assert p["plays"] == 10
    assert p["pass_rate"] == 0.6
    assert p["rush_rate"] == 0.4


def test_offense_profile_epa_and_success_rate():
    plays = [_play("pass", epa=1.0, success=1), _play("run", epa=-1.0, success=0)]
    p = offense_profile(plays)
    assert p["epa_per_play"] == 0.0
    assert p["success_rate"] == 0.5


def test_offense_profile_explosive_rates_are_denominated_by_play_type():
    plays = [
        _play("pass", yards_gained=25),   # explosive pass
        _play("pass", yards_gained=5),    # not
        _play("run", yards_gained=12),    # explosive run
        _play("run", yards_gained=3),     # not
    ]
    p = offense_profile(plays)
    assert p["explosive_pass_rate"] == 0.5   # 1 of 2 passes
    assert p["explosive_rush_rate"] == 0.5   # 1 of 2 runs


def test_offense_profile_third_down_and_red_zone():
    plays = [
        _play("pass", down=3, success=1),
        _play("pass", down=3, success=0),
        _play("run", down=1, yardline_100=15),   # red zone run
        _play("pass", down=1, yardline_100=15),  # red zone pass
    ]
    p = offense_profile(plays)
    assert p["third_down_conv_rate"] == 0.5
    assert p["red_zone_pass_rate"] == 0.5   # 1 of 2 red-zone plays


def test_offense_profile_none_third_down_or_red_zone_when_no_such_plays():
    plays = [_play("pass", down=1, yardline_100=60)]
    p = offense_profile(plays)
    assert p["third_down_conv_rate"] is None
    assert p["red_zone_pass_rate"] is None


def test_defense_profile_none_on_no_scrimmage_plays():
    assert defense_profile([_play(play_type="field_goal")]) is None


def test_defense_profile_measures_what_is_allowed():
    plays = [_play("pass", epa=2.0, success=1), _play("run", epa=0.0, success=0),
             _play("run", epa=0.0, success=0)]
    d = defense_profile(plays)
    assert d["plays"] == 3
    assert d["pass_rate_faced"] == round(1 / 3, 3)
    assert d["epa_allowed_per_play"] == round(2.0 / 3, 4)
    assert d["success_rate_allowed"] == round(1 / 3, 3)


def test_latest_coach_returns_most_recent_non_null():
    plays = [
        _play(home_team="SEA", home_coach="Old Coach"),
        _play(home_team="SEA", home_coach=None),
        _play(home_team="SEA", home_coach="Current Coach"),
    ]
    assert latest_coach("SEA", plays) == "Current Coach"


def test_latest_coach_reads_the_correct_side_per_row():
    # SEA is HOME in week 1 (own coach in home_coach) but AWAY in week 2 (own
    # coach in away_coach, home_coach in that row belongs to the OPPONENT) —
    # the bug this guards against returned the opponent's coach here.
    plays = [
        _play(home_team="SEA", away_team="NE", home_coach="Mike Macdonald", away_coach="Mike Vrabel"),
        _play(home_team="ARI", away_team="SEA", home_coach="Jonathan Gannon", away_coach="Mike Macdonald"),
    ]
    assert latest_coach("SEA", plays) == "Mike Macdonald"
    assert latest_coach("ARI", plays) == "Jonathan Gannon"
    assert latest_coach("NE", plays) == "Mike Vrabel"


def test_latest_coach_none_when_never_present():
    assert latest_coach("SEA", [_play(home_team="SEA", home_coach=None)]) is None
