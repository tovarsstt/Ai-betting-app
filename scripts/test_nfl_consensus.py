"""Tests for nfl_consensus.py — real math wiring, small synthetic inputs."""
from nfl_consensus import build_consensus, style_mismatches

_HOME_STYLE = {"offense": {"pass_rate": 0.6, "third_down_conv_rate": 0.55},
               "defense": {"epa_allowed_per_play": -0.1}}
_AWAY_STYLE = {"offense": {"pass_rate": 0.4, "third_down_conv_rate": 0.3},
               "defense": {"epa_allowed_per_play": 0.1}}


def test_style_mismatches_flags_pass_heavy_vs_leaky_defense():
    notes = style_mismatches(_HOME_STYLE, _AWAY_STYLE, "Home", "Away")
    assert any("Home throws often" in n for n in notes)
    assert any("60%" in n for n in notes)


def test_style_mismatches_empty_when_nothing_notable():
    flat = {"offense": {"pass_rate": 0.5, "third_down_conv_rate": 0.4}, "defense": {"epa_allowed_per_play": 0.0}}
    assert style_mismatches(flat, flat, "A", "B") == []


def test_build_consensus_without_discrete_data_still_returns_a_verdict():
    r = build_consensus("Home", "Away",
                         {"ppg": 27, "pag": 18}, {"ppg": 20, "pag": 24},
                         _HOME_STYLE, _AWAY_STYLE, seed=1)
    assert r["consensus_winner"] == "Home"
    assert r["discrete_model"] is None
    assert r["consensus_confidence"] == "MODERATE (discrete engine unavailable)"


def test_build_consensus_with_discrete_data_reports_agreement():
    home_events = {"offense": {"td_per_game": 3.5, "fg_per_game": 1.5, "xp_pct": 1.0,
                                "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0},
                   "defense": {"td_allowed_per_game": 1.5, "fg_allowed_per_game": 1.0}}
    away_events = {"offense": {"td_per_game": 1.5, "fg_per_game": 1.0, "xp_pct": 1.0,
                                "two_pt_attempt_rate": 0.0, "two_pt_pct": 0.0},
                   "defense": {"td_allowed_per_game": 3.5, "fg_allowed_per_game": 1.5}}
    r = build_consensus("Home", "Away",
                         {"ppg": 27, "pag": 18}, {"ppg": 20, "pag": 24},
                         _HOME_STYLE, _AWAY_STYLE, home_events, away_events, seed=1)
    assert r["discrete_model"] is not None
    assert r["models_agree_on_winner"] is True
    assert r["consensus_confidence"] == "HIGH"


def test_build_consensus_shrinks_a_hot_small_sample_toward_league_average():
    # Home looks like a juggernaut on 1 real game; league_avg pulls it back
    # toward parity, so the home win prob should be meaningfully lower than
    # the unshrunk call on the identical raw inputs.
    home_ratings = {"ppg": 45.0, "pag": 10.0, "season_games": 1}
    away_ratings = {"ppg": 22.0, "pag": 22.0, "season_games": 20}
    league_avg = {"ppg": 22.0, "pag": 22.0, "td_per_game": 2.5, "fg_per_game": 1.5,
                  "td_allowed_per_game": 2.5, "fg_allowed_per_game": 1.5}

    unshrunk = build_consensus("Home", "Away", home_ratings, away_ratings, _HOME_STYLE, _AWAY_STYLE, seed=1)
    shrunk = build_consensus("Home", "Away", home_ratings, away_ratings, _HOME_STYLE, _AWAY_STYLE,
                              seed=1, league_avg=league_avg, prior_games=8.0)
    assert shrunk["continuous_model"]["win_prob"]["home"] < unshrunk["continuous_model"]["win_prob"]["home"]


def test_build_consensus_surfaces_relevant_injuries_only():
    injuries = {"home": [{"name": "Star Player", "status": "OUT"}], "away": []}
    r = build_consensus("Home", "Away",
                         {"ppg": 27, "pag": 18}, {"ppg": 20, "pag": 24},
                         _HOME_STYLE, _AWAY_STYLE, injuries=injuries, seed=1)
    assert "home" in r["injuries"]
    assert "away" not in r["injuries"]   # empty list -> not worth surfacing
