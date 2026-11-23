"""Tests for fetch_wnba_boxscores.py's pure row-grouping logic — no network."""
from fetch_wnba_boxscores import _rows_to_team_games


def _row(game_id, team, opp, **overrides):
    base = {
        "game_id": game_id, "team_display_name": team,
        "field_goals_made": 30, "field_goals_attempted": 77,
        "three_point_field_goals_made": 10, "free_throws_attempted": 15,
        "turnovers": 6, "assists": 25, "total_rebounds": 35,
    }
    base.update(overrides)
    return base


def test_pairs_both_teams_rows_for_the_same_game():
    rows = [_row("g1", "A", "B"), _row("g1", "B", "A", field_goals_made=25)]
    out = _rows_to_team_games(rows)
    assert set(out.keys()) == {"A", "B"}
    assert len(out["A"]) == 1
    assert out["A"][0].fgm == 30
    assert out["A"][0].opp_fgm == 25   # pulled from B's own row


def test_skips_incomplete_game_with_only_one_team_row():
    rows = [_row("g1", "A", "B")]
    out = _rows_to_team_games(rows)
    assert out == {}


def test_accumulates_across_multiple_games_for_the_same_team():
    rows = [
        _row("g1", "A", "B"), _row("g1", "B", "A"),
        _row("g2", "A", "C"), _row("g2", "C", "A"),
    ]
    out = _rows_to_team_games(rows)
    assert len(out["A"]) == 2
