import datetime as dt
from pathlib import Path

import bootstrap_local as B


def test_nfl_season_rolls_over_in_august():
    assert B.nfl_season(dt.date(2026, 12, 12)) == 2026
    assert B.nfl_season(dt.date(2027, 3, 1)) == 2026
    assert B.nfl_season(dt.date(2027, 8, 1)) == 2027


def test_expected_files_cover_pbp_years_and_generated_data(tmp_path):
    exp = B.expected_files(tmp_path / "home", tmp_path / "repo", dt.date(2026, 12, 12))
    names = set(exp)
    assert {"nflverse/games.csv", "nflverse/players.csv", "nflverse/pbp_2015.csv.gz", "nflverse/pbp_2026.csv.gz"} <= names
    assert "nflverse/pbp_2027.csv.gz" not in names
    assert {"data/nfl_drive_sim_params.pkl", "data/nfl_player_logs.parquet", "data/nba_live_history.jsonl"} <= names


def test_missing_files_lists_only_absent(tmp_path):
    home, repo = tmp_path / "home", tmp_path / "repo"
    exp = B.expected_files(home, repo, dt.date(2026, 12, 12))
    present = exp["nflverse/games.csv"]
    present.parent.mkdir(parents=True)
    present.write_text("x")
    miss = B.missing_files(exp)
    assert "nflverse/games.csv" not in miss and "nflverse/players.csv" in miss


def test_download_url_for_pbp_year():
    assert B.PBP_URL.format(y=2024).endswith("play_by_play_2024.csv.gz")
