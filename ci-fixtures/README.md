# ci-fixtures

Static snapshots of two files that `.gitignore` keeps out of `data/` (the nightly jobs rewrite them; they are never committed there):

- `nfl_drive_sim_params.pkl` — drive-sim parameters (`python scripts/nfl_drive_sim.py build`)
- `nfl_player_logs.parquet` — NFL player game logs (`scripts/build_nfl_player_logs.py`)

`.github/workflows/tests.yml` copies them into `data/` so the 7 tests that need them (`test_line_model.py`, `test_nfl_gameday_live.py`) run in CI.
They are a snapshot, not live data: refresh them (copy the fresh files here) if the sim's parameter schema changes and those tests start failing.
