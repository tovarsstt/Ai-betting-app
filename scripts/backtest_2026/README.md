# Walk-forward 2026 NFL backtest (no look-ahead)

Every 2026 regular-season game (weeks 1-9, 136 games) re-simulated with the drive sim refit on 2023-25 + only the 2026 weeks BEFORE that game
(`build.py`, `assemble_params(max_week={2026: w-1})`). Starting QBs come from the game's play-by-play (known at kickoff); no injuries/lineup layer
(no historical depth data). Lines (closing spread/total from nflverse) are used only to score.

Run (writes to /tmp/wf26): `python3 build.py` -> `python3 sim.py` -> `python3 eval_games.py` -> `python3 props_eval.py` -> `python3 elo.py` -> `python3 user_legs.py`
TimesFM test: `~/.venvs/timesfm1/bin/python timesfm_v1_props.py` (Python 3.11 + torch 2.2.2; TimesFM 2.5 returns NaN with torch 2.2 on Intel Macs).

Results 2026-11-13: data/backtest_2026_games_eval.json; summary in docs/backtest_2026_20261113.md.
