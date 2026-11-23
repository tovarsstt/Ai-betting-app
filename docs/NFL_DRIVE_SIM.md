# NFL drive-by-drive / play-by-play simulator (`scripts/nfl_drive_sim.py`)

**Never reads a betting line.** Everything is learned from nflverse play-by-play (2023-2026 regular seasons, free, `/tmp/kg/nflverse/pbp_YYYY.csv.gz`).

## What it models
Kickoff -> drives -> every snap (down, distance, field position, score, clock) -> punts, FGs, 4th-down go/no-go, penalties, turnovers, safeties,
XPs, two-minute behaviour, end-of-half FGs, victory formation, halftime, overtime.
* situational baselines: HistGradientBoosting (pass call, sack, scramble, INT, completion, rush fumble, penalties, 4th-down choice, TD probability by field position)
* team + QB effects: ridge on top of the baselines (offence, defence, individual QB, "low-sample QB", home field), recency weights 2026 1.6 > 2025 1.0 > 2024 .6 > 2023 .35
* parameter uncertainty: 24 game-bootstrap refits, each drives its own batch of simulated games
* yardage: empirical pools by down/distance/field zone; goal-line plays are modelled as P(TD) + non-TD yardage (TD plays are censored at the goal line in the data)
* a single league-level calibration constant `kappa_td = 1.08` (TD-probability multiplier) so the neutral simulation matches the league's points per team

## Validation (all numbers measured, nothing assumed)
* Neutral teams vs 2025-26 actual (per team-game): points 22.7 vs 22.8, TDs 2.51 vs 2.56, FGA 2.02 vs 2.03, 3rd-down conv 39.9% vs 40.3%, INT .68 vs .70, fumbles lost .42 vs .41,
  sacks 2.45 vs 2.33, drives 10.9 vs 10.75; rush yds 120 vs 117, pass yds 238 vs 227 (+5%); OT 7.4% vs 5.1% and total-points sd 12.9 vs 14.0 (neutral teams have no strength spread).
* Out of sample: parameters fit on 2023-24 only, all 272 games of 2025 simulated with their real starting QBs: margin MAE 10.57 (naive home+2: 11.05), RMSE 13.54 (14.15), corr .295;
  home-win Brier .2347 (coin .2500), logloss .6641 (.6931), accuracy 59.6%; calibration by bin: .290->.300, .448->.458, .567->.555, .710->.733. Total points MAE 10.84 (league-mean 10.98), mean total 44.99 vs 46.03 actual (-1.0).
* For reference only (not used by the model): closing-market margin MAE was 9.88 / total MAE 10.53 on the same games, i.e. the model is useful but not better than the market.

## Known limits
no explicit timeouts (two-minute pools carry average behaviour), no onside kicks or 2-point tries, no in-game injuries, penalties are league-average (no team effect),
TD probability has no team effect (only yardage does), early-season team effects rest on <=4 games and are shrunk hard, player-level absences other than the QB
cannot be measured from play-by-play (see the DAL-TB report for how they are handled).

## Use
```
python3 scripts/nfl_drive_sim.py build                       # refit from pbp files (about a minute)
python3 scripts/nfl_drive_sim.py game DAL TB --qb-home 00-0033077 --qb-away 00-0041251 --n 20000
```
QB ids are nflverse gsis ids (an unknown id is treated as a low-sample QB).

## 2026-10-08 TB @ DAL (Thursday night), baseline run (30,000 games, 24 parameter sets)
DAL 69.5% / TB 29.3% / tied after OT 1.3%; mean score 25.8-18.8, median 26-18; total 44.6 (p5-p95 25-67); margin sd 13.4; OT in 5.9% of games.
Across the 24 parameter sets P(DAL) ranges 55%-76% (median 71%). Recent-form weighting (2026 x3): 67.1%. Same game with Baker Mayfield instead of Jalon Daniels: 52.9% (24.2-23.2).
Neutral teams + home field only: 52.6%. Full drive-by-drive/play-by-play of one representative game: `docs/DAL_TB_sim_playbyplay.md`.
Sensitivity to absences that play-by-play cannot measure: TB pass defence worse by (+0.10 logit completion, +0.5 yd/completion): DAL +4.8 pts; DAL offensive line worse by (+0.20 logit sack, -0.3 yd/rush): DAL -6.5 pts;
DAL defence worse again by the same pass-defence shift: DAL -6.8 pts.

## App integration

The simulator is served by the Python engine (`scripts/nfl_sim_service.py`, mounted in `scripts/engine_router.py` under `/engine`) and proxied by the Node bridge. It never reads betting lines or odds and calls no paid API; only free ESPN endpoints (scoreboard, event summary injuries, team depth charts) are used for context, cached 30 min. Results are cached 10 min.

| Layer | Endpoint |
|---|---|
| Python (8001) | `GET /engine/nfl-sim/health`, `POST /engine/nfl-sim`, `GET /engine/nfl-sim/slate?n_per_game=600` |
| Bridge (3001) | `POST /api/nfl-sim`, `GET /api/nfl-sim/slate` (rate limited, 90 s timeout, 502 on upstream error) |
| `/predict` | with `sport:"NFL"` and `include_context:true` the response gains a compact `drive_sim` field (20 s budget, never breaks the call; absent when `include_context` is false) |

Request (`n` is clamped to 200..20000, default 2400; `qb_*` accept a display name or an nflverse gsis id; `neutral` defaults to the ESPN neutral-site flag):

```json
{"home": "Dallas Cowboys", "away": "Tampa Bay Buccaneers", "qb_home": null, "qb_away": "Jayden Daniels", "n": 1200, "neutral": null}
```

Team names accept full names, nicknames, cities and abbreviations (nflverse codes plus ESPN LAR/WSH/JAC). `Los Angeles` and `New York` are ambiguous and return an error. Rams are `LA`, Washington is `WAS`.

Response (abridged): `status`, `home`, `away`, `p_home_win`, `p_away_win`, `p_tie`, `ot_rate`, `p_home_win_spread` (min/p10/median/p90/max/sd across the 24 parameter sets),
`score.{home,away}` (mean/median/p10/p90), `margin_home_minus_away` and `total` (mean, sd, p5..p95), `margin_buckets`, `top_scores` (8 exact scores), `box_stats.{home,away}`
(plays, pass/rush, sacks, turnovers, penalties, TDs, FG, punts, third-down %, red-zone TD %, time of possession), `drive_outcomes`, `points_by_quarter`,
`qbs.{home,away}` (id, name, dropbacks, `low_sample`, `source` = request_override / espn_depth_chart / roster_fallback_unverified, optional `warning`),
`injuries` (ESPN items plus a note: QB absences are modelled, other absences are not individually measurable and get no invented effect), `context` (ESPN availability, kickoff, indoor, notes),
`method` (nflverse pbp 2023-2026, out of sample on 2025: margin MAE 10.57 vs 11.05 naive, Brier 0.2347 vs 0.2500 coin, no betting lines) and `reliability_notes`.

Starting QB: request override, else the highest-ranked ESPN depth-chart QB who is not Out/IR/Doubtful (matched to a gsis id by last name + first initial, preferring the player whose 2026 team matches); unknown QB = low-sample prior with a warning; with ESPN down the most-experienced QB on the model roster is used and flagged `roster_fallback_unverified`. If the matchup is not on the current ESPN week, the sim still runs with `neutral=false` and `context.notes` says why context is missing.

```
curl -s localhost:3001/api/nfl-sim -H 'content-type: application/json' -d '{"home":"Dallas Cowboys","away":"Tampa Bay Buccaneers","n":1200}'
curl -s localhost:8001/engine/nfl-sim/health
curl -s 'localhost:8001/engine/nfl-sim/slate?n_per_game=600'
```

Speed: about 2.5 ms per game plus ~0.2 s per parameter set to build the simulator, so n=1200 takes ~9 s and n=2400 ~12 s on the first (uncached) call.
