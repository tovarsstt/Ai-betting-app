#!/usr/bin/env python3
"""live_elo.py — the pregame Elo/market-aware margin blend, adapted to LIVE re-sims (2026-11-22).

Why: nfl_slate_box applies nfl_elo.apply() (sim margin + Elo -> blended target margin) to every PREGAME sim, but nfl_gameday.live() re-simulates from the
real score/clock with the bare drive sim. On 2026-11-22 that made the same game jump with no football reason (DEN -6.5: 78.6% pregame -> 62.5% live at 0-0;
JAX -6.5: 52.6% -> 41.7% after one field goal) because the bare sim's margins are ~0.4-0.5x the market's. This module keeps the live number comparable.

Method (all in margin space, home - away):
  frac_left  = gsec / 3600                           (real clock from nfl_live: gsec = game seconds remaining)
  sim_equiv  = (mean sim final margin - current margin) / frac_left     what the bare sim says a FULL game would look like from this matchup
  target     = current margin + frac_left * blend_target(sim_equiv, elo_margin)
  X          = tilt_margin(X, target)                 exponential re-weight of the simulated games, every stat column stays consistent
Late in the game the correction vanishes on its own (frac_left -> 0), and the tilt is skipped under MIN_FRAC because sim_equiv blows up.
Same gate as the pregame layer: only active once the season has >= nfl_elo.MIN_WEEKS weeks of results.

  python3 scripts/live_elo.py AWAY@HOME --cur-margin 3 --gsec 2700 [--sim data/sim_runs/live_AWAY@HOME.npy] [--neutral]
Wired into `python3 scripts/nfl_gameday.py live AWAY@HOME --elo` (opt-in; bare sim stays the default and is always saved untouched; the Elo-adjusted draws go to live_AWAY@HOME_elo.npy).
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nfl_elo as NE

MIN_FRAC = 0.03      # < ~2 game minutes left: nothing to correct, and the division would amplify noise
CAP = 20.0           # clip the extrapolated full-game margin (points)


def live_tilt(X: np.ndarray, home: str, away: str, cur_margin: float, gsec: float, neutral: bool = False,
              R: dict | None = None, weeks: int | None = None, sim_pre: float | None = None) -> tuple[np.ndarray, dict]:
    """X columns 0/1 = FINAL home/away points of each simulated continuation. Returns (X, info); no-op when inactive.

    sim_pre (recommended) = the SAME sim's pregame mean margin (home - away) for this matchup/lineup. The correction the pregame layer would make,
        delta = blend_target(sim_pre, elo) - sim_pre, is applied to the REMAINING game only: target = mean live margin + frac_left * delta.
        Everything situational in the live sim (ball, field position, clock) is kept untouched.
    sim_pre=None (legacy): sim_pre is guessed as (mean remaining margin)/frac_left clipped to +-CAP. That is only sound early: late in the game the
        situation (a possession is worth ~2-3 pts of a ~0.1 fraction) is blown up x10, clipped, and then shrunk by the blend slope -> it erases real situation value.
    Data check (388 walk-forward games 2024-25, final margin from the score at 3600/2700/1800/900/300 s left; scratch script): MAE of cur + frac*sim_pre vs cur + frac*blend:
        gsec 3600: 10.57 -> 10.18 | 2700: 9.70 -> 9.25 | 1800: 7.69 -> 7.57 | 900: 5.82 -> 5.89 | 300: 3.38 -> 3.46 (market 9.64/8.96/7.25/5.79/3.45).
        The blend helps in the first half and is neutral after (blend weights were fitted on these games: in-sample); the market is still better than both.
    """
    frac = float(np.clip(gsec / 3600.0, 0.0, 1.0))
    if R is None or weeks is None:
        R, _, weeks = NE.ratings()
    info = {"weeks_played": weeks, "frac_left": round(frac, 3), "active": bool(weeks >= NE.MIN_WEEKS and frac >= MIN_FRAC)}
    if not info["active"]:
        return X, info
    M = X[:, 0] - X[:, 1]
    elo = NE.expected_margin(R, home, away, neutral)
    if sim_pre is not None:
        full = NE.blend_target(float(sim_pre), elo)
        target = float(M.mean() + frac * (full - float(sim_pre)))
        info.update({"method": "sim_pre", "elo_margin": round(elo, 2), "sim_pre_margin": round(float(sim_pre), 2), "blended_pregame_margin": round(full, 2),
                     "sim_final_margin": round(float(M.mean()), 2), "target_final_margin": round(target, 2)})
        return NE.tilt_margin(X, target), info
    sim_rem = float(M.mean() - cur_margin)
    sim_equiv = float(np.clip(sim_rem / frac, -CAP, CAP))
    full = NE.blend_target(sim_equiv, elo)
    target = float(cur_margin + frac * full)
    info.update({"method": "legacy", "elo_margin": round(elo, 2), "sim_equiv_pregame_margin": round(sim_equiv, 2), "blended_pregame_margin": round(full, 2),
                 "sim_final_margin": round(float(M.mean()), 2), "target_final_margin": round(target, 2)})
    return NE.tilt_margin(X, target), info


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game"); ap.add_argument("--cur-margin", type=float, required=True, help="home - away right now")
    ap.add_argument("--gsec", type=float, required=True, help="game seconds remaining (3600 = kickoff)")
    ap.add_argument("--sim", default=None); ap.add_argument("--neutral", action="store_true")
    ap.add_argument("--sim-pre", type=float, default=None, help="the sim's pregame mean margin (home - away); without it the legacy extrapolation is used")
    a = ap.parse_args()
    away, home = a.game.split("@")
    X = np.load(a.sim or ROOT_SIM / f"live_{a.game}.npy").astype(np.float64)
    Y, info = live_tilt(X, home, away, a.cur_margin, a.gsec, a.neutral, sim_pre=a.sim_pre)
    p = lambda Z: float(((Z[:, 0] - Z[:, 1]) > 0).mean())
    print(info); print(f"P({home} gana): bare sim {p(X):.1%} -> with Elo layer {p(Y):.1%}")


ROOT_SIM = Path(__file__).resolve().parent.parent / "data" / "sim_runs"

if __name__ == "__main__":
    _main()
