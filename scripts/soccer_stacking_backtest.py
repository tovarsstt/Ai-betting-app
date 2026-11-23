#!/usr/bin/env python3
"""
soccer_stacking_backtest.py — walk-forward proof that the stacked ensemble
(soccer_stacking.py) actually beats the existing Poisson-only baseline
(soccer_backtest.py), not just a plausible-looking blend.

Same honesty rules as soccer_backtest.py:
  - monthly refits, future games never seen by the ratings fit
  - the meta-model is ALSO refit walk-forward: for month M it is trained only
    on graded rows from months < M (expanding window), then frozen to price
    every game in M — it can never see the outcomes it's being graded on
  - below MIN_TRAIN_ROWS or a degenerate class split, fit_meta() returns None
    and predict_blended() falls back to Poisson-only for that month

Verdict gate: stacked_beats_poisson uses the same one-sided-95% test as
soccer_backtest.save_skill (a raw accuracy gap can be noise) — only a
statistically real edge earns "wire this in".

CLI:  python3 scripts/soccer_stacking_backtest.py [--from 2025-11-01]
Pure local compute over data/soccer/club_results.csv — no network, no odds.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import club_form as cf
import fit_club_ratings as fcr
import soccer_backtest as sb
from soccer_stacking import build_features, fit_meta, predict_blended, rest_days_before, to_vector

DEFAULT_FROM = sb.DEFAULT_FROM
OUT = Path(__file__).parent.parent / "data" / "soccer" / "stacking_skill.json"


def _outcome_idx(g: dict) -> int:
    hs, as_ = int(g["home_score"]), int(g["away_score"])
    return 0 if hs > as_ else (1 if hs == as_ else 2)


def _pool_league_name(league_name: str) -> str:
    # UEFA cup games cross leagues — same pooled-Europe fit soccer_backtest uses.
    return "Europe" if league_name in ("Champions League", "Europa League") else league_name


def beats_poisson(stacked_acc: float, poisson_acc: float, n: int) -> bool:
    """One-sided 95% test (z=1.64): is the stacked edge over Poisson-only bigger
    than one standard error of noise? Mirrors soccer_backtest.save_skill's
    beats_baseline — a small raw gap on a few hundred games proves nothing."""
    if not n:
        return False
    se = math.sqrt(max(stacked_acc * (1 - stacked_acc), 1e-9) / n)
    return (stacked_acc - poisson_acc) > 1.64 * se


def stack_backtest(start_from: str = DEFAULT_FROM, algorithm: str = "logistic") -> dict:
    games = sb.load_games()
    form_rows = cf.load_results()
    months = sb.month_starts(games, start_from)

    # One meta-model PER LEAGUE, not pooled: each league's Poisson mu/home-adv
    # is fit independently (fit_club_ratings.py), so "0.6 home prob" isn't on
    # the same scale across leagues — a single pooled blend can't weight them
    # consistently. Keyed by the pooled league name (Europe absorbs UCL/UEL).
    train_rows: dict[str, list[tuple[list[float], int]]] = {}
    overall = {
        "n": 0, "poisson_hits": 0, "stacked_hits": 0,
        "poisson_rps": 0.0, "stacked_rps": 0.0, "stacked_used": 0,
    }
    per_month: list[dict] = []

    for mstart in months:
        as_of = date.fromisoformat(mstart)
        ratings = fcr.build(as_of=as_of)["leagues"]
        # frozen BEFORE this month's games are seen, one fit per league
        meta_models = {lg: fit_meta(rows, algorithm=algorithm) for lg, rows in train_rows.items()}
        month = mstart[:7]
        m_stat = {"month": month, "n": 0, "poisson_hits": 0, "stacked_hits": 0,
                   "leagues_with_meta": sum(1 for m in meta_models.values() if m is not None)}

        month_games = [g for g in games if g["date"][:7] == month and g["date"] >= start_from]
        for g in month_games:
            pool = _pool_league_name(g["league"])
            league = ratings.get(pool)
            if not league:
                continue
            home, away = g["home_team"], g["away_team"]
            home_form = cf.team_form(home, as_of=mstart, rows=form_rows)
            away_form = cf.team_form(away, as_of=mstart, rows=form_rows)
            home_rest = rest_days_before(home, g["date"], form_rows)
            away_rest = rest_days_before(away, g["date"], form_rows)
            features = build_features(league, home, away, home_form, away_form, home_rest, away_rest)
            if features is None:
                continue

            outcome = _outcome_idx(g)
            poisson_pick = max(range(3), key=lambda i: features.poisson[i])
            meta_model = meta_models.get(pool)
            blended = predict_blended(meta_model, features)
            stacked_pick = max(range(3), key=lambda i: blended[i])

            for acc in (overall, m_stat):
                acc["n"] += 1
                acc["poisson_hits"] += poisson_pick == outcome
                acc["stacked_hits"] += stacked_pick == outcome
            overall["poisson_rps"] += sb.rps(features.poisson, outcome)
            overall["stacked_rps"] += sb.rps(blended, outcome)
            if meta_model is not None:
                overall["stacked_used"] += 1

            vec = to_vector(features)
            if vec is not None:
                train_rows.setdefault(pool, []).append((vec, outcome))   # feeds NEXT month's fit only

        per_month.append(m_stat)

    if overall["n"] == 0:
        return {"error": "NO_GAMES", "note": f"nothing after {start_from}"}

    poisson_acc = overall["poisson_hits"] / overall["n"]
    stacked_acc = overall["stacked_hits"] / overall["n"]
    return {
        "window_from": start_from,
        "algorithm": algorithm,
        "n_games": overall["n"],
        "stacked_used_pct": round(overall["stacked_used"] / overall["n"], 4),
        "poisson_only": {
            "accuracy": round(poisson_acc, 4),
            "rps": round(overall["poisson_rps"] / overall["n"], 4),
        },
        "stacked": {
            "accuracy": round(stacked_acc, 4),
            "rps": round(overall["stacked_rps"] / overall["n"], 4),
        },
        "stacked_beats_poisson": beats_poisson(stacked_acc, poisson_acc, overall["n"]),
        "per_month": per_month,
        "notes": [
            "walk-forward: monthly refits, meta-model trained only on prior months",
            "verdict gate: one-sided 95% test vs Poisson-only, same standard as soccer_backtest.save_skill",
        ],
    }


def save_skill(result: dict, path: Path = OUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    frm = DEFAULT_FROM
    if "--from" in sys.argv:
        frm = sys.argv[sys.argv.index("--from") + 1]
    algo = "logistic"
    if "--algorithm" in sys.argv:
        algo = sys.argv[sys.argv.index("--algorithm") + 1]
    res = stack_backtest(frm, algorithm=algo)
    print(json.dumps({k: v for k, v in res.items() if k != "per_month"}, indent=1))
    if "error" not in res:
        save_skill(res)
        verdict = "BEATS Poisson-only — safe to wire in" if res["stacked_beats_poisson"] \
            else "does NOT beat Poisson-only — do not wire in yet"
        print(f"\nverdict: {verdict}", file=sys.stderr)
        print(f"wrote {OUT}", file=sys.stderr)
