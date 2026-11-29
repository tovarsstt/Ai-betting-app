#!/usr/bin/env python3
"""nfl_fair.py — the NFL probability engine: moneyline, any spread, any total and team totals from the market's number, with real key numbers.

The market's line is the best single estimate of a game (audit 2026-11-29: no model here beats it). What a line does NOT say is how likely every
other outcome is; a smooth bell curve gets that badly wrong (margin 3: 15% real, 5% normal). This fits a discrete distribution:
    P(margin = k)  ∝  normal(k; mu, sigma(total)) * weight(|k|)
with mu solved so the chance of covering the market line equals the market's no-vig price. Same idea for totals. Pre-registered and tested on
2021-2026 after training on 2006-2020 (docs/prereg_nfl_20261129.md).

  python3 scripts/nfl_fair.py fit      --games games.csv          # writes data/nfl_fair_params.json (all seasons up to --last)
  python3 scripts/nfl_fair.py backtest --games games.csv          # the pre-registered train/test run
  python3 scripts/nfl_fair.py game --spread -4.5 --total 36.5     # sportsbook format: home -4.5 means home favoured by 4.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr                              # standard normal CDF, ~20x faster than scipy.stats.norm.cdf

ROOT = Path(__file__).resolve().parent.parent
PARAMS = ROOT / "data" / "nfl_fair_params.json"
GAMES = Path.home() / ".cache" / "nflverse" / "games.csv"
MARGINS = np.arange(-70, 71)
TOTALS = np.arange(0, 121)
MAX_KEY_MARGIN, TOTAL_KEYS = 24, np.arange(17, 76)   # weights are learned for these values; the tails keep the smooth shape
SHRINK = 15.0                                          # pseudo-games pulling each weight toward 1


def american_to_decimal(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def devig_two_way(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Probability of side 1 by the power method (vectorised bisection). NaN prices -> 0.5."""
    q1, q2 = 1 / np.asarray(d1, float), 1 / np.asarray(d2, float)
    lo, hi = np.full(q1.shape, 0.2), np.full(q1.shape, 5.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        over = q1 ** mid + q2 ** mid > 1
        lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
    k = (lo + hi) / 2
    p = q1 ** k / (q1 ** k + q2 ** k)
    return np.where(np.isfinite(p), p, 0.5)


def pmf(grid: np.ndarray, mu: np.ndarray, sigma: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Rows = games, columns = grid values. weights is aligned to grid."""
    mu, sigma = np.atleast_1d(mu).astype(float), np.atleast_1d(sigma).astype(float)
    p = (ndtr((grid[None, :] + 0.5 - mu[:, None]) / sigma[:, None]) - ndtr((grid[None, :] - 0.5 - mu[:, None]) / sigma[:, None])) * weights[None, :]
    return p / p.sum(axis=1, keepdims=True)


def solve_mu(grid: np.ndarray, line: np.ndarray, q_over: np.ndarray, sigma: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """mu such that P(X > line | no push) = q_over."""
    line, q_over = np.atleast_1d(line).astype(float), np.atleast_1d(q_over).astype(float)
    lo, hi = line - 25.0, line + 25.0
    for _ in range(24):
        mid = (lo + hi) / 2
        p = pmf(grid, mid, sigma, weights)
        over = (p * (grid[None, :] > line[:, None])).sum(axis=1)
        under = (p * (grid[None, :] < line[:, None])).sum(axis=1)
        low = over / (over + under) < q_over
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def margin_weights(w_abs: np.ndarray) -> np.ndarray:
    return np.where(np.abs(MARGINS) <= MAX_KEY_MARGIN, w_abs[np.minimum(np.abs(MARGINS), MAX_KEY_MARGIN)], 1.0)


def total_weights(w_tot: np.ndarray) -> np.ndarray:
    out = np.ones(len(TOTALS))
    out[TOTAL_KEYS] = w_tot
    return out


def _fit_side(grid, line, q, observed, base_x, keys_of_grid, n_keys, to_weights, sigma_grid, slope_grid, keys: bool):
    """Alternate between key weights and sigma(total) = s0 + s1 * (base_x)."""
    w = np.ones(n_keys)
    best = (None, sigma_grid[len(sigma_grid) // 2], 0.0)
    obs_key = keys_of_grid(observed)
    for _ in range(3):
        scores = []
        for s0 in sigma_grid:
            for s1 in slope_grid:
                sigma = np.clip(s0 + s1 * base_x, 6.0, 25.0)
                weights = to_weights(w)
                mu = solve_mu(grid, line, q, sigma, weights)
                p = pmf(grid, mu, sigma, weights)
                ll = -np.mean(np.log(np.maximum(p[np.arange(len(observed)), observed - grid[0]], 1e-12)))
                scores.append((ll, s0, s1))
        _, s0, s1 = min(scores)
        best = (None, s0, s1)
        if not keys:
            break
        sigma = np.clip(s0 + s1 * base_x, 6.0, 25.0)
        counts = np.bincount(obs_key[obs_key >= 0], minlength=n_keys).astype(float)
        key_index = keys_of_grid(grid)
        for _ in range(12):                                    # iterative proportional fitting of the key weights
            weights = to_weights(w)
            p = pmf(grid, solve_mu(grid, line, q, sigma, weights), sigma, weights).sum(axis=0)
            expected = np.bincount(key_index[key_index >= 0], weights=p[key_index >= 0], minlength=n_keys)
            w = w * (counts + SHRINK) / (expected + SHRINK)
    return w, float(best[1]), float(best[2])


def prepare(games: pd.DataFrame) -> pd.DataFrame:
    g = games[games.result.notna() & games.spread_line.notna() & games.total_line.notna()].copy()
    g["q_cover"] = devig_two_way(american_to_decimal(g.home_spread_odds), american_to_decimal(g.away_spread_odds))
    g["q_over"] = devig_two_way(american_to_decimal(g.over_odds), american_to_decimal(g.under_odds))
    g["p_ml"] = np.where(g.home_moneyline.notna() & g.away_moneyline.notna(),
                         devig_two_way(american_to_decimal(g.home_moneyline), american_to_decimal(g.away_moneyline)), np.nan)
    g["result"], g["total"] = g.result.astype(int), g.total.astype(int)
    return g


def fit(g: pd.DataFrame, keys: bool = True) -> dict:
    margin_key = lambda x: np.where(np.abs(x) <= MAX_KEY_MARGIN, np.abs(x), -1)
    total_key = lambda x: np.where((x >= TOTAL_KEYS[0]) & (x <= TOTAL_KEYS[-1]), x - TOTAL_KEYS[0], -1)
    wm, s0, s1 = _fit_side(MARGINS, g.spread_line.values, g.q_cover.values, g.result.values, g.total_line.values - 44, margin_key, MAX_KEY_MARGIN + 1,
                           margin_weights, np.arange(12.0, 14.6, 0.25), (0.0, 0.05, 0.1, 0.15), keys)
    wt, t0, t1 = _fit_side(TOTALS, g.total_line.values, g.q_over.values, g.total.values, g.total_line.values - 44, total_key, len(TOTAL_KEYS),
                           total_weights, np.arange(12.5, 15.1, 0.25), (0.0, 0.05, 0.1, 0.15), keys)
    return {"margin_w": wm.round(4).tolist(), "margin_sigma": [s0, s1], "total_w": wt.round(4).tolist(), "total_sigma": [t0, t1],
            "trained_on": [int(g.season.min()), int(g.season.max())], "games": int(len(g)), "keys": keys}


def distributions(params: dict, spread_line, total_line, q_cover=0.5, q_over=0.5) -> tuple[np.ndarray, np.ndarray]:
    """(margin pmf, total pmf), rows per game. spread_line is the home EXPECTED margin (nflverse sign: +3 = home favoured by 3)."""
    spread_line, total_line = np.atleast_1d(spread_line).astype(float), np.atleast_1d(total_line).astype(float)
    q_cover, q_over = np.broadcast_to(q_cover, spread_line.shape), np.broadcast_to(q_over, total_line.shape)
    out = []
    for grid, line, q, key, sig, to_w in ((MARGINS, spread_line, q_cover, "margin_w", "margin_sigma", margin_weights),
                                          (TOTALS, total_line, q_over, "total_w", "total_sigma", total_weights)):
        sigma = np.clip(params[sig][0] + params[sig][1] * (total_line - 44), 6.0, 25.0)
        weights = to_w(np.array(params[key]))
        out.append(pmf(grid, solve_mu(grid, line, q, sigma, weights), sigma, weights))
    return out[0], out[1]


def team_total_pmf(margin_p: np.ndarray, total_p: np.ndarray, home: bool = True) -> np.ndarray:
    """P(team points = n), n = 0..95. The margin distribution is kept exactly; for each margin the total is drawn from the totals that are
    possible with it (same parity, because home+away is a whole number, and at least |margin|)."""
    m, t = np.meshgrid(MARGINS, TOTALS, indexing="ij")
    valid = ((m + t) % 2 == 0) & (t >= np.abs(m))
    conditional = np.where(valid, total_p[None, :], 0.0)
    row = conditional.sum(axis=1, keepdims=True)
    joint = margin_p[:, None] * np.divide(conditional, row, out=np.zeros_like(conditional), where=row > 0)
    pts = ((t + m) // 2) if home else ((t - m) // 2)
    out = np.bincount(np.clip(pts[valid], 0, 95), weights=joint[valid], minlength=96)
    return out / out.sum()


def over_push_under(grid: np.ndarray, p: np.ndarray, line: float) -> tuple[float, float, float]:
    return float(p[grid > line].sum()), float(p[grid == line].sum()), float(p[grid < line].sum())


def price_line(grid: np.ndarray, p: np.ndarray, line: float) -> dict:
    """Win probability of the OVER side of a line, push handled: fair decimal odds when a push refunds the stake."""
    over, push, under = over_push_under(grid, p, line)
    win = over / (over + under)
    return {"over": over, "push": push, "under": under, "p_no_push": win, "fair_over": 1 / win, "fair_under": 1 / (1 - win)}


def game_card(params: dict, home_spread: float, total: float, q_cover: float = 0.5, q_over: float = 0.5, p_ml: float | None = None) -> dict:
    """home_spread in sportsbook format (-4.5 = home favoured). Returns moneyline, an alternate-line ladder for spread and total, and team totals."""
    line = -home_spread
    mp, tp = distributions(params, line, total, q_cover, q_over)
    mp, tp = mp[0], tp[0]
    win, tie, loss = over_push_under(MARGINS, mp, 0)
    model_ml = win / (win + loss)
    ladder = [-10.5, -9.5, -7.5, -7, -6.5, -3.5, -3, -2.5, -1.5, 1.5, 2.5, 3, 3.5, 6.5, 7, 7.5, 9.5, 10.5]
    spreads = {h: price_line(MARGINS, mp, -h) for h in sorted({*ladder, home_spread})}
    totals = {t: price_line(TOTALS, tp, t) for t in sorted({total + d for d in (-7, -6, -4, -3, -1, 0, 1, 3, 4, 6, 7)})}
    teams = {}
    for name, is_home in (("home", True), ("away", False)):
        tt = team_total_pmf(mp, tp, is_home)
        centre = (total - home_spread) / 2 if is_home else (total + home_spread) / 2
        base = np.floor(centre) + 0.5
        teams[name] = {float(base + d): price_line(np.arange(96), tt, base + d) for d in (-7, -3, 0, 3, 7)}
    return {"home_win": model_ml if p_ml is None else (model_ml + p_ml) / 2, "home_win_from_line": model_ml, "home_win_from_ml": p_ml, "tie": tie,
            "spreads": spreads, "totals": totals, "team_totals": teams}


# ── backtest (pre-registered) ─────────────────────────────────────────────────
ALT = (-6, -3.5, -3, -2.5, -1.5, -1, -0.5, 0.5, 1, 1.5, 2.5, 3, 3.5, 6)


def _alt_brier(grid, p, line, observed) -> np.ndarray:
    """Per game: mean Brier over alternate lines around the market line, pushes skipped."""
    scores = np.full((len(line), len(ALT)), np.nan)
    for j, off in enumerate(ALT):
        alt = line + off
        over = (p * (grid[None, :] > alt[:, None])).sum(axis=1)
        under = (p * (grid[None, :] < alt[:, None])).sum(axis=1)
        keep = observed != alt
        scores[keep, j] = (over[keep] / (over[keep] + under[keep]) - (observed[keep] > alt[keep])) ** 2
    return np.nanmean(scores, axis=1)


def app_current_pmfs(train: pd.DataFrame, test: pd.DataFrame, v2: dict) -> tuple[np.ndarray, np.ndarray]:
    """What the app's NFL board does today (line_model_service): margins = bell curve centred on the line with fixed key-number multipliers,
    sd growing with |line|; totals = pool of past (total - line) residuals from the 700 games with the closest total. Its margin settings were
    fitted on seasons that include the test years, which favours it."""
    line = test.spread_line.values.astype(float)
    sd = np.maximum((v2["hetero_c"][0] + v2["hetero_c"][1] * np.abs(line)) * np.sqrt(np.pi / 2), v2["sd_floor"])
    weights = np.ones(len(MARGINS))
    for k, w in v2["key_weights"].items():
        weights[np.abs(MARGINS) == int(k)] *= w
    margins = pmf(MARGINS, line, sd, weights)
    residual, base = (train.total - train.total_line).values, train.total_line.values
    totals = np.zeros((len(test), len(TOTALS)))
    for i, t in enumerate(test.total_line.values):
        near = residual[np.argsort(np.abs(base - t), kind="stable")[:700]]
        values = np.clip(np.round(t + near).astype(int), 0, TOTALS[-1])
        counts = np.bincount(values, minlength=len(TOTALS)).astype(float) + 0.05      # tiny floor so an unseen total is not impossible
        totals[i] = counts / counts.sum()
    return margins, totals


def per_game_losses(params: dict | None, g: pd.DataFrame, pmfs: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    mp, tp = pmfs if pmfs is not None else distributions(params, g.spread_line.values, g.total_line.values, g.q_cover.values, g.q_over.values)
    idx = np.arange(len(g))
    win, loss = mp[:, MARGINS > 0].sum(axis=1), mp[:, MARGINS < 0].sum(axis=1)
    ml = win / (win + loss)
    y = (g.result.values > 0).astype(float)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))
    homes, aways = (g.total + g.result) // 2, (g.total - g.result) // 2
    tt_line_h, tt_line_a = np.floor((g.total_line + g.spread_line) / 2) + 0.5, np.floor((g.total_line - g.spread_line) / 2) + 0.5
    tt = np.zeros(len(g))
    for i in range(len(g)):
        for is_home, line, real in ((True, tt_line_h.iloc[i], homes.iloc[i]), (False, tt_line_a.iloc[i], aways.iloc[i])):
            d = team_total_pmf(mp[i], tp[i], is_home)
            brier = [(price_line(np.arange(96), d, line + off)["p_no_push"] - float(real > line + off)) ** 2 for off in (-7, -3, 0, 3, 7)]
            tt[i] += np.mean(brier) / 2
    m_real, t_real = g.result.values, g.total.values
    out = {"margen exacto (log-loss)": -np.log(np.maximum(mp[idx, m_real - MARGINS[0]], 1e-12)),
           "spreads alternos (Brier)": _alt_brier(MARGINS, mp, g.spread_line.values, m_real),
           "total exacto (log-loss)": -np.log(np.maximum(tp[idx, t_real], 1e-12)),
           "totales alternos (Brier)": _alt_brier(TOTALS, tp, g.total_line.values, t_real),
           "totales por equipo (Brier)": tt}
    keep = m_real != 0
    out["ganador desde la línea (log-loss)"] = np.where(keep, ll(ml), np.nan)
    out["ganador moneyline sin margen (log-loss)"] = np.where(keep, ll(g.p_ml.values), np.nan)
    out["ganador mezcla 50/50 (log-loss)"] = np.where(keep, ll((ml + g.p_ml.values) / 2), np.nan)
    return out


def compare(new: np.ndarray, old: np.ndarray, seed: int = 3) -> str:
    d = old - new                                          # positive = new is better
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = "MEJORA" if lo > 0 else "EMPEORA" if hi < 0 else "igual"
    return f"{np.nanmean(old):.5f} -> {np.nanmean(new):.5f} | mejora {d.mean():+.5f} IC95 [{lo:+.5f}, {hi:+.5f}] {verdict}"


def backtest(games: pd.DataFrame) -> None:
    g = prepare(games)
    train, test = g[g.season.between(2006, 2020)], g[g.season >= 2021]
    new, old = fit(train, keys=True), fit(train, keys=False)
    print(f"entrenado 2006-2020 ({len(train)} juegos) | prueba 2021-{int(test.season.max())} ({len(test)} juegos)")
    w = new["margin_w"]
    print("peso de números clave (1 = curva suave): " + " ".join(f"{k}:{w[k]:.2f}" for k in (0, 1, 2, 3, 4, 6, 7, 10, 14)))
    a, b = per_game_losses(new, test), per_game_losses(old, test)
    print("\nMOTOR NUEVO contra curva normal (menor es mejor)")
    for k in list(a)[:6]:
        print(f"  {k:36s} {compare(a[k], b[k])}")
    v2 = ROOT / "data" / "line_model_nfl_v2.json"
    if v2.exists():
        cur = per_game_losses(None, test, app_current_pmfs(train, test, json.loads(v2.read_text())))
        print("\nMOTOR NUEVO contra EL MÉTODO ACTUAL DE LA APP (el rival que importa; menor es mejor)")
        for k in list(a)[:6]:
            print(f"  {k:36s} {compare(a[k], cur[k])}")

    print("\nGANADOR (moneyline): ¿qué fuente es mejor? (comparado contra 'desde la línea' del motor nuevo)")
    for k in list(a)[6:]:
        print(f"  {k:36s} {compare(a[k], a['ganador desde la línea (log-loss)'])}")
    print("\nPor temporada, spreads alternos y margen exacto:")
    for y in sorted(test.season.unique()):
        m = (test.season == y).values
        print(f"  {y}: alternos {compare(a['spreads alternos (Brier)'][m], b['spreads alternos (Brier)'][m]).split('|')[1].strip()}")


def versus_sim(games: pd.DataFrame, wf_files: list[Path]) -> None:
    """Secondary rival: the play-by-play simulator's walk-forward run (percentile grids margin_q / total_q) against this engine on the same games.
    The engine here is trained only on seasons before 2021, so neither side has seen these games."""
    rows = [json.loads(line) for f in wf_files if f.exists() for line in f.read_text().splitlines() if line.strip()]
    sim = {r["game_id"]: r for r in rows if "margin_q" in r and "total_q" in r}
    g = prepare(games)
    params = fit(g[g.season.between(2006, 2020)])
    s = g[g.game_id.isin(sim)].reset_index(drop=True)
    if not len(s):
        print("no walk-forward sim files with percentile grids")
        return
    eng = per_game_losses(params, s)

    def sim_pmf(key: str, grid: np.ndarray) -> np.ndarray:
        out = np.zeros((len(s), len(grid)))
        for i, gid in enumerate(s.game_id):
            q = np.round(np.asarray(sim[gid][key], float)).astype(int)
            counts = np.bincount(np.clip(q - grid[0], 0, len(grid) - 1), minlength=len(grid)).astype(float) + 0.05
            out[i] = counts / counts.sum()
        return out

    sm = per_game_losses(None, s, (sim_pmf("margin_q", MARGINS), sim_pmf("total_q", TOTALS)))
    y = (s.result > 0).astype(float).values
    p_sim = np.clip(np.array([sim[i]["sim_p_home"] for i in s.game_id]), 1e-6, 1 - 1e-6)
    sim_ml = np.where(s.result != 0, -(y * np.log(p_sim) + (1 - y) * np.log(1 - p_sim)), np.nan)
    print(f"MOTOR NUEVO contra el SIMULADOR, {len(s)} juegos {int(s.season.min())}-{int(s.season.max())} (menor es mejor; 'old' = sim)")
    for k in ("spreads alternos (Brier)", "totales alternos (Brier)", "totales por equipo (Brier)"):
        print(f"  {k:36s} {compare(eng[k], sm[k])}")
    print(f"  {'ganador (log-loss)':36s} {compare(eng['ganador desde la línea (log-loss)'], sim_ml)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "backtest", "vs-sim", "game"])
    ap.add_argument("--games", default=str(GAMES))
    ap.add_argument("--spread", type=float, help="home spread, sportsbook format")
    ap.add_argument("--total", type=float)
    ap.add_argument("--spread-odds", type=float, nargs=2, metavar=("HOME", "AWAY"), help="decimal")
    ap.add_argument("--total-odds", type=float, nargs=2, metavar=("OVER", "UNDER"), help="decimal")
    ap.add_argument("--ml", type=float, nargs=2, metavar=("HOME", "AWAY"), help="decimal")
    a = ap.parse_args()
    if a.cmd == "backtest":
        backtest(pd.read_csv(a.games))
        return
    if a.cmd == "vs-sim":
        versus_sim(pd.read_csv(a.games), [ROOT / "data" / "wf_2024.jsonl", ROOT / "data" / "wf_2025.jsonl"])
        return
    if a.cmd == "fit":
        params = fit(prepare(pd.read_csv(a.games)).query("season >= 2006"))
        PARAMS.write_text(json.dumps(params))
        print(f"saved {PARAMS} | {params['games']} games {params['trained_on']}")
        return
    if a.spread is None or a.total is None:
        raise SystemExit("game needs --spread and --total")
    two = lambda x: float(devig_two_way(x[0], x[1])) if x else None
    c = game_card(json.loads(PARAMS.read_text()), a.spread, a.total, two(a.spread_odds) or 0.5, two(a.total_odds) or 0.5, two(a.ml))
    print(f"local {a.spread:+g} · total {a.total:g}\nLocal gana {c['home_win']:.1%} (visita {1 - c['home_win']:.1%}) | empate {c['tie']:.1%}")
    print("\nSpread del local     gana   empata  cuota justa")
    for h, r in c["spreads"].items():
        print(f"  {h:+6.1f}           {r['over']:6.1%}  {r['push']:6.1%}  {r['fair_over']:.2f}{'  <- línea' if h == a.spread else ''}")
    print("\nTotal                Over   empata  Under   justa O / U")
    for t, r in c["totals"].items():
        print(f"  {t:5.1f}             {r['over']:6.1%}  {r['push']:6.1%}  {r['under']:6.1%}  {r['fair_over']:.2f} / {r['fair_under']:.2f}")
    for side, label in (("home", "Local"), ("away", "Visita")):
        print(f"\nPuntos {label}: " + " | ".join(f"Over {t:g} {r['p_no_push']:.0%}" for t, r in c["team_totals"][side].items()))


if __name__ == "__main__":
    main()
