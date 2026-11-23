#!/usr/bin/env python3
"""
line_regression.py — walk-forward regression engine for every line-based sport (NFL focus, CFB, NBA, NHL, MLB, WNBA).

Data: data/<sport>_history.jsonl from fetch_cfb_history.py (ESPN scoreboard + core odds: results, closing spread/total).

Layers
  1. RATINGS  recency-weighted ridge on margins (home - away + hfa) and on points (offence / defence -> model total).
              Minor programs (CFB's FCS opponents) get an un-penalised shift instead of being shrunk to FBS-average.
  2. STACK    market is the strongest predictor, so the model is stacked ON TOP of it:
                  margin + spread = a + b.[gap, rest, short-week, early-season, neutral, ranked, big-fav] + e
              fitted on earlier seasons only. Same for totals.
  3. SHAPE    residual distribution is empirical (fat tails, key numbers, scale grows with |spread|): cover / win / over
              probabilities come from games with a CLOSE spread/total, never a normal curve.
  4. GATE     an edge only counts if the walk-forward ATS record of that signal beat the break-even rate; else PASS.

CLI: python3 scripts/line_regression.py backtest nfl      walk-forward report (+ ATS sim of the stacked signal)
     python3 scripts/line_regression.py fit nfl           writes data/line_model_<sport>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"

POOL_N = {"cfb": 2000}      # CFB: la distribucion del residuo cambio desde 2024 (favoritos grandes: sd 14.0 vs 15.9, P(res>-7) .73 vs .64); el pool usa solo ~2 temporadas recientes (Brier .23304 vs .23373)

CFG = {   # tau_days: recency scale, lam: ridge, minor: CFB FCS handling, big: |spread| that counts as a blowout line, step: refit days
    "nfl": dict(tau=400.0, lam=8.0, minor=0, big=10.0, step=7),
    "cfb": dict(tau=330.0, lam=6.0, minor=4, big=21.0, step=7),
    "nba": dict(tau=250.0, lam=10.0, minor=0, big=10.0, step=7),
    "wnba": dict(tau=250.0, lam=10.0, minor=0, big=10.0, step=7),
    "nhl": dict(tau=300.0, lam=20.0, minor=0, big=1.5, step=7),
    "mlb": dict(tau=250.0, lam=30.0, minor=0, big=1.5, step=7),
}


def load(sport: str) -> pd.DataFrame:
    d = pd.read_json(DATA / f"{sport}_history.jsonl", lines=True, dtype={"home_id": str, "away_id": str, "id": str})
    d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_localize(None)
    d = d.dropna(subset=["hs", "as"]).copy()
    d["margin"] = d["hs"] - d["as"]
    d["total"] = d["hs"] + d["as"]
    cl = d["home_spread_close"] if "home_spread_close" in d else pd.Series(np.nan, index=d.index)
    d["spread"] = cl.where(cl.notna(), d.get("spread_cur"))          # home perspective, negative = home favoured
    d["ou"] = d.get("total_cur")
    d["dow"] = d["date"].dt.dayofweek
    d = d.sort_values("date").reset_index(drop=True)
    # rest days (days since the team's previous game, capped) — computed from the schedule itself, no lookahead
    last: dict[str, pd.Timestamp] = {}
    rh, ra = [], []
    for r in d.itertuples():
        rh.append(min((r.date - last[r.home_id]).days, 14) if r.home_id in last else 7)
        ra.append(min((r.date - last[r.away_id]).days, 14) if r.away_id in last else 7)
        last[r.home_id] = last[r.away_id] = r.date
    d["rest_h"], d["rest_a"] = rh, ra
    return d


# ---------------------------------------------------------------- ratings
def fit_ratings(train: pd.DataFrame, asof: pd.Timestamp, cfg: dict) -> dict:
    if len(train) < 60:
        return {}
    tau, lam = cfg["tau"], cfg["lam"]
    age = (asof - train["date"]).dt.days.to_numpy(float)
    w = np.exp(-age / tau)
    ids = sorted(set(train["home_id"]) | set(train["away_id"]))
    idx = {t: i for i, t in enumerate(ids)}
    m, n = len(ids), len(train)
    h = train["home_id"].map(idx).to_numpy()
    a = train["away_id"].map(idx).to_numpy()
    recent = train[age <= 400]
    cnt = pd.concat([recent["home_id"], recent["away_id"]]).value_counts()
    minor = np.array([1.0 if cnt.get(t, 0) < cfg["minor"] else 0.0 for t in ids])
    neu = train["neutral"].to_numpy(bool) if "neutral" in train else np.zeros(n, bool)
    hfa = (~neu).astype(float)
    A = np.zeros((n, m + 2))
    A[np.arange(n), h] += 1.0
    A[np.arange(n), a] -= 1.0
    A[:, m] = hfa
    A[:, m + 1] = minor[h] - minor[a]
    pen = np.r_[np.full(m, lam), 1e-6, 1e-6]
    beta = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag(pen), A.T @ (train["margin"].to_numpy(float) * w))
    # points: home = c + hfa_p + off_h - def_a ; away = c + off_a - def_h
    P = np.zeros((2 * n, 2 * m + 2))
    P[np.arange(n), h] = 1.0
    P[np.arange(n), m + a] = -1.0
    P[n + np.arange(n), a] = 1.0
    P[n + np.arange(n), m + h] = -1.0
    P[:n, 2 * m] = hfa
    P[:, 2 * m + 1] = 1.0
    yp = np.r_[train["hs"].to_numpy(float), train["as"].to_numpy(float)]
    wp = np.r_[w, w]
    bp = np.linalg.solve(P.T @ (P * wp[:, None]) + np.diag(np.r_[np.full(2 * m, lam * 1.4), 1e-6, 1e-6]), P.T @ (yp * wp))
    return {"r": dict(zip(ids, map(float, beta[:m]))), "hfa": float(beta[m]), "minor_shift": float(beta[m + 1]), "minor": dict(zip(ids, map(float, minor))),
            "off": dict(zip(ids, map(float, bp[:m]))), "dfn": dict(zip(ids, map(float, bp[m:2 * m]))), "hfa_p": float(bp[2 * m]), "c": float(bp[2 * m + 1]),
            "asof": str(asof.date()), "n_games": int(n)}


def pred_margin(F: dict, home: str, away: str, neutral: bool) -> float:
    ms = F["minor_shift"]
    rh, ra = F["r"].get(home), F["r"].get(away)
    mh, ma = F["minor"].get(home, 1.0 if rh is None else 0.0), F["minor"].get(away, 1.0 if ra is None else 0.0)
    return float((rh or 0.0) - (ra or 0.0) + (0.0 if neutral else F["hfa"]) + ms * (mh - ma))


def pred_total(F: dict, home: str, away: str, neutral: bool):
    if home not in F["off"] or away not in F["off"]:
        return None
    return float(2 * F["c"] + F["off"][home] - F["dfn"][away] + F["off"][away] - F["dfn"][home] + (0.0 if neutral else F["hfa_p"]))


def walk_forward(d: pd.DataFrame, cfg: dict, first_season: int) -> pd.DataFrame:
    out = d.copy()
    out["m_model"], out["t_model"] = np.nan, np.nan
    t = d[d["season"] == first_season]["date"].min().normalize()
    stop = d["date"].max()
    step = pd.Timedelta(days=cfg["step"])
    while t <= stop:
        block = d[(d["date"] >= t) & (d["date"] < t + step)]
        if len(block):
            F = fit_ratings(d[d["date"] < t], t, cfg)
            if F:
                for i, g in block.iterrows():
                    neu = bool(g.get("neutral", False))
                    out.at[i, "m_model"] = pred_margin(F, g["home_id"], g["away_id"], neu)
                    out.at[i, "t_model"] = pred_total(F, g["home_id"], g["away_id"], neu)
        t += step
    return out


# ---------------------------------------------------------------- stacking
def features(d: pd.DataFrame, cfg: dict, kind: str) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    if kind == "margin":
        x["gap"] = (d["m_model"] + d["spread"]).fillna(0.0)             # model minus market, home-margin units
        x["big_fav"] = (d["spread"].abs() >= cfg["big"]).astype(float) * np.sign(-d["spread"])
    else:
        x["gap"] = (d["t_model"] - d["ou"]).fillna(0.0)
        x["big_fav"] = (d["ou"] >= d["ou"].median()).astype(float)
    x["rest_diff"] = ((d["rest_h"] - d["rest_a"]).clip(-7, 7)) / 7.0
    x["short_h"] = (d["rest_h"] <= 5).astype(float)
    x["short_a"] = (d["rest_a"] <= 5).astype(float)
    wk = d["week"].fillna(8) if "week" in d else pd.Series(8, index=d.index)
    x["early"] = (wk <= 3).astype(float) if cfg["minor"] or d["season_type"].eq(2).all() is not None else 0.0
    x["thu"] = (d["dow"] == 3).astype(float)
    x["neutral"] = d["neutral"].astype(float) if "neutral" in d else 0.0
    return x


def ols(X: np.ndarray, y: np.ndarray, ridge=1e-2):
    A = np.hstack([np.ones((len(X), 1)), X])
    G = A.T @ A + ridge * np.eye(A.shape[1])
    b = np.linalg.solve(G, A.T @ y)
    res = y - A @ b
    se = np.sqrt(np.diag(np.linalg.inv(G)) * res.var(ddof=A.shape[1]))
    return b, se


def window_pool(tr: pd.DataFrame, line: float, kind: str, k: int = 600) -> np.ndarray:
    """Residuals (margin+spread or total-ou) of the k training games whose |line| is closest to `line`."""
    col, rc = ("spread", "res_m") if kind == "margin" else ("ou", "res_t")
    key = tr[col].abs() if kind == "margin" else tr[col]
    key = key.to_numpy(float)
    ok = np.isfinite(key) & np.isfinite(tr[rc].to_numpy(float))
    idx = np.argsort(np.abs(key[ok] - (abs(line) if kind == "margin" else line)))[:k]
    return tr[rc].to_numpy(float)[ok][idx]


def add_resid(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["res_m"] = d["margin"] + d["spread"]
    d["res_t"] = d["total"] - d["ou"]
    return d


def p_side(res: np.ndarray, center: float, offset: float) -> float:
    """P(res + center + offset > 0) with half credit on pushes (for cover: offset = 0 at the market line)."""
    v = res + center + offset
    return float(np.mean(v > 0) + 0.5 * np.mean(v == 0))


# ---------------------------------------------------------------- backtest
def backtest(sport: str, first_test: int | None = None, verbose=True):
    cfg = CFG[sport]
    d = load(sport)
    d = d[d["season_type"].isin([2, 3])] if "season_type" in d else d
    seasons = sorted(d["season"].unique())
    wf = walk_forward(d, cfg, seasons[0])
    wf = add_resid(wf.dropna(subset=["m_model", "spread"]))
    first_test = first_test or seasons[2]
    rep = {}
    ats_rows = []
    tot_rows = []
    for s in [x for x in seasons if x >= first_test]:
        te, tr = wf[wf["season"] == s], wf[wf["season"] < s]
        if len(te) < 50 or len(tr) < 300:
            continue
        mk = -te["spread"].to_numpy()
        r = {"n": int(len(te)), "mae_market": float(np.mean(np.abs(te["margin"] - mk))), "mae_model": float(np.mean(np.abs(te["margin"] - te["m_model"]))),
             "market_bias_home": float(np.mean(te["margin"] - mk)), "res_sd": float(te["res_m"].std())}
        Xtr, ytr = features(tr, cfg, "margin"), tr["res_m"].to_numpy(float)
        cols = list(Xtr.columns)
        b, se = ols(Xtr.to_numpy(float), ytr)
        Xte = features(te, cfg, "margin")
        adj = np.hstack([np.ones((len(te), 1)), Xte.to_numpy(float)]) @ b          # predicted (margin+spread) -> stacked edge
        r["mae_stack"] = float(np.mean(np.abs(te["res_m"] - adj)))
        r["mae_market_res"] = float(np.mean(np.abs(te["res_m"])))
        r["coef"] = {k: round(float(v), 3) for k, v in zip(["const"] + cols, b)}
        r["t"] = {k: round(float(v / e), 1) for k, v, e in zip(["const"] + cols, b, se)}
        # ATS sim: bet home when stacked edge > thr, away when < -thr, price -110 (break-even 52.38%)
        for thr in (1.0, 2.0, 3.0):
            e = adj
            side = np.where(e > thr, 1, np.where(e < -thr, -1, 0))
            win = np.where(side == 1, te["res_m"] > 0, te["res_m"] < 0)
            push = te["res_m"].to_numpy() == 0
            n_b = int(((side != 0) & ~push).sum())
            w_b = int((win & (side != 0) & ~push).sum())
            r[f"ats_thr{thr:g}"] = {"bets": n_b, "win%": round(100 * w_b / max(n_b, 1), 1), "roi%": round(100 * (w_b * 0.909 - (n_b - w_b)) / max(n_b, 1), 1)}
        # totals: same stack against the posted total
        tt, te2 = tr.dropna(subset=["t_model", "ou"]), te.dropna(subset=["t_model", "ou"])
        if len(tt) > 300 and len(te2) > 30:
            bt, _ = ols(features(tt, cfg, "total").to_numpy(float), tt["res_t"].to_numpy(float))
            at = np.hstack([np.ones((len(te2), 1)), features(te2, cfg, "total").to_numpy(float)]) @ bt
            r["tot_mae_mkt"] = float(np.mean(np.abs(te2["res_t"])))
            r["tot_mae_stack"] = float(np.mean(np.abs(te2["res_t"] - at)))
            r["tot_bias"] = float(te2["res_t"].mean())
            o = np.where(at > 1.0, 1, np.where(at < -1.0, -1, 0)); rr = te2["res_t"].to_numpy()
            nb = int(((o != 0) & (rr != 0)).sum()); wb = int((((o == 1) & (rr > 0)) | ((o == -1) & (rr < 0))).sum())
            r["tot_ou_sim"] = f"{wb}/{nb}"
            tot_rows.append((wb, nb))
        rep[int(s)] = r
        ats_rows.append(pd.DataFrame({"season": s, "edge": adj, "res": te["res_m"].to_numpy()}))
    if verbose and rep:
        print(f"== {sport}  games={len(wf)}  seasons tested={list(rep)}")
        print("season    n  MAEmarket MAEmodel MAEstack  mktBiasHome  resSD")
        for s, r in rep.items():
            print(f"{s}  {r['n']:4d}  {r['mae_market']:8.3f} {r['mae_model']:8.3f} {r['mae_stack']:8.3f}  {r['market_bias_home']:9.2f}  {r['res_sd']:6.2f}")
        A = pd.concat(ats_rows)
        from math import erf, sqrt
        if sport in ("nhl", "mlb"):
            print("pooled ATS: INVALIDO para puck line / run line (±1.5 no se paga a -110: la linea +1.5 gana ~65% a cuota ~1.4). Usar precio real de cada lado; aqui solo se valida MAE y probabilidades.")
        for thr in (0.0, 1.0, 2.0, 3.0) if sport not in ("nhl", "mlb") else ():
            b = A[(A.edge.abs() > thr) & (A.res != 0)]
            w = int(((np.sign(b.edge) == np.sign(b.res))).sum()); n = len(b)
            z = (w / max(n, 1) - 0.5238) / sqrt(0.5238 * 0.4762 / max(n, 1))
            print(f"pooled ATS |edge|>{thr:g}: {w}/{n} = {100*w/max(n,1):.1f}%  z vs 52.38% = {z:+.2f}")
        for s, r in rep.items():
            if "tot_mae_mkt" in r:
                print(f"{s} totals: MAE mkt {r['tot_mae_mkt']:.3f} stack {r['tot_mae_stack']:.3f} | actual-minus-line bias {r['tot_bias']:+.2f} | stacked O/U bets (|edge|>1) {r['tot_ou_sim']}")
        if tot_rows:
            W = sum(a for a, _ in tot_rows); N = sum(b for _, b in tot_rows)
            print(f"pooled totals O/U |edge|>1: {W}/{N} = {100*W/max(N,1):.1f}%")
        print("coef (last season):", rep[list(rep)[-1]]["coef"])
    return wf, rep


def fit_final(sport: str) -> dict:
    cfg = CFG[sport]
    d = load(sport)
    d = d[d["season_type"].isin([2, 3])] if "season_type" in d else d
    seasons = sorted(d["season"].unique())
    wf = add_resid(walk_forward(d, cfg, seasons[0]).dropna(subset=["m_model", "spread"]))
    F = fit_ratings(d, d["date"].max() + pd.Timedelta(days=1), cfg)
    Xm, ym = features(wf, cfg, "margin"), wf["res_m"].to_numpy(float)
    bm, sem = ols(Xm.to_numpy(float), ym)
    wt = wf.dropna(subset=["t_model", "ou"]).copy()
    Xt, yt = features(wt, cfg, "total"), wt["res_t"].to_numpy(float)
    bt, set_ = ols(Xt.to_numpy(float), yt)
    model = {"sport": sport, "cfg": cfg, "ratings": F, "margin_cols": list(Xm.columns), "margin_coef": bm.tolist(), "margin_t": (bm / sem).tolist(),
             "total_cols": list(Xt.columns), "total_coef": bt.tolist(), "total_t": (bt / set_).tolist(),
             "res_m": wf["res_m"].dropna().round(1).tolist()[-POOL_N.get(sport, 4000):], "res_m_spread": wf["spread"].abs().round(1).tolist()[-POOL_N.get(sport, 4000):],
             "res_t": wt["res_t"].round(1).tolist()[-4000:], "res_t_ou": wt["ou"].tolist()[-4000:], "n_train": int(len(wf)),
             "names": {**dict(zip(d["away_id"], d["away"])), **dict(zip(d["home_id"], d["home"]))},
             "seasons": [int(x) for x in seasons], "oos": None, "built": str(pd.Timestamp.now().date())}
    (DATA / f"line_model_{sport}.json").write_text(json.dumps(model))
    return model


def bias_scan(sport: str, split_season: int | None = None, min_n: int = 60):
    """Reverse-engineer the book: win rate of simple, pre-declared segments vs the closing line, discovered on early seasons and
    re-tested on later ones. A segment only counts if BOTH halves agree and the pooled z clears Bonferroni."""
    from math import erf, sqrt
    cfg = CFG[sport]
    d = load(sport)
    d = d[d["season_type"].isin([2, 3])] if "season_type" in d else d
    d = add_resid(d.dropna(subset=["spread"]).copy())
    seasons = sorted(d["season"].unique())
    split = split_season or seasons[-2]
    fav_home = d["spread"] < 0
    d["fav_cov"] = np.where(fav_home, d["res_m"] > 0, d["res_m"] < 0).astype(float)
    d.loc[d["res_m"] == 0, "fav_cov"] = np.nan
    d["home_cov"] = np.where(d["res_m"] == 0, np.nan, (d["res_m"] > 0).astype(float))
    d["dog_cov"] = 1 - d["fav_cov"]
    d["over"] = np.where(d["res_t"] == 0, np.nan, (d["res_t"] > 0).astype(float)) if d["ou"].notna().any() else np.nan
    d["under"] = 1 - d["over"]
    wk = d["week"].fillna(8)
    segs = {
        "OVER (all)": ("over", np.ones(len(d), bool)),
        "UNDER (all)": ("under", np.ones(len(d), bool)),
        "HOME covers": ("home_cov", np.ones(len(d), bool)),
        "FAV covers": ("fav_cov", np.ones(len(d), bool)),
        "DOG covers": ("dog_cov", np.ones(len(d), bool)),
        f"FAV covers, |sp|>={cfg['big']:g}": ("fav_cov", (d["spread"].abs() >= cfg["big"]).to_numpy()),
        f"DOG covers, |sp|>={cfg['big']:g}": ("dog_cov", (d["spread"].abs() >= cfg["big"]).to_numpy()),
        "DOG covers, |sp|<=3": ("dog_cov", (d["spread"].abs() <= 3).to_numpy()),
        "HOME dog covers": ("home_cov", (d["spread"] > 0).to_numpy()),
        "AWAY dog covers": ("dog_cov", (d["spread"] < 0).to_numpy()),
        "OVER, early wks (<=3)": ("over", (wk <= 3).to_numpy()),
        "UNDER, late (wk>=12)": ("under", (wk >= 12).to_numpy()),
        "OVER, high total (top third)": ("over", (d["ou"] >= d["ou"].quantile(2 / 3)).to_numpy()),
        "UNDER, low total (bottom third)": ("under", (d["ou"] <= d["ou"].quantile(1 / 3)).to_numpy()),
        "THU home covers": ("home_cov", (d["dow"] == 3).to_numpy()),
        "THU over": ("over", (d["dow"] == 3).to_numpy()),
        "THU fav covers": ("fav_cov", (d["dow"] == 3).to_numpy()),
        "SHORT-REST home covers": ("home_cov", (d["rest_h"] <= 5).to_numpy()),
        "SHORT-REST away covers": ("home_cov", (d["rest_a"] <= 5).to_numpy()),
        "REST edge home >=3d: home covers": ("home_cov", ((d["rest_h"] - d["rest_a"]) >= 3).to_numpy()),
        "REST edge away >=3d: away covers": ("dog_cov" if False else "home_cov", ((d["rest_a"] - d["rest_h"]) >= 3).to_numpy()),
    }
    rows = []
    for name, (col, mask) in segs.items():
        v = d[col]
        def z(sub):
            x = sub.dropna(); n = len(x)
            return (int(x.sum()), n, (x.mean() - 0.5) / sqrt(0.25 / n) if n else 0.0)
        a = d[mask & (d["season"] <= split).to_numpy()][col]
        b = d[mask & (d["season"] > split).to_numpy()][col]
        wa, na, za = z(a); wb, nb, zb = z(b)
        wt, nt, zt = z(d[mask][col])
        if nt < min_n:
            continue
        rows.append((name, na, 100 * wa / max(na, 1), za, nb, 100 * wb / max(nb, 1), zb, nt, 100 * wt / max(nt, 1), zt))
    print(f"== bias scan {sport}  (discover <= {split}, confirm > {split}; fair=50%, break-even at -110 = 52.4%)")
    print(f"{'segment':40s} {'n1':>5s} {'%1':>6s} {'z1':>6s} | {'n2':>5s} {'%2':>6s} {'z2':>6s} | {'N':>5s} {'%':>6s} {'z':>6s}")
    for r in sorted(rows, key=lambda r: -abs(r[9])):
        flag = " <== CONSISTENT" if (r[3] * r[6] > 0 and abs(r[9]) > 2.8 and min(abs(r[3]), abs(r[6])) > 1.0) else ""
        print(f"{r[0]:40s} {r[1]:5d} {r[2]:6.1f} {r[3]:6.2f} | {r[4]:5d} {r[5]:6.1f} {r[6]:6.2f} | {r[7]:5d} {r[8]:6.1f} {r[9]:6.2f}{flag}")
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "backtest"
    sp = sys.argv[2] if len(sys.argv) > 2 else "nfl"
    if cmd == "backtest":
        backtest(sp)
    elif cmd == "scan":
        bias_scan(sp)
    elif cmd == "fit":
        m = fit_final(sp)
        print(sp, "fit", m["n_train"], "games; margin coef", dict(zip(["const"] + m["margin_cols"], np.round(m["margin_coef"], 3))))
