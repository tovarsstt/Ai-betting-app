"""Score the walk-forward 2026 sims: winner, win-prob calibration, spread, total, exact score, team points; OLD engine (+3.27 total tilt, no weather)
vs NEW engine (no tilt + weather fitted on 2023-24 only) vs the closing market. Nothing here was fitted on the games it scores, except where stated."""
import sys, json, re
sys.path.insert(0, "/tmp/wf26"); sys.path.insert(0, "/Users/josetovar/Documents/APP AI BETS/scripts")
import numpy as np, pandas as pd
from math import erf, sqrt
from pathlib import Path
import games as G
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
W = json.load(open("/Users/josetovar/Documents/APP AI BETS/data/nfl_weather_effect.json")); b0, bw, bwet = W["oos"]["coef_2023_24"]; IND = W["indoor"]; SH = W["shrink"]
def tilt(X, shift, seed=11):
    if abs(shift) < 0.05: return X
    T = X[:, 0] + X[:, 1]; Tc = T - T.mean(); lo, hi = -0.5, 0.5
    for _ in range(60):
        lam = (lo + hi) / 2; w = np.exp(lam * Tc); m = float((w * Tc).sum() / w.sum()); lo, hi = (lam, hi) if m < shift else (lo, lam)
    w = np.exp(lam * Tc); w /= w.sum(); return X[np.random.default_rng(seed).choice(len(X), size=len(X), p=w)]
def wx_shift(r):
    if str(r.roof) not in ("outdoors", "open"): return float(np.clip(SH * IND, -6, 6))
    if r.wind != r.wind: return 0.0
    wet = 1.0 if re.search("rain|shower|drizzle|snow|sleet|storm", str(r.weather), re.I) else 0.0
    return float(np.clip(SH * (b0 + bw * r.wind + bwet * wet), -6, 6))
g = G.games(); rows = []
for r in g.itertuples():
    f = Path(f"/tmp/wf26/sims/{r.game_id}.npy")
    if not f.exists(): continue
    X0 = np.load(f).astype(float); Xo = tilt(X0, 3.27); Xn = tilt(X0, wx_shift(r))
    real_m, real_t = r.hs - r.as_, r.hs + r.as_
    out = {"game_id": r.game_id, "week": r.week, "real_m": real_m, "real_t": real_t, "spread": r.spread, "total": r.total, "wx": wx_shift(r)}
    for tag, X in (("raw", X0), ("old", Xo), ("new", Xn)):
        M = X[:, 0] - X[:, 1]; T = X[:, 0] + X[:, 1]
        out.update({f"{tag}_ph": float((M > 0).mean() + .5 * (M == 0).mean()), f"{tag}_m": float(M.mean()), f"{tag}_t": float(T.mean()), f"{tag}_hm": float(X[:, 0].mean()), f"{tag}_am": float(X[:, 1].mean()),
                    f"{tag}_cover": float((M > r.spread).mean() + .5 * (M == r.spread).mean()), f"{tag}_over": float((T > r.total).mean() + .5 * (T == r.total).mean()),
                    f"{tag}_in80": bool(np.percentile(T, 10) <= real_t <= np.percentile(T, 90)), f"{tag}_m_in80": bool(np.percentile(M, 10) <= real_m <= np.percentile(M, 90))})
        sc = pd.Series([f"{int(a)}-{int(b)}" for a, b in zip(X[:4000, 0], X[:4000, 1])]).value_counts()
        out[f"{tag}_modal"] = sc.index[0]; out[f"{tag}_p_exact"] = float(sc.get(f"{r.hs}-{r.as_}", 0) / 4000)
    out["real_score"] = f"{r.hs}-{r.as_}"; rows.append(out)
D = pd.DataFrame(rows); D.to_csv("/tmp/wf26/games_eval.csv", index=False)
y = (D.real_m > 0).astype(float); keep = D.real_m != 0
pm = D.spread.map(lambda s: Phi(s / 13.45)); sg = lambda x: 1 / (1 + np.exp(-x)); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
anch = sg(0.3 * lg(D.new_ph) + 0.7 * lg(pm))
ll = lambda p: float(-np.mean((y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))[keep]))
br = lambda p: float(np.mean(((p - y) ** 2)[keep]))
acc = lambda p: float(((p > .5) == (y > .5))[keep].mean())
R = {"n_games": int(len(D)), "weeks": sorted(D.week.unique().tolist())}
R["winner"] = {"sim": acc(D.new_ph), "market": float((((D.spread > 0) == (y > .5)) | (D.spread == 0))[keep].mean()), "anchored": acc(anch)}
R["winprob_logloss"] = {"sim": ll(D.new_ph), "market": ll(pm), "anchored": ll(anch)}; R["winprob_brier"] = {"sim": br(D.new_ph), "market": br(pm), "anchored": br(anch)}
cov = D.real_m != D.spread; real_cov = (D.real_m > D.spread)
R["ats"] = {"sim_side_hit": float(((D.new_cover > .5) == real_cov)[cov].mean()), "n": int(cov.sum()),
            "sim_conf55_hit": float(((D.new_cover > .5) == real_cov)[cov & ((D.new_cover - .5).abs() >= .05)].mean()), "sim_conf55_n": int((cov & ((D.new_cover - .5).abs() >= .05)).sum()),
            "home_cover_rate": float(real_cov[cov].mean())}
ou = D.real_t != D.total; real_over = D.real_t > D.total
for tag in ("old", "new"):
    R[f"total_{tag}"] = {"bias_vs_real": float((D[f"{tag}_t"] - D.real_t).mean()), "mae": float((D[f"{tag}_t"] - D.real_t).abs().mean()), "in80": float(D[f"{tag}_in80"].mean()),
                         "ou_side_hit": float(((D[f"{tag}_over"] > .5) == real_over)[ou].mean()), "ou_conf_hit": float(((D[f"{tag}_over"] > .5) == real_over)[ou & ((D[f"{tag}_over"] - .5).abs() >= .05)].mean()),
                         "ou_conf_n": int((ou & ((D[f"{tag}_over"] - .5).abs() >= .05)).sum()), "pts_mae_team": float(((D[f"{tag}_hm"] - (D.real_m + D.real_t) / 2).abs().mean() + (D[f"{tag}_am"] - (D.real_t - D.real_m) / 2).abs().mean()) / 2)}
R["total_market"] = {"bias_vs_real": float((D.total - D.real_t).mean()), "mae": float((D.total - D.real_t).abs().mean()), "over_rate": float(real_over[ou].mean())}
R["margin"] = {"sim_mae": float((D.new_m - D.real_m).abs().mean()), "market_mae": float((D.spread - D.real_m).abs().mean()), "sim_in80": float(D.new_m_in80.mean())}
R["score"] = {"modal_exact_hits": int((D.new_modal == D.real_score).sum()), "avg_p_exact_real_score": float(D.new_p_exact.mean())}
bins = pd.cut(D.new_ph, [0, .35, .45, .55, .65, 1]); R["calib_sim"] = {str(k): [int(len(v)), round(float(v.real_m.gt(0).mean()), 3), round(float(v.new_ph.mean()), 3)] for k, v in D.groupby(bins, observed=True)}
print(json.dumps(R, indent=1)); json.dump(R, open("/tmp/wf26/games_eval.json", "w"), indent=1)
