#!/usr/bin/env python3
"""
nfl_sgp.py — joint same-game-parlay simulator for NFL game lines + player props.

Design (every number comes from data, nothing is hand-set):
  1. GAME SCRIPT  (margin, total) = market median + a bootstrapped historical (margin - closing spread, total - closing total)
     residual PAIR (spreadspoke + ESPN closing files, ~6k games), shifted so the marginals match the de-vigged sharp prices.
  2. PLAYERS  stat = mu + sd*z.  mu, sd = recency-weighted own game log (2025 box scores + live 2026 ESPN log).
     z = beta_exp . (tonight's expected script - the script of the games in his log)      [role regression, pooled 2012-25]
       + beta_res . (simulated script - expected script)                                  [QB / RB1 / WR1 / WR2 pools]
       + eps                                                                              [bootstrapped from ONE real team-game,
                                                                                            so QB<->WR and WR<->RB dependence beyond the script is kept]
  Legs on opposite sides of the same script (a heavy favourite covering + the underdog's receiver/runner going over)
  are therefore priced as the conflict they are, not multiplied as if independent.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
KG = Path("/tmp/kg")
ROLES = ("QB", "RB", "WR1", "WR2")
STAT = {"QB": "passingYards", "RB": "rushingYards", "WR1": "receivingYards", "WR2": "receivingYards"}


def _num(x):
    try:
        return float(x)
    except Exception:
        return None


def build_pool():
    """Per team-game role stats with the closing-line script features. -> DataFrame, one row per (team-game, role)."""
    import qb_effects_nfl as q
    g = q.games().set_index("id")
    rows = []
    for line in (KG / "espn_nfl_box.jsonl").open():
        d = json.loads(line)
        if d["id"] not in g.index:
            continue
        gm = g.loc[d["id"]]
        for t in d["teams"]:
            home = t["team"] == gm.hn
            if not home and t["team"] != gm.an:
                continue
            pts, opp = (gm.hp, gm.ap) if home else (gm.ap, gm.hp)
            exp_own = gm.exp_home if home else -gm.exp_home
            base = {"gid": d["id"], "team": t["team"], "date": gm.date, "exp_own": exp_own, "ou": gm.ou, "pts": pts,
                    "res_own": (pts - opp) - exp_own, "res_tot": (gm.hp + gm.ap) - gm.ou}
            qb = rb = None
            wrs = []
            rec_td = {}
            for p in t["players"]:
                s = p["stats"]
                if p.get("group") == "passing":
                    att = _num(str(s.get("completions/passingAttempts", "0/0")).split("/")[-1])
                    if att and (qb is None or att > qb[0]):
                        qb = (att, p["name"], _num(s.get("passingYards")))
                elif p.get("group") == "rushing":
                    att = _num(s.get("rushingAttempts"))
                    if att and (rb is None or att > rb[0]):
                        rb = (att, p["name"], _num(s.get("rushingYards")), _num(s.get("rushingTouchdowns")) or 0)
                elif p.get("group") == "receiving":
                    wrs.append((_num(s.get("receivingTargets")) or 0, p["name"], _num(s.get("receivingYards")), _num(s.get("receptions"))))
                    rec_td[p["name"]] = _num(s.get("receivingTouchdowns")) or 0
            if qb and qb[0] >= 8 and qb[2] is not None:
                rows.append({**base, "role": "QB", "player": qb[1], "val": qb[2]})
            if rb and rb[0] >= 5 and rb[2] is not None:
                rows.append({**base, "role": "RB", "player": rb[1], "val": rb[2], "car": rb[0], "td": float(rb[3] + rec_td.get(rb[1], 0) >= 1)})
            wrs.sort(reverse=True)
            for i, role in enumerate(("WR1", "WR2")):
                if len(wrs) > i and wrs[i][0] >= 3 and wrs[i][2] is not None:
                    rows.append({**base, "role": role, "player": wrs[i][1], "val": wrs[i][2], "rec": wrs[i][3]})
    return pd.DataFrame(rows)


def fit_roles(pool: pd.DataFrame) -> dict:
    """z within player-season, regress on script features. Also keep team-game residual vectors for joint bootstrap."""
    pool = pool.copy()
    pool["season"] = (pool.date.dt.year - (pool.date.dt.month < 3)).astype(int)
    out, zs = {}, []
    for role in ROLES:
        for stat in (("val", "rec") if role.startswith("WR") else ("val", "car") if role == "RB" else ("val",)):
            sub = pool[pool.role == role].dropna(subset=[stat]).copy()
            grp = sub.groupby(["player", "season"])[stat]
            sub["n"], sub["m"], sub["s"] = grp.transform("size"), grp.transform("mean"), grp.transform("std")
            sub = sub[(sub.n >= 8) & (sub.s > 0)]
            sub["z"] = (sub[stat] - sub.m) / sub.s
            X = sub[["exp_own", "ou", "res_own", "res_tot"]].to_numpy(float)
            Xc = np.c_[np.ones(len(X)), X]
            beta, *_ = np.linalg.lstsq(Xc, sub.z.to_numpy(float), rcond=None)
            sub["eps"] = sub.z.to_numpy(float) - Xc @ beta
            out[(role, stat)] = {"beta": beta, "n": len(sub), "r2": 1 - sub.eps.var() / sub.z.var(), "eps_sd": float(sub.eps.std())}
            zs.append(sub[["gid", "team", "role", "eps"]].assign(stat=stat))
    Z = pd.concat(zs)
    out[("RB", "td")] = fit_td(pool)
    return out, Z


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def fit_td(pool: pd.DataFrame) -> dict:
    """Touchdown en cualquier momento (rush+rec) del RB1: logistica sobre puntos del equipo y acarreos, ajustada por IRLS (Newton). Guarda las filas por jugador para calibrar el nivel de cada uno."""
    sub = pool[(pool.role == "RB")].dropna(subset=["td", "car", "pts"]).copy()
    X = np.c_[np.ones(len(sub)), sub.pts.to_numpy(float) - 22.0, sub.car.to_numpy(float) - 15.0]; y = sub.td.to_numpy(float)
    b = np.zeros(3)
    for _ in range(40):
        p = _sigmoid(X @ b); W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(3)
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8: break
    rows = sub[["player", "date", "pts", "car", "td"]].copy()
    return {"coef": b.tolist(), "base_rate": float(y.mean()), "n": int(len(sub)), "rows": rows}


def player_moments(vals, halflife=6.0, shrink_n=4):
    """Recency-weighted mean/sd of the last <=17 games (newest first), sd inflated for small n."""
    v = np.asarray(vals[:17], float)
    w = 0.5 ** (np.arange(len(v)) / halflife)
    mu = (w * v).sum() / w.sum()
    var = (w * (v - mu) ** 2).sum() / w.sum()
    n_eff = w.sum() ** 2 / (w ** 2).sum()
    var *= n_eff / max(n_eff - 1, 1)
    return float(mu), float(np.sqrt(var)), float(n_eff)


def _solve_shift(res: np.ndarray, target: float) -> float:
    """Shift s so that P(res + s > 0) == target (bisection on the empirical residuals)."""
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(res + mid > 0) < target else (lo, mid)
    return (lo + hi) / 2


ROLES_CACHE = Path(__file__).parent.parent / "data" / "nfl_sgp_roles.pkl"


def roles_cached():
    """(betas, wide): regresiones de rol y residuos por equipo-partido. Se calculan UNA vez desde las cajas de ESPN y se guardan, para no depender de /tmp."""
    import pickle
    if ROLES_CACHE.exists():
        return pickle.loads(ROLES_CACHE.read_bytes())
    pool = build_pool()
    betas, Z = fit_roles(pool)
    wide = Z.pivot_table(index=["gid", "team"], columns=["role", "stat"], values="eps")
    ROLES_CACHE.write_bytes(pickle.dumps((betas, wide)))
    return betas, wide


def simulate(players: list[dict], exp_margin=8.5, exp_total=48.0, p_cover_mkt=0.4952, p_over_mkt=0.5202, n=400_000, seed=11, script=None, home_team="DAL"):
    """Returns dict of arrays: margin (home=DAL), total, and one simulated stat per player leg (same row = same game)."""
    import qb_effects_nfl as q
    rng = np.random.default_rng(seed)
    if script is not None:                                   # script = (DAL margin, total) arrays from the drive-by-drive simulator
        margin, total = np.asarray(script[0], float), np.asarray(script[1], float)
        n = len(margin)
        exp_margin, exp_total = float(margin.mean()), float(total.mean())     # the simulator's own expectation plays the role of "the line"
        s_m = s_t = 0.0
    else:
        g = q.games()
        rm = (g.hp - g.ap - g.exp_home).to_numpy(float)
        rt = (g.hp + g.ap - g.ou).to_numpy(float)
        ok = np.isfinite(rm) & np.isfinite(rt)
        rm, rt = rm[ok], rt[ok]
        idx = rng.integers(0, len(rm), n)                    # ONE historical game per draw: margin and total residuals stay paired
        rm_s, rt_s = rm[idx] + rng.uniform(-0.5, 0.5, n), rt[idx] + rng.uniform(-0.5, 0.5, n)
        s_m, s_t = _solve_shift(rm_s, p_cover_mkt), _solve_shift(rt_s, p_over_mkt)
        margin = exp_margin + rm_s + s_m
        total = exp_total + rt_s + s_t
    betas, wide = roles_cached()
    sims = {}
    td_players = [p for p in players if p["stat"] == "td"]
    wr_td_players = [p for p in players if p["stat"] == "wrte_td"]                     # TD de recepcion de WR/TE: nfl_wrte_props (pbp 2022-26), usa las yardas simuladas del mismo jugador
    long_players = [p for p in players if p["stat"] == "long"]                          # recepcion mas larga >= L: P(larga >= L | yardas simuladas)
    players = [p for p in players if p["stat"] not in ("td", "wrte_td", "long")]
    for team in sorted({p["team"] for p in players}):
        cols = [(p["role"], p["stat"]) for p in players if p["team"] == team]
        sub = wide[cols].dropna()
        pick = sub.to_numpy()[rng.integers(0, len(sub), n)]                     # (n, k) residuals from the same real team-game
        seen_cols = {}                                                          # (rol, stat) -> cuantos jugadores ya usaron esa columna
        for j, p in enumerate(players):
            if p["team"] != team:
                continue
            b = betas[(p["role"], p["stat"])]["beta"]
            own_sign = 1.0 if team == home_team else -1.0
            exp_own, res_own = own_sign * exp_margin, own_sign * (margin - exp_margin)
            mu, sd, n_eff = player_moments(p["log"])
            le, lo = p["log_exp"]                                                # script of the games the log came from
            ck = (p["role"], p["stat"]); used = seen_cols.get(ck, 0); seen_cols[ck] = used + 1
            col_idx = [k for k, c in enumerate(cols) if c == ck][0]
            if used == 0:
                eps = pick[:, col_idx]                                           # el 1er jugador del rol comparte la fila real del equipo-partido (conserva QB<->WR, RB<->QB)
            else:                                                            # 2o, 3er... jugador con el MISMO rol: residuo INDEPENDIENTE (antes copiaba el mismo -> correlacion perfecta entre, p. ej., dos WR2)
                col_vals = wide[ck].dropna().to_numpy()                          # (no usar sub[ck]: con roles repetidos sub tiene columnas duplicadas)
                eps = col_vals[rng.integers(0, len(col_vals), n)]
            z = b[1] * (exp_own - le) + b[2] * (exp_total - lo) + b[3] * res_own + b[4] * (total - exp_total) + eps
            z = z + p.get("z_bump", 0.0)
            x = mu + sd * z
            sims[p["name"]] = np.maximum(np.round(x if p["stat"] == "rec" else x), 0)
            p["_mu"], p["_sd"], p["_neff"], p["_beta"] = mu, sd, n_eff, b
    for p in td_players:                                                        # touchdown en cualquier momento del RB1: logistica(puntos del equipo, acarreos) con el nivel propio del jugador
        m = betas[("RB", "td")]; a, b, c = m["coef"]
        own_margin = margin if p["team"] == home_team else -margin
        own_pts = (total + own_margin) / 2.0
        car = sims[p["car_key"]]
        hist = m["rows"]; hist = hist[hist.player.map(_norm_name) == _norm_name(p["_label"])].sort_values("date", ascending=False).head(17)
        k = 8.0                                                                 # encogimiento hacia la tasa de la liga: pocos partidos = poca confianza
        rate = (float(hist.td.sum()) + k * m["base_rate"]) / (len(hist) + k)
        lo, hi = -6.0, 6.0
        if len(hist):
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if float(np.mean(_sigmoid(a + b * (hist.pts.to_numpy(float) - 22.0) + c * (hist.car.to_numpy(float) - 15.0) + mid))) < rate else (lo, mid)
            off = (lo + hi) / 2
        else:
            off = 0.0
        p_td = _sigmoid(a + b * (own_pts - 22.0) + c * (car - 15.0) + off)
        p["_p_td"] = float(p_td.mean()); p["_n_hist"] = int(len(hist)); p["_arr"] = p_td
    if wr_td_players or long_players or len(td_players) > 1:
        import nfl_wrte_props as W
        wm = W.load()
    for p in wr_td_players:
        own_margin = margin if p["team"] == home_team else -margin
        p["_arr"] = W.p_td(wm["td"], None, (total + own_margin) / 2.0, sims[p["yds_key"]]); p["_p_td"] = float(p["_arr"].mean())
    for team in sorted({p["team"] for p in td_players + wr_td_players}):                 # TD en cualquier momento: los companeros de equipo compiten por los TD del equipo
        grp = [p for p in td_players + wr_td_players if p["team"] == team]
        if len(grp) == 1:
            sims[grp[0]["name"]] = (rng.random(n) < grp[0]["_arr"]).astype(float)
            continue
        own_margin = margin if team == home_team else -margin
        nbar, n_td = wm["sampler"]((total + own_margin) / 2.0, int(rng.integers(1 << 30)))
        got = W.allocate_tds(np.vstack([p["_arr"] for p in grp]), nbar, n_td, seed=int(rng.integers(1 << 30)))
        for p, g in zip(grp, got):
            sims[p["name"]] = g.astype(float)
    for p in long_players:
        hist = W.player_games(p["pid"]) if p.get("pid") else None
        sims[p["name"]] = W.draw(W.p_long(W.long_model(int(p["L"])), hist, sims[p["yds_key"]]), int(rng.integers(1 << 30)))
    return {"margin": margin, "total": total, "stats": sims, "shifts": (s_m, s_t), "betas": betas}


def _norm_name(x: str) -> str:
    import re
    return re.sub(r"[^a-z]", "", str(x).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", ""))


if __name__ == "__main__":
    pass
