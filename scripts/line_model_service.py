#!/usr/bin/env python3
"""
line_model_service.py — serve the walk-forward regression engine (line_regression.py) to the app.

What it answers for one game, given the posted line:
  * fair probabilities from the EMPIRICAL residual distribution of games with a similar line (cover, moneyline, over/under, ladders)
  * the ratings model's own opinion (model margin / total) and the stacked edge — shrunk to zero unless the walk-forward record proves it
  * EV of the price the user is actually offered, and a verdict that only says BET when edge AND evidence agree

The honest default is PASS-AT-FAIR: closing lines were not beaten out of sample (see docs/LINE_REGRESSION.md), so the engine's job is
to price every market correctly and expose bad prices (parlay vig, alt-line padding), not to invent an edge.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data"
_CACHE: dict = {}
BREAK_EVEN_110 = 0.5238


def _model(sport: str) -> dict | None:
    if sport not in _CACHE:
        f = DATA / f"line_model_{sport}.json"
        _CACHE[sport] = json.loads(f.read_text()) if f.exists() else None
    return _CACHE[sport]


def _nfl_v2():
    if "nfl_v2" not in _CACHE:
        f = DATA / "line_model_nfl_v2.json"
        _CACHE["nfl_v2"] = json.loads(f.read_text()) if f.exists() else None
    return _CACHE["nfl_v2"]


def _nfl_pmf(V: dict, mu: float):
    """normal discretizada con sd heterocedastico + multiplicadores empiricos de numeros clave (3,6,7,10,14), igual que nfl-lesiones-modelo."""
    from math import erf, sqrt
    grid = np.arange(-70, 71)
    sd = max((V["hetero_c"][0] + V["hetero_c"][1] * abs(mu)) * np.sqrt(np.pi / 2), V["sd_floor"])
    cdf = lambda x: 0.5 * (1 + np.vectorize(erf)(x / sqrt(2)))
    p = cdf((grid + 0.5 - mu) / sd) - cdf((grid - 0.5 - mu) / sd)
    for k, w in V["key_weights"].items():
        p[np.abs(grid) == int(k)] *= w
    return grid, p / p.sum(), float(sd)


def nfl_v2_predict(spread: float, absences: dict | None = None) -> dict | None:
    """Motor NFL anclado a la linea: media = linea + sum(coef_tier * (ausencias visita - ausencias local)); P(gana) con recalibracion Platt."""
    V = _nfl_v2()
    if V is None:
        return None
    coef = dict(zip(V["feature_cols"], V["coef"]))
    adj = coef.get("hfa", 0.0)
    used = {}
    for t in V["tiers"]:
        h = float((absences or {}).get("home", {}).get(t, 0.0)); a = float((absences or {}).get("away", {}).get(t, 0.0))
        if h or a:
            used[t] = {"home_missing": h, "away_missing": a}
        adj += coef.get(f"d_{t}", 0.0) * (a - h)
    mu = float(spread) + adj
    grid, p, sd = _nfl_pmf(V, mu)
    win = float(p[grid > 0].sum() + 0.5 * p[grid == 0].sum())
    lg = np.log(np.clip(win, 1e-4, 1 - 1e-4) / (1 - np.clip(win, 1e-4, 1 - 1e-4)))
    win_cal = float(1 / (1 + np.exp(-(V["platt"]["a"] * lg + V["platt"]["b"]))))
    cover = lambda L: float(p[grid > L].sum() + 0.5 * p[grid == L].sum())
    return {"engine": V["engine"], "mu_home_margin": round(mu, 2), "sd": round(sd, 2), "adjustment_vs_market": round(adj, 2), "absences_used": used,
            "p_home_win": round(win_cal, 4), "p_away_win": round(1 - win_cal, 4), "p_home_cover": round(cover(float(spread)), 4),
            "p_away_cover": round(1 - cover(float(spread)) - (float(p[grid == float(spread)].sum()) if float(spread).is_integer() else 0.0), 4),
            "ladder_home": {f"{-L:+g}": round(cover(L), 3) for L in [float(spread) + d for d in (-7, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7)]},
            "validation": V["validation"], "note": "spread_line convencion nflverse: aqui 'spread' del servicio es del LOCAL (negativo = local favorito); internamente se invierte."}


NB_K = {"recepciones_WR": 12.0, "recepciones_RB": 6.5}


def prop_price(stat: str, ewma_stat: float, ewma_vol: float, line: float, implied_pts: float = 24.0, spread_team: float = 0.0, opp_def: float = 0.0,
               is_home: float = 0.0, own_qb_out: float = 0.0, own_ol_out: float = 0.0, own_wr1_out: float = 0.0, opp_dl_out: float = 0.0) -> dict:
    """Player prop NFL: media = regresion ridge (historial + guion + defensa rival + ausencias propias) y P(over) con residuos relativos empiricos.
    Ancla de validacion = media movil del jugador (NO linea del libro; nflverse no trae lineas historicas de props)."""
    f = DATA / "line_model_props_nfl.json"
    if "props" not in _CACHE:
        _CACHE["props"] = json.loads(f.read_text()) if f.exists() else None
    M = _CACHE["props"]
    if M is None or stat not in M["stats"]:
        return {"status": "NO_MODEL", "stats": sorted((M or {}).get("stats", {}))}
    S = M["stats"][stat]
    x = dict(ewma_stat=ewma_stat, ewma_vol=ewma_vol, implied_pts=implied_pts, spread_team=spread_team, opp_def=opp_def, is_home=is_home,
             own_qb_out=own_qb_out, own_ol_out=own_ol_out, own_wr1_out=own_wr1_out, opp_dl_out=opp_dl_out)
    mu = S["intercept"] + sum(S["coef"][k] * v for k, v in x.items())
    if stat in NB_K:                                          # conteos: binomial negativa (k medido walk-forward; Brier .2372 vs Poisson .2381 RB, .2425 vs .2430 WR)
        import count_dists as C
        pm = C.nb_pmf(max(mu, 0.1), NB_K[stat])
        r = C.prob_over(line, pm)
        return {"status": "OK", "stat": stat, "mean": round(float(mu), 2), "naive_anchor": round(float(ewma_stat), 2), "p_over": round(r["over"], 4), "p_under": round(r["under"], 4),
                "p_push": round(r["push"], 4), "dist": f"NegBin(k={NB_K[stat]})", "note": "conteo: binomial negativa; sin lineas historicas del libro no se afirma edge contra el precio"}
    edges = np.array(S["pred_edges"]); b = int(np.clip(np.searchsorted(edges, mu, side="right") - 1, 0, len(edges) - 1))
    rel = np.array(S["rel_resid_q"][b])
    sim = mu + rel * max(mu, 1.0)
    p_over = float(np.mean(sim > line) + 0.5 * np.mean(sim == line))
    return {"status": "OK", "stat": stat, "mean": round(float(mu), 2), "naive_anchor": round(float(ewma_stat), 2), "p_over": round(p_over, 4), "p_under": round(1 - p_over, 4),
            "p10": round(float(np.percentile(sim, 10)), 1), "p90": round(float(np.percentile(sim, 90)), 1),
            "note": "mejora 1-3% el MAE sobre la media movil del jugador en walk-forward 2016-2025; sin lineas historicas del libro no se puede afirmar edge contra el precio"}


def available() -> list[str]:
    return sorted(p.stem.replace("line_model_", "") for p in DATA.glob("line_model_*.json"))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower())


def team_id(M: dict, name: str) -> str | None:
    q = _norm(name)
    names = {i: _norm(n) for i, n in M["names"].items()}
    for i, n in names.items():
        if q == n:
            return i
    hits = [i for i, n in names.items() if q and (q in n or n in q)]
    if len(hits) == 1:
        return hits[0]
    toks = set(q.split())
    best = sorted(((len(toks & set(n.split())), i) for i, n in names.items()), reverse=True)
    if best and best[0][0] > 0 and (len(best) < 2 or best[0][0] > best[1][0]):
        return best[0][1]
    return None


def _pool(res, key, target, k):
    res, key = np.asarray(res, float), np.asarray(key, float)
    ok = np.isfinite(res) & np.isfinite(key)
    idx = np.argsort(np.abs(key[ok] - target))[:k]
    return res[ok][idx]


def _p(v: np.ndarray) -> float:
    return float(np.mean(v > 0) + 0.5 * np.mean(v == 0))


def _dec(odds):
    if odds is None:
        return None
    o = float(odds)
    return o if 1.0 < o < 30 else (1 + o / 100 if o > 0 else 1 + 100 / abs(o))


def _ev(p, odds):
    d = _dec(odds)
    return None if d is None else round(p * (d - 1) - (1 - p), 4)


def predict(sport: str, home: str, away: str, spread: float, total: float | None = None, neutral: bool = False,
            odds_home_spread=None, odds_away_spread=None, odds_over=None, odds_under=None, ml_home=None, ml_away=None,
            rest_h: int = 7, rest_a: int = 7, dow: int = 6, week: int = 8, k: int = 700, absences: dict | None = None) -> dict:
    """spread = HOME perspective at the posted line (negative = home favoured). Prices may be american or decimal."""
    M = _model(sport)
    if M is None:
        return {"status": "NO_MODEL", "sport": sport, "available": available()}
    cfg, F = M["cfg"], M["ratings"]
    out: dict = {"status": "OK", "sport": sport, "line": {"home_spread": spread, "total": total}, "trained_on_games": M["n_train"], "built": M["built"]}
    # --- ratings opinion (information only until the gate says otherwise)
    hid, aid = team_id(M, home), team_id(M, away)
    out["teams"] = {"home": M["names"].get(hid), "away": M["names"].get(aid)}
    mm = tm = None
    if hid and aid:
        from line_regression import pred_margin, pred_total
        mm = pred_margin(F, hid, aid, neutral)
        tm = pred_total(F, hid, aid, neutral)
    out["ratings_model"] = {"margin_home": None if mm is None else round(mm, 1), "total": None if tm is None else round(tm, 1),
                            "gap_vs_market_margin": None if mm is None else round(mm + spread, 1),
                            "note": "model-minus-market disagreement; backtests show the market is right more often than the ratings"}
    # --- empirical shape: residuals of games with a similar |line|
    res = _pool(M["res_m"], M["res_m_spread"], abs(spread), k)
    centre = -spread                                           # expected home margin per the market
    margins = centre + res
    out["margin"] = {"market_expected_home": centre, "sd": round(float(margins.std()), 2), "p10": round(float(np.percentile(margins, 10)), 1),
                     "p90": round(float(np.percentile(margins, 90)), 1), "n_similar": int(len(res))}
    out["p_home_cover"] = round(_p(margins + spread), 4)
    out["p_away_cover"] = round(_p(-(margins + spread)), 4)
    out["p_home_win"] = round(float(np.mean(margins > 0) + 0.5 * np.mean(margins == 0)), 4)
    out["p_away_win"] = round(1 - out["p_home_win"], 4)
    if sport == "nfl" and _nfl_v2() is not None:
        v2 = nfl_v2_predict(-spread, absences)        # nflverse: positivo = local favorito
        if v2:
            out["nfl_v2"] = v2
            out["p_home_win"], out["p_away_win"] = v2["p_home_win"], v2["p_away_win"]
            out["p_home_cover"], out["p_away_cover"] = v2["p_home_cover"], v2["p_away_cover"]
    out["spread_ladder_home"] = {f"{L:+g}": round(_p(margins + L), 3) for L in sorted({round(spread + d_ * 0.5, 1) for d_ in range(-12, 13, 2)} | {spread})}
    if total is not None:
        rt = _pool(M["res_t"], M["res_t_ou"], total, k)
        tots = total + rt
        out["total"] = {"market": total, "sd": round(float(tots.std()), 2), "p_over": round(_p(tots - total), 4), "p_under": round(_p(total - tots), 4),
                        "ladder_over": {f"{L:g}": round(_p(tots - L), 3) for L in [round(total + d_, 1) for d_ in range(-7, 8, 1)]}, "n_similar": int(len(rt))}
    # --- EV on the offered prices (fair = empirical probability at the posted line)
    ev = {}
    for tag, p, o in (("home_spread", out["p_home_cover"], odds_home_spread), ("away_spread", out["p_away_cover"], odds_away_spread),
                      ("ml_home", out["p_home_win"], ml_home), ("ml_away", out["p_away_win"], ml_away)):
        if o is not None:
            ev[tag] = {"fair_p": p, "price": o, "ev_per_unit": _ev(p, o), "fair_decimal": round(1 / p, 3)}
    if total is not None:
        for tag, p, o in (("over", out["total"]["p_over"], odds_over), ("under", out["total"]["p_under"], odds_under)):
            if o is not None:
                ev[tag] = {"fair_p": p, "price": o, "ev_per_unit": _ev(p, o), "fair_decimal": round(1 / p, 3)}
    out["ev"] = ev
    # --- verdict: edge must be positive AND not explained by vig alone; ratings disagreement never promotes a bet by itself
    best = max(ev.items(), key=lambda kv: kv[1]["ev_per_unit"]) if ev else None
    if best and best[1]["ev_per_unit"] > 0.03:
        out["verdict"] = {"action": "PRICE_EDGE", "market": best[0], "ev_per_unit": best[1]["ev_per_unit"],
                          "why": "offered price beats the empirical fair price for a game with this line; edge comes from the price, not from a ratings opinion"}
    else:
        out["verdict"] = {"action": "PASS_AT_FAIR", "why": "no offered price beats the empirical fair probability by >3%; closing lines were not beaten out of sample"}
    if rest_h <= 5 or rest_a <= 5 or dow == 3:
        out["context_flags"] = [f for f, c in (("short rest home", rest_h <= 5), ("short rest away", rest_a <= 5), ("Thursday game", dow == 3)) if c]
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(predict(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else None), indent=1))
