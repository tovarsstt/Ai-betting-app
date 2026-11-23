#!/usr/bin/env python3
"""
portfolio_check.py — el riesgo REAL de varios tickets que comparten piernas.

Si 5 de 6 tickets llevan la misma pierna (p. ej. LSU -8.5), no son 5 apuestas: son una sola apuesta repetida. Este modulo enumera exactamente
los resultados de las piernas UNICAS (independientes entre si) y calcula la distribucion del P&L del portafolio completo:
    P(perder todo), P(ganar algo), P&L esperado, peor caso, y la pierna que mas pesa.

tickets = [{"stake": 5, "legs": ["LSU-8.5", "BAMA ML"], "odds": [1.83, 1.76]}, ...]   (odds por pierna, decimal)
p = {"LSU-8.5": 0.47, ...}   probabilidad justa por pierna (del line-model); si falta, se usa 1/odds sin margen aproximado (devig 5%).
Limite: dos piernas UNICAS distintas del mismo juego (p. ej. spread y total) NO son independientes; pasalas ya unidas como una pierna.
"""
from __future__ import annotations
import itertools
import numpy as np


def analyze(tickets: list[dict], p: dict | None = None, max_unique: int = 22) -> dict:
    p = dict(p or {})
    odds = {}
    for t in tickets:
        for leg, o in zip(t["legs"], t["odds"]):
            odds[leg] = float(o)
    legs = sorted(odds)
    if len(legs) > max_unique:
        return {"status": "TOO_MANY_LEGS", "unique_legs": len(legs), "note": f"max {max_unique} piernas unicas para enumeracion exacta"}
    prob = np.array([float(p.get(l, min(0.98, 0.95 / odds[l]))) for l in legs])
    idx = {l: i for i, l in enumerate(legs)}
    n = len(legs)
    outcomes = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)             # (2^n, n) True = la pierna gana
    w = np.prod(np.where(outcomes, prob, 1 - prob), axis=1)
    pnl = np.zeros(2 ** n)
    total_stake = 0.0
    for t in tickets:
        cols = [idx[l] for l in t["legs"]]
        win = outcomes[:, cols].all(axis=1)
        prod_odds = float(np.prod(t["odds"]))
        pnl += np.where(win, t["stake"] * (prod_odds - 1), -t["stake"])
        total_stake += t["stake"]
    ev = float((w * pnl).sum())
    exposure = {}
    for l in legs:
        k = [t for t in tickets if l in t["legs"]]
        exposure[l] = {"tickets": len(k), "stake_en_juego": float(sum(t["stake"] for t in k)), "p_gana": round(float(prob[idx[l]]), 3)}
    # pierna que mas pesa: cuanto cambia el P&L esperado si esa pierna pierde
    swing = {}
    for l in legs:
        i = idx[l]
        lose, win_ = ~outcomes[:, i], outcomes[:, i]
        swing[l] = float((w[win_] * pnl[win_]).sum() / max(w[win_].sum(), 1e-12) - (w[lose] * pnl[lose]).sum() / max(w[lose].sum(), 1e-12))
    order = np.argsort(pnl)
    return {"status": "OK", "tickets": len(tickets), "unique_legs": n, "stake_total": total_stake,
            "ev_total": round(ev, 2), "ev_pct_of_stake": round(100 * ev / max(total_stake, 1e-9), 1),
            "p_perder_todo": round(float(w[pnl <= -total_stake + 1e-9].sum()), 4), "p_ganar_algo_neto": round(float(w[pnl > 0].sum()), 4),
            "peor_caso": round(float(pnl.min()), 2), "mejor_caso": round(float(pnl.max()), 2),
            "exposicion_por_pierna": exposure, "pierna_que_mas_pesa": max(swing, key=lambda k: swing[k]), "swing_por_pierna": {k: round(v, 2) for k, v in swing.items()},
            "lectura": "tickets que comparten piernas no diversifican: el riesgo efectivo es el de las piernas unicas, no el numero de tickets"}


if __name__ == "__main__":
    T = [{"stake": 6.5, "legs": ["LSU", "UNLV", "BAMA", "USC", "ASU"], "odds": [1.85, 1.80, 2.15, 1.55, 1.86]},
         {"stake": 10, "legs": ["TEX", "LSU", "BAMA"], "odds": [1.90, 1.80, 1.94]}]
    import json
    print(json.dumps(analyze(T), indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------
# Version Monte Carlo: piernas del MISMO juego a distintos handicaps (LSU -7.5, -8, -8.5, -10) estan anidadas; se simulan juntas.
def analyze_mc(tickets: list[dict], margins: dict, n: int | None = None, seed: int = 7) -> dict:
    """tickets: [{"stake": s, "legs": [{"game": gid, "handicap": h, "odds": o}]}]  (equipo del juego = el de `margins[gid]`; handicap h se SUMA a su margen:
    gana si margen + h > 0; -7.5 = da 7.5; ML = handicap 0).  margins[gid] = array de margenes simulados del equipo (todos con la misma longitud)."""
    N = len(next(iter(margins.values())))
    pnl = np.zeros(N)
    stake_total = 0.0
    per_ticket = []
    wins_matrix = []
    for t in tickets:
        ok = np.ones(N, bool)
        prod = 1.0
        for lg in t["legs"]:
            m = margins[lg["game"]] + lg["handicap"]
            ok &= (m > 0) | ((m == 0) & False)
            prod *= lg["odds"]
        pnl += np.where(ok, t["stake"] * (prod - 1), -t["stake"])
        stake_total += t["stake"]
        per_ticket.append({"stake": t["stake"], "odds": round(prod, 2), "p_gana": round(float(ok.mean()), 4), "ev": round(float(np.mean(np.where(ok, t["stake"] * (prod - 1), -t["stake"]))), 2)})
        wins_matrix.append(ok)
    W = np.array(wins_matrix)
    anyw = W.any(axis=0)
    q = np.percentile(pnl, [5, 25, 50, 75, 95])
    games_used = {}
    for t in tickets:
        for lg in t["legs"]:
            games_used.setdefault(lg["game"], 0)
            games_used[lg["game"]] += 1
    kel = None
    try:
        sub = np.random.default_rng(5).choice(N, size=min(N, 30000), replace=False)
        oddsv = [float(np.prod([lg["odds"] for lg in t["legs"]])) for t in tickets]
        kel = kelly_stakes(W.T[sub], oddsv, frac=0.25, cap_total=0.03)
        for pt, f in zip(per_ticket, kel["stake_frac_bankroll"]):
            pt["kelly_pct_bankroll"] = round(100 * f, 3)
    except Exception:
        kel = None
    return {"status": "OK", "kelly_portafolio": None if kel is None else {"fraccion_total_bankroll": round(sum(kel["stake_frac_bankroll"]), 5), "nota": "Kelly 1/4 de portafolio (piernas compartidas reparten riesgo), tope 3% del bankroll; 0 si EV<=0"}, "tickets": per_ticket, "stake_total": stake_total, "ev_total": round(float(pnl.mean()), 2), "ev_pct_of_stake": round(100 * float(pnl.mean()) / stake_total, 1),
            "p_perder_todo": round(float((~anyw).mean()), 4), "p_ganar_algo_neto": round(float((pnl > 0).mean()), 4), "pnl_percentiles_5_25_50_75_95": [round(float(x), 1) for x in q],
            "tickets_vivos_promedio": round(float(W.sum(axis=0).mean()), 2), "tickets_que_caen_juntos_P(todos_pierden | alguno_pierde)": round(float((~anyw).sum() / max((~W.all(axis=0)).sum(), 1)), 3),
            "juegos_unicos": len(games_used), "piernas_por_juego": games_used}


def margins_from_lines(games: dict, sport: str = "cfb", n: int = 100_000, seed: int = 11) -> dict:
    """games = {gid: market_spread_for_the_team}  (negativo = el equipo es favorito, p. ej. LSU -9.5).  Margen simulado = -spread + residuo empirico
    de partidos con |spread| parecido (line_model_<sport>.json).  El MISMO array se reutiliza en todos los tickets: asi las piernas se mueven juntas."""
    import json
    from pathlib import Path
    M = json.loads((Path(__file__).parent.parent / "data" / f"line_model_{sport}.json").read_text())
    res, key = np.array(M["res_m"], float), np.array(M["res_m_spread"], float)
    rng = np.random.default_rng(seed)
    out = {}
    for g, s in games.items():
        idx = np.argsort(np.abs(key - abs(float(s))))[:700]
        out[g] = -float(s) + rng.choice(res[idx], n)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
def kelly_stakes(win: np.ndarray, odds, frac: float = 0.25, cap_total: float = 0.05) -> dict:
    """Kelly de PORTAFOLIO por simulacion. win = (N escenarios x T apuestas) booleano, odds = cuotas decimales (T).
    Maximiza E[log(1 + sum_j s_j (win_ij*odds_j - 1))] con s_j >= 0 (fraccion del bankroll) y sum s_j <= cap_total/frac; luego multiplica por `frac` (Kelly fraccional
    protege del error de modelo) y limita el total a `cap_total`. Un solo bet independiente reduce a la formula clasica f* = (p*o-1)/(o-1).
    Apuestas correlacionadas (mismas piernas) se reparten el riesgo: la solucion NO apuesta lo mismo a tres tickets que dependen de la misma pierna."""
    from scipy.optimize import minimize
    W = np.asarray(win, float); o = np.asarray(odds, float)
    X = W * o[None, :] - 1.0                                              # ganancia por unidad apostada en cada escenario
    T = X.shape[1]
    ub = cap_total / max(frac, 1e-9)

    def f(s):
        r = 1.0 + X @ s
        if np.any(r <= 1e-9):
            return 1e6
        return -float(np.mean(np.log(r)))

    def g(s):
        r = 1.0 + X @ s
        return -(X / r[:, None]).mean(0)
    best = None
    for s0 in (np.zeros(T) + 1e-4, np.full(T, ub / (4 * T))):
        res = minimize(f, s0, jac=g, method="SLSQP", bounds=[(0, ub)] * T, constraints=[{"type": "ineq", "fun": lambda s: ub - s.sum(), "jac": lambda s: -np.ones(T)}], options={"maxiter": 200, "ftol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    s_full = np.clip(best.x, 0, None)
    s = frac * s_full
    s = s * min(1.0, cap_total / max(s.sum(), 1e-12))
    growth = float(np.mean(np.log(np.maximum(1 + X @ s, 1e-9))))
    return {"stake_frac_bankroll": s.tolist(), "log_growth_per_bet": growth, "kelly_completo_frac": s_full.tolist(), "p_win": W.mean(0).tolist(), "EV_por_$1": (X.mean(0)).tolist()}
