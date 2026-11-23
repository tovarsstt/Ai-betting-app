#!/usr/bin/env python3
"""stake_ladder_check.py: ¿las lineas ALTERNAS de Stake son coherentes con su linea balanceada? Para cada escalera de conteos: desviga la linea balanceada (9% fijo), ajusta una distribucion de conteo
(Poisson / binomial negativa k=12 y k=6.5, las dispersiones medidas en NFL) y calcula el EV de Over y Under en cada linea alterna con la cuota CRUDA de Stake.
Salida: tabla por stat de cuanto hold CRUDO implica cada posicion de la escalera + los mejores EV (si alguno es robusto a la dispersion). Uso: python3 scripts/stake_ladder_check.py data/har/<id>_stake_rows.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize

COUNT = {"tackles", "receptions", "rushing attempts", "sacks", "defensive interceptions", "1st half receptions", "1st half rushing attempts", "fumbles"}


def devig(o, u):
    qo, qu = 1 / o, 1 / u; lo, hi = .3, 3.
    for _ in range(60):
        k = (lo + hi) / 2; lo, hi = (k, hi) if qo ** k + qu ** k > 1 else (lo, k)
    return qo ** k / (qo ** k + qu ** k)


def sf(L, mu, k):       # P(X > L)  X entero, L = x.5
    kk = int(np.floor(L))
    if k is None: return float(stats.poisson.sf(kk, mu))
    p = k / (k + mu); return float(stats.nbinom.sf(kk, k, p))


def fit_mu(L, p_over, k):
    f = lambda mu: sf(L, mu, k) - p_over
    try: return optimize.brentq(f, 1e-3, 200)
    except Exception: return None


def main(path):
    df = pd.read_json(path); df = df[df.stat.isin(COUNT) & df.player.notna()]
    res = []
    for (pl, st), g in df.groupby(["player", "stat"]):
        b = g[g.balanced == True]    # noqa
        if len(b) != 1 or len(g) < 3: continue
        b = b.iloc[0]; p_bal = devig(b.over, b.under); out = {"player": pl, "stat": st, "bal_line": b.line, "p_over_bal": round(p_bal, 3), "ev": []}
        for k in (None, 12, 6.5):
            mu = fit_mu(b.line, p_bal, k)
            if mu is None: continue
            for r in g.itertuples():
                if r.line == b.line: continue
                p = sf(r.line, mu, k); out["ev"].append({"k": k, "line": r.line, "over": round(r.over, 2), "under": round(r.under, 2), "ev_over": round(p * r.over - 1, 3), "ev_under": round((1 - p) * r.under - 1, 3), "raw_hold": round(1 / r.over + 1 / r.under - 1, 3)})
        res.append(out)
    rows = [dict(player=o["player"], stat=o["stat"], **e) for o in res for e in o["ev"]]
    R = pd.DataFrame(rows)
    if R.empty: sys.exit("sin escaleras de conteo")
    R["best_ev"] = R[["ev_over", "ev_under"]].max(axis=1)
    piv = R.groupby(["player", "stat", "line"]).agg(ev_max=("best_ev", "max"), ev_min=("best_ev", "min"), hold=("raw_hold", "first")).reset_index()   # robusto = positivo bajo las 3 dispersiones
    rob = piv[piv.ev_min > 0.0].sort_values("ev_min", ascending=False)
    print(f"{len(res)} escaleras de conteo, {len(piv)} lineas alternas; hold crudo medio de las alternas: {piv.hold.mean():.3f}")
    print("EV medio (mejor lado) por posicion k=12:", R[R.k == 12].best_ev.mean().round(3), " mediana:", R[R.k == 12].best_ev.median().round(3))
    print("lineas con EV>0 bajo las 3 dispersiones:", len(rob), "de", len(piv)); print(rob.head(15).to_string())
    Path(path).with_name("stake_ladder_check.json").write_text(json.dumps({"n_escaleras": len(res), "n_alternas": int(len(piv)), "robustas_pos": int(len(rob)), "top": json.loads(rob.head(25).to_json(orient="records"))}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
