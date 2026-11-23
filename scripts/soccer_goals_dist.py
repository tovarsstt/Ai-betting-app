#!/usr/bin/env python3
"""soccer_goals_dist.py — la distribucion de goles totales dada la linea de mercado O/U 2.5: Poisson vs Binomial Negativa vs Poisson-mezcla con correlacion.
Para cada partido (Pinnacle P>2.5 / P<2.5 de cierre) se despeja la media de goles totales que reproduce P(over 2.5) y se compara el resto de la escalera
(over 0.5/1.5/3.5/4.5, 0-0) contra la frecuencia REAL. Si Poisson falla en las colas, se mide la dispersion k (NB) y se guarda para la app."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize
import count_dists as C
import soccer_line_study as S

d = S.load()
for c in ("P>2.5", "P<2.5"):
    pass
parts = []
for f in sorted(glob.glob(str(S.SRC / "*.csv"))):
    try:
        x = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
    except Exception:
        continue
    if "P>2.5" in x and "P<2.5" in x:
        x["div"] = Path(f).stem.split("_")[0]; x["season"] = 2000 + int(Path(f).stem.split("_")[1][:2]); parts.append(x[["div", "season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "P>2.5", "P<2.5"]])
g = pd.concat(parts).dropna()
g["po"] = (1 / g["P>2.5"]) / (1 / g["P>2.5"] + 1 / g["P<2.5"]); g["tg"] = g.FTHG + g.FTAG
print(f"[goles] partidos con O/U 2.5 de cierre: {len(g)}")
def lam_from_over25(p):
    return optimize.brentq(lambda l: 1 - stats.poisson.cdf(2, l) - p, 0.3, 8)
# vectorizado por interpolacion
grid = np.linspace(0.5, 6.0, 400); pov = 1 - stats.poisson.cdf(2, grid)
g["lam"] = np.interp(g.po, pov, grid)
lines = [0.5, 1.5, 3.5, 4.5]
rows = []
# k NB: elegir k que minimiza el logloss del conteo total dada la media lam
def nll(logk):
    k = np.exp(logk); return -np.sum(stats.nbinom.logpmf(g.tg.to_numpy(), k, k / (k + g.lam.to_numpy())))
r = optimize.minimize_scalar(nll, bounds=(0, 9), method="bounded"); k_nb = float(np.exp(r.x))
print(f"   dispersion NB k = {k_nb:.1f} (k->inf = Poisson); log-lik Poisson {-np.sum(stats.poisson.logpmf(g.tg, g.lam)):.0f} vs NB {r.fun:.0f}")
for L in lines:
    over = (g.tg > L).astype(float)
    pP = 1 - stats.poisson.cdf(int(L), g.lam); pN = 1 - stats.nbinom.cdf(int(L), k_nb, k_nb / (k_nb + g.lam))
    rows.append({"linea": f"over {L}", "real": over.mean(), "Poisson": pP.mean(), "NegBin": pN.mean(), "dif_Poisson_pp": 100 * (pP.mean() - over.mean()), "dif_NB_pp": 100 * (pN.mean() - over.mean()),
                 "Brier_P": float(np.mean((pP - over) ** 2)), "Brier_NB": float(np.mean((pN - over) ** 2))})
z0 = (g.tg == 0).astype(float); p0P = stats.poisson.pmf(0, g.lam); p0N = stats.nbinom.pmf(0, k_nb, k_nb / (k_nb + g.lam))
rows.append({"linea": "0-0 (total 0)", "real": z0.mean(), "Poisson": p0P.mean(), "NegBin": p0N.mean(), "dif_Poisson_pp": 100 * (p0P.mean() - z0.mean()), "dif_NB_pp": 100 * (p0N.mean() - z0.mean()),
             "Brier_P": float(np.mean((p0P - z0) ** 2)), "Brier_NB": float(np.mean((p0N - z0) ** 2))})
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
out = Path(__file__).parent.parent / "data" / "line_model_soccer.json"
j = json.loads(out.read_text()); j["goals_total"] = {"nb_k": k_nb, "n": int(len(g)), "table": R.round(5).to_dict("records"),
    "note": "media de goles totales = despejada de P(over 2.5) del cierre de Pinnacle; usar NB(k) para la escalera de goles"}; out.write_text(json.dumps(j))
