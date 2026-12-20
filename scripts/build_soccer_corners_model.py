"""
build_soccer_corners_model.py — parametros de data/soccer/corners_model.json (soccer_markets.estimate_corners).
Binomial negativa para corners totales, del local y del visitante: intercepto por liga + precios de cierre sin margen
(x1 = log(P local / P visitante), x2 = logit P(mas 2.5), x3 = |x1|). CSV de football-data.co.uk (HC, AC, cierre de Pinnacle o promedio).
Uso: python3 scripts/build_soccer_corners_model.py DIR_CSV_FOOTBALL_DATA   (archivos LIGA_TEMPORADA.csv, p. ej. E0_2324.csv)
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

OUT = Path(__file__).resolve().parent.parent / "data" / "soccer" / "corners_model.json"
ALIASES = {"soccer_epl": "E0", "soccer_efl_champ": "E1", "soccer_spain_la_liga": "SP1", "soccer_italy_serie_a": "I1",
           "soccer_germany_bundesliga": "D1", "soccer_france_ligue_one": "F1",
           "Premier League": "E0", "Championship": "E1", "La Liga": "SP1", "Serie A": "I1", "Bundesliga": "D1", "Ligue 1": "F1"}   # names in data/soccer/club_ratings.json


def rows(csv_dir: str) -> pd.DataFrame:
    fr = []
    for f in sorted(glob.glob(f"{csv_dir}/*.csv")):
        d = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
        pick = lambda *c: next((d[x] for x in c if x in d and d[x].notna().mean() > 0.5), pd.Series(np.nan, index=d.index))
        fr.append(pd.DataFrame({"lg": Path(f).stem.split("_")[0], "ss": Path(f).stem.split("_")[-1], "HC": pick("HC"), "AC": pick("AC"),
                                "c1": pick("PSCH", "AvgCH"), "cx": pick("PSCD", "AvgCD"), "c2": pick("PSCA", "AvgCA"),
                                "co": pick("PC>2.5", "AvgC>2.5"), "cu": pick("PC<2.5", "AvgC<2.5")}))
    d = pd.concat(fr).dropna()
    d = d[(d[["c1", "cx", "c2", "co", "cu"]] > 1).all(axis=1)].reset_index(drop=True)      # cuota 0 o en blanco: fuera
    ip = 1 / d[["c1", "cx", "c2"]].to_numpy(float); ip /= ip.sum(1, keepdims=True)
    io = 1 / d[["co", "cu"]].to_numpy(float); io /= io.sum(1, keepdims=True)
    x1 = np.log(ip[:, 0] / ip[:, 2])
    return d.assign(x1=x1, x2=np.log(io[:, 0] / io[:, 1]), x3=np.abs(x1))


def _fit(L: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Maxima verosimilitud de la binomial negativa con media exp(L a + X b) y forma r; devuelve [a..., b..., log r]."""
    A = np.c_[L, X]

    def nll(th):
        mu, r = np.exp(A @ th[:-1]), np.exp(th[-1])
        return -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))).mean()
    th0 = np.r_[np.full(L.shape[1], np.log(y.mean())), np.zeros(X.shape[1]), np.log(10.0)]
    return minimize(nll, th0, method="L-BFGS-B").x


def build(csv_dir: str) -> dict:
    d = rows(csv_dir)
    lgs = sorted(d.lg.unique())
    L = np.stack([(d.lg == g).to_numpy(float) for g in lgs], 1)
    X = d[["x1", "x2", "x3"]].to_numpy(float)
    n_lg = {g: int((d.lg == g).sum()) for g in lgs}
    out = {"features": "x1 = log(P home / P away), x2 = logit P(over 2.5), x3 = |x1|; mean = exp(a[league] + b . x), negative binomial with shape r",
           "n": int(len(d)), "leagues": n_lg, "seasons": sorted(d.ss.unique().tolist()), "aliases": ALIASES}
    for key, y in (("total", d.HC + d.AC), ("home", d.HC), ("away", d.AC)):
        th = _fit(L, X, y.to_numpy(float))
        a = {g: float(th[k]) for k, g in enumerate(lgs)}
        out[key] = {"a": a, "a_pooled": float(sum(a[g] * n_lg[g] for g in lgs) / len(d)),
                    "b": [float(v) for v in th[len(lgs):-1]], "r": float(np.exp(th[-1]))}
    return out


if __name__ == "__main__":
    P = build(sys.argv[1])
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    P["note"] = old.get("note", "")
    OUT.write_text(json.dumps(P, indent=1))
    print(json.dumps({k: P[k] for k in ("n", "leagues", "total", "home", "away")}, indent=1))
