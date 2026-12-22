"""
build_soccer_form_models.py: parametros de data/soccer/cards_model.json y del bloque "form" de data/soccer/corners_model.json.
Repite cada liga en orden con soccer_league_form.replay (lo mismo que se usa en produccion) y ajusta binomiales negativas:
  * amarillas totales: log media = c + b . [log tasa de la liga, |x1|, x2, arbitro, amarillas propias/provocadas de local y visitante];
  * corners con forma: log media = base de corners_model.json + c + b . [corners a favor/en contra de cada equipo respecto a lo esperado].
La primera temporada de cada liga solo calienta las tasas y no entra al ajuste.
Uso: python3 scripts/build_soccer_form_models.py DIR_CSV_FOOTBALL_DATA   (correr antes scripts/build_soccer_corners_model.py)
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

import soccer_league_form as lf

DATA = Path(__file__).resolve().parent.parent / "data" / "soccer"
CARD_X = ["lg_rate", "abs_x1", "x2", "ref", "h_card_for", "h_card_drawn", "a_card_for", "a_card_drawn"]
CORNER_X = {"total": ["h_corner_for", "h_corner_against", "a_corner_for", "a_corner_against"],
            "home": ["h_corner_for", "a_corner_against"], "away": ["a_corner_for", "h_corner_against"]}


def frames(csv_dir: str, cp: dict) -> pd.DataFrame:
    out = []
    for lg in sorted({Path(f).stem.split("_")[0] for f in glob.glob(f"{csv_dir}/*.csv")}):
        parts = []
        for f in sorted(glob.glob(f"{csv_dir}/{lg}_*.csv")):
            x = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
            parts.append(x.assign(ss=Path(f).stem.split("_")[-1]))
        d = pd.concat(parts, ignore_index=True)
        d["Date"] = pd.to_datetime(d.Date, dayfirst=True, errors="coerce")
        d = d.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).sort_values("Date", kind="stable").reset_index(drop=True)
        F, _ = lf.replay(d, lg, cp)
        keep = [c for c in ("ss", "HY", "AY", "HC", "AC") if c in d]
        out.append(pd.concat([d[keep], F], axis=1).assign(lg=lg, warm=d.ss == d.ss.min()))
    D = pd.concat(out, ignore_index=True)
    D = D[~D.warm].dropna(subset=["HY", "AY", "HC", "AC", "x1", "x2"]).reset_index(drop=True)
    return D.assign(lg_rate=np.log(np.exp(D.lg_hy) + np.exp(D.lg_ay)), abs_x1=D.x1.abs())


def _fit(X: np.ndarray, y: np.ndarray, off: np.ndarray, c0: float) -> np.ndarray:
    """Binomial negativa: media exp(off + c + X b), forma r -> [c, b..., log r]."""
    A = np.c_[np.ones(len(y)), X]

    def nll(th):
        mu, r = np.exp(off + A @ th[:-1]), np.exp(th[-1])
        return -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))).mean()
    return minimize(nll, np.r_[c0, np.zeros(X.shape[1]), np.log(10.0)], method="L-BFGS-B").x


def corner_base(D: pd.DataFrame, cp: dict, side: str) -> np.ndarray:
    p = cp[side]
    return np.array([p["a"].get(g, p["a_pooled"]) for g in D.lg]) + D[["x1", "x2", "abs_x1"]].to_numpy(float) @ np.array(p["b"])


def build(csv_dir: str, cp: dict) -> tuple[dict, dict]:
    D = frames(csv_dir, cp)
    y = (D.HY + D.AY).to_numpy(float)
    th = _fit(D[CARD_X].to_numpy(float), y, np.zeros(len(D)), float(np.log(y.mean())))
    cards = {"x": CARD_X, "c": float(th[0]), "b": [float(v) for v in th[1:-1]], "r": float(np.exp(th[-1])),
             "hp": lf.HP, "n": int(len(D)), "seasons": sorted(D.ss.unique().tolist())}
    bh, ba = corner_base(D, cp, "home"), corner_base(D, cp, "away")
    off = {"total": np.log(np.exp(bh) + np.exp(ba)), "home": bh, "away": ba}
    yc = {"total": (D.HC + D.AC).to_numpy(float), "home": D.HC.to_numpy(float), "away": D.AC.to_numpy(float)}
    form = {"n": int(len(D))}
    for k, cols in CORNER_X.items():
        t = _fit(D[cols].to_numpy(float), yc[k], off[k], 0.0)
        form[k] = {"x": cols, "c": float(t[0]), "b": [float(v) for v in t[1:-1]], "r": float(np.exp(t[-1]))}
    return cards, form


if __name__ == "__main__":
    cpath = DATA / "corners_model.json"
    cp = json.loads(cpath.read_text())
    cards, form = build(sys.argv[1], cp)
    old = json.loads((DATA / "cards_model.json").read_text()) if (DATA / "cards_model.json").exists() else {}
    cards["note"] = old.get("note", "")
    (DATA / "cards_model.json").write_text(json.dumps(cards, indent=1))
    cpath.write_text(json.dumps({**cp, "form": {**form, "note": cp.get("form", {}).get("note", "")}}, indent=1))
    print(json.dumps({"cards": cards, "corners_form": form}, indent=1))
