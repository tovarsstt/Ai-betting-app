"""
build_soccer_live_model.py — parametros de data/soccer/live_model.json (soccer_live.remaining_goal_matrix).
1) lambdas prepartido de cada partido desde el cierre de Pinnacle (1X2 y mas/menos 2.5 sin margen; Poisson independiente), CSV de football-data.co.uk;
2) minuto de cada gol y roja del scoreboard diario de ESPN, emparejado por liga, fecha, marcador final y de medio tiempo;
3) maxima verosimilitud de proceso de Poisson: peso de cada tramo del partido (descuento de cada tiempo aparte), efecto marcador y rojas.
Uso: python3 scripts/build_soccer_live_model.py DIR_CSV_FOOTBALL_DATA ESPN_EVENTS.jsonl
(ESPN_EVENTS.jsonl: una linea por liga y dia {lg, day, ev: [{hs, as, hid, aid, det: [[tipo, segundos, reloj, team_id, gol, roja, autogol], ...]}]})
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

OUT = Path(__file__).resolve().parent.parent / "data" / "soccer" / "live_model.json"
EDGES = [(5 * b, 5 * b + 5) for b in range(9)] + [(45, 46)] + [(46 + 5 * b, 51 + 5 * b) for b in range(9)] + [(91, 92)]
LEN = np.array([h - l for l, h in EDGES], float)
NB, G = len(EDGES), np.arange(11)
LOW = np.add.outer(G, G) <= 2


def goal_pos(seconds: float, display: str) -> float:
    """Reloj de ESPN -> eje del modelo (1T 0-45, descuento 1T 45-46, 2T 46-91, descuento 2T 91-92; +x de descuento -> x/10 del tramo)."""
    d = str(display)
    if "+" in d:
        x = min(float(d.split("+")[1].strip("'") or 0), 9.9) / 10
        return (45 if d.startswith("45") else 91) + x
    k, e = int(d.strip("'") or 0), float(seconds) / 60
    return min(e, 45 - 1e-6) if k <= 45 else 46 + min(max(e - 45, 0), 45 - 1e-6)


def bucket(pos: float) -> int:
    return next((i for i, (l, h) in enumerate(EDGES) if l <= pos < h), NB - 1)


def match_rows(goals: list, reds: list, lh: float, la: float) -> list[tuple]:
    """Segmentos entre eventos, uno por equipo: (lambda, exposicion por tramo, diferencia propia, rojas rival - propias, gol al final, tramo del gol)."""
    ev = sorted([(t, "g", s) for t, s in goals] + [(t, "r", s) for t, s in reds])
    rows, t0, gh, ga, rh, ra = [], 0.0, 0, 0, 0, 0
    for t, k, s in ev + [(92.0, "end", "")]:
        ex = np.array([max(0.0, min(t, h) - max(t0, l)) for l, h in EDGES])
        b = bucket(min(t, 92 - 1e-9))
        rows.append((lh, ex, gh - ga, ra - rh, int(k == "g" and s == "h"), b))
        rows.append((la, ex, ga - gh, rh - ra, int(k == "g" and s == "a"), b))
        if k == "g":
            gh, ga = gh + (s == "h"), ga + (s == "a")
        elif k == "r":
            rh, ra = rh + (s == "h"), ra + (s == "a")
        t0 = t
    return rows


def fit(rows: list[tuple]) -> dict:
    lam = np.array([r[0] for r in rows]); EX = np.array([r[1] for r in rows])
    SI = np.clip([r[2] for r in rows], -2, 2) + 2; RI = np.clip([r[3] for r in rows], -1, 1) + 1
    Y = np.array([r[4] for r in rows]); B = np.array([r[5] for r in rows])

    def unpack(p):
        w = np.exp(p[:NB]); return w / w.sum(), np.exp(np.r_[p[NB:NB + 2], 0.0, p[NB + 2:NB + 4]]), np.exp(np.r_[p[NB + 4], 0.0, p[NB + 5]])

    def nll(p):                                   # -log L de proceso de Poisson: integral de la intensidad - log intensidad en cada gol
        w, sm, rm = unpack(p); k = sm[SI] * rm[RI]
        return float((lam * (EX @ (w / LEN)) * k).sum() - (Y * np.log(np.maximum(lam * (w / LEN)[B] * k, 1e-12))).sum())

    w, sm, rm = unpack(minimize(nll, np.zeros(NB + 6), method="L-BFGS-B").x)
    return {"edges": [list(e) for e in EDGES], "w": [round(float(x), 5) for x in w],
            "score_mult": {str(k): round(float(v), 4) for k, v in zip((-2, -1, 0, 1, 2), sm)},
            "red_mult": {"-1": round(float(rm[0]), 4), "1": round(float(rm[2]), 4)}}


def market_lambdas(p1x2: np.ndarray, p_over: float) -> tuple[float, float]:
    def err(x):
        M = np.outer(poisson.pmf(G, np.exp(x[0])), poisson.pmf(G, np.exp(x[1])))
        return float(((np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()]) - p1x2) ** 2).sum() + (1 - M[LOW].sum() - p_over) ** 2)
    r = minimize(err, [np.log(1.4), np.log(1.1)], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9})
    return float(np.exp(r.x[0])), float(np.exp(r.x[1]))


def _closes(csv_dir: str) -> pd.DataFrame:
    fr = []
    for f in sorted(glob.glob(f"{csv_dir}/*.csv")):
        d = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
        pick = lambda *c: next((d[x] for x in c if x in d and d[x].notna().mean() > 0.5), pd.Series(np.nan, index=d.index))
        fr.append(pd.DataFrame({"lg": Path(f).stem.split("_")[0], "ss": Path(f).stem.split("_")[-1], "day": pd.to_datetime(d.Date, dayfirst=True, errors="coerce").dt.strftime("%Y%m%d"),
                                "FTHG": d.FTHG, "FTAG": d.FTAG, "HTHG": d.HTHG, "HTAG": d.HTAG, "c1": pick("PSCH", "AvgCH"), "cx": pick("PSCD", "AvgCD"), "c2": pick("PSCA", "AvgCA"),
                                "co": pick("PC>2.5", "AvgC>2.5"), "cu": pick("PC<2.5", "AvgC<2.5")}))
    d = pd.concat(fr).dropna()
    ip = 1 / d[["c1", "cx", "c2"]].to_numpy(float); ip /= ip.sum(1, keepdims=True)
    io = 1 / d[["co", "cu"]].to_numpy(float); io /= io.sum(1, keepdims=True)
    L = np.array([market_lambdas(ip[k], io[k, 0]) for k in range(len(d))])
    return d.assign(lh=L[:, 0], la=L[:, 1]).query("lh > 0.1 and la > 0.1")


if __name__ == "__main__":
    fd = _closes(sys.argv[1]).astype({"FTHG": int, "FTAG": int, "HTHG": int, "HTAG": int})
    rows, n = [], 0
    for line in open(sys.argv[2]):
        r = json.loads(line)
        for e in r["ev"]:
            side = lambda tid: "h" if tid == e["hid"] else ("a" if tid == e["aid"] else None)
            goals = [(goal_pos(v, d), side(t)) for _, v, d, t, g, red, og in e["det"] if g and v is not None and side(t)]
            reds = [(goal_pos(v, d), side(t)) for _, v, d, t, g, red, og in e["det"] if red and v is not None and side(t)]
            hh = sum(1 for t, s in goals if s == "h" and t < 46); ha = sum(1 for t, s in goals if s == "a" and t < 46)
            if (sum(s == "h" for _, s in goals), sum(s == "a" for _, s in goals)) != (e["hs"], e["as"]):
                continue                          # autogol acreditado al otro equipo: se descarta
            c = fd[(fd.lg == r["lg"]) & (fd.day == r["day"]) & (fd.FTHG == e["hs"]) & (fd.FTAG == e["as"]) & (fd.HTHG == hh) & (fd.HTAG == ha)]
            if len(c) == 1:
                rows += match_rows(goals, reds, c.lh.iloc[0], c.la.iloc[0]); n += 1
    P = fit(rows)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, **P}, indent=1))
    print(f"{n} partidos -> {OUT}")
