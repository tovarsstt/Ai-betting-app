#!/usr/bin/env python3
"""niche_stats_scan.py: busca 'niche stats' en TODOS los deportes con historial (nfl, cfb, nba, nhl, mlb, wnba) y prueba si alguna explica el residuo de la LINEA DE CIERRE.
Features por equipo calculadas SOLO con juegos anteriores: ritmo (puntos a favor+en contra), margen EWMA, volatilidad, descanso, juegos en 7 dias, back-to-back, racha,
casa/gira seguida, margen del juego previo (blowout), 'ATS momentum' (residuo previo vs linea) y 'over momentum'.
Objetivos: cobertura (hs-as+spread_cur) y total (hs+as-total_cur). Descubre en el 60% mas viejo, BH q=0.10 con todas las pruebas del deporte, confirma en el 40% nuevo (mismo signo y p<.05).
NHL/MLB: sin objetivo de spread (lineas fijas +-1.5 no son lineas reales). Salida: data/niche_stats_scan.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

D = Path(__file__).parent.parent / "data"
SPORTS = ["nfl", "cfb", "nba", "nhl", "mlb", "wnba"]
NO_SPREAD = {"nhl", "mlb"}


def load(sp):
    rows = [json.loads(l) for l in open(D / f"{sp}_history.jsonl")]
    d = pd.DataFrame(rows)
    for c in ("hs", "as", "spread_cur", "total_cur"):
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce")
    d = d.dropna(subset=["hs", "as", "date", "home", "away"]).sort_values("date").reset_index(drop=True)
    return d


def team_features(d):
    """Devuelve DataFrame (game_idx, side) -> features, usando solo juegos previos del equipo."""
    recs = []
    log = {}   # team -> lista de dicts de juegos previos
    for i, r in d.iterrows():
        for side, tm, opp, pf, pa, home in (("h", r.home, r.away, r.hs, r["as"], 1), ("a", r.away, r.home, r["as"], r.hs, 0)):
            h = log.setdefault(tm, [])
            f = {"i": i, "side": side}
            if len(h) >= 5:
                last = h[-12:]
                w = 0.5 ** (np.arange(len(last))[::-1] / 5.0)
                pfv = np.array([x["pf"] for x in last]); pav = np.array([x["pa"] for x in last])
                m = pfv - pav
                f["pace"] = np.average(pfv + pav, weights=w)
                f["margin"] = np.average(m, weights=w)
                f["pf"] = np.average(pfv, weights=w); f["pa"] = np.average(pav, weights=w)
                f["vol"] = m[-8:].std()
                days = (r.date - h[-1]["date"]).total_seconds() / 86400
                f["rest"] = min(days, 10.0)
                f["g7"] = sum((r.date - x["date"]).total_seconds() / 86400 <= 7 for x in h)
                f["b2b"] = float(days < 1.6)
                s = 0
                for x in h[::-1]:
                    if (x["pf"] > x["pa"]) == (h[-1]["pf"] > h[-1]["pa"]): s += 1
                    else: break
                f["streak"] = s * (1 if h[-1]["pf"] > h[-1]["pa"] else -1)
                k = 0
                for x in h[::-1]:
                    if x["home"] == home: k += 1
                    else: break
                f["same_venue_run"] = k
                f["prev_margin"] = h[-1]["pf"] - h[-1]["pa"]
                cs = [x["cov"] for x in h[-5:] if x["cov"] is not None]
                f["ats_mom"] = np.mean(cs) if len(cs) >= 3 else np.nan
                ov = [x["ovr"] for x in h[-5:] if x["ovr"] is not None]
                f["over_mom"] = np.mean(ov) if len(ov) >= 3 else np.nan
            recs.append(f)
        sp_ = r.spread_cur; tl = r.total_cur
        cov_h = (r.hs - r["as"]) + sp_ if pd.notna(sp_) else None
        ovr = (r.hs + r["as"]) - tl if pd.notna(tl) else None
        log[r.home].append({"pf": r.hs, "pa": r["as"], "date": r.date, "home": 1, "cov": cov_h, "ovr": ovr})
        log[r.away].append({"pf": r["as"], "pa": r.hs, "date": r.date, "home": 0, "cov": -cov_h if cov_h is not None else None, "ovr": ovr})
    return pd.DataFrame(recs)


FEATS = ["pace", "margin", "pf", "pa", "vol", "rest", "g7", "b2b", "streak", "same_venue_run", "prev_margin", "ats_mom", "over_mom"]


def bh(ps, q=0.10):
    ps = np.asarray(ps); n = len(ps); o = np.argsort(ps); ok = ps[o] <= q * (np.arange(1, n + 1) / n)
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    keep = np.zeros(n, bool); keep[o[:k]] = True; return keep


def reg(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 200 or x.std() == 0: return None
    r = stats.linregress(x, y); return {"n": int(len(x)), "slope": float(r.slope), "p": float(r.pvalue), "r": float(r.rvalue)}


def scan(sp):
    d = load(sp); tf = team_features(d)
    h = tf[tf.side == "h"].set_index("i"); a = tf[tf.side == "a"].set_index("i")
    d["cov"] = (d.hs - d["as"]) + d.spread_cur; d["ovr"] = d.hs + d["as"] - d.total_cur
    cut = d.date.quantile(0.6)
    tests = []
    for f in FEATS:
        hv, av = h[f].reindex(d.index).to_numpy(float), a[f].reindex(d.index).to_numpy(float)
        for tgt, x in (("cover", hv - av), ("total", hv + av)):
            if tgt == "cover" and sp in NO_SPREAD: continue
            y = d["cov" if tgt == "cover" else "ovr"].to_numpy(float)
            if tgt == "cover" and f in ("pace", "vol", "g7", "over_mom"):  # la diferencia local-visita de estas no tiene lectura direccional clara pero se prueba igual
                pass
            tr = (d.date <= cut).to_numpy(); te = ~tr
            A, B = reg(x[tr], y[tr]), reg(x[te], y[te])
            if A and B: tests.append({"feature": f, "target": tgt, "disc": A, "conf": B})
    if not tests: return {"n_games": int(len(d)), "tests": 0, "survivors": []}
    keep = bh([t["disc"]["p"] for t in tests])
    surv = [t for t, k in zip(tests, keep) if k and np.sign(t["conf"]["slope"]) == np.sign(t["disc"]["slope"]) and t["conf"]["p"] < .05]
    top = sorted(tests, key=lambda t: t["disc"]["p"])[:3]
    return {"n_games": int(len(d)), "tests": len(tests), "pasa_BH_descubrimiento": int(keep.sum()), "confirman": surv,
            "mas_cercanos": [{"feature": t["feature"], "target": t["target"], "p_desc": round(t["disc"]["p"], 4), "p_conf": round(t["conf"]["p"], 4), "slope_desc": round(t["disc"]["slope"], 4), "slope_conf": round(t["conf"]["slope"], 4)} for t in top]}


if __name__ == "__main__":
    out = {}
    for sp in (sys.argv[1:] or SPORTS):
        try:
            out[sp] = scan(sp)
        except Exception as e:
            out[sp] = {"error": repr(e)[:200]}
        print(sp, json.dumps(out[sp], ensure_ascii=False)[:900], flush=True)
    (D / "niche_stats_scan.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
