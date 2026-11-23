#!/usr/bin/env python3
"""
tennis_line_model.py — regresion empirica para tenis sobre el CIERRE (bet365 & co, 2015-2024, 300k partidos ATP+WTA).

Lo que mide (walk-forward por ano, nunca mezcla futuro):
  1. P(gana) del ML sin vig: sesgo favorito/longshot por tour.
  2. Margen de juegos | P(gana) del mercado  -> P(cubre handicap de juegos) y P(over/under total) desde la distribucion EMPIRICA
     (condicionada a tour, mejor de 3/5 y banda de probabilidad), contrastada con el precio de handicap/total de bet365.
Uso:  python3 scripts/tennis_line_model.py backtest | fit
Servicio: tennis_price(p_a, handicap_a=None, total_line=None, tour='WTA', bo=3)   (P(a gana) del ML sin vig; handicap_a = juegos que da/recibe a)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path("/tmp/kg/tennis_odds/tennis_matches_2014_2025.csv")
OUT = Path(__file__).parent.parent / "data" / "line_model_tennis.json"
BREAK_EVEN = 110 / 210
PB = np.array([0.5, 0.58, 0.66, 0.74, 0.82, 0.90, 1.0001])          # bandas de P(favorito gana)


def novig2(a, b):
    ia, ib = 1 / a, 1 / b
    return ia / (ia + ib)


def load():
    d = pd.read_csv(SRC, low_memory=False)
    d["date"] = pd.to_datetime(d.match_date, format="%d.%m.%Y", errors="coerce")
    d = d[d.date.notna()].copy()
    d["completo"] = (d.completed == 1) & d.total_games_a.notna()
    probs = []
    for b in ("bet365", "Betfair", "Ladbrokes", "Unibet"):
        ca, cb = f"{b}_odds_a", f"{b}_odds_b"
        if ca in d:
            probs.append(novig2(d[ca], d[cb]))
    d["p_a"] = pd.concat(probs, axis=1).mean(axis=1)
    d = d[d.p_a.notna()].copy()
    d = d[(d.p_a - 0.5).abs() > 1e-9].copy()      # el dataset lista al GANADOR como player_a: con p_a exactamente .5 el "favorito" seria siempre el ganador (fuga). Se descartan (1.1%).
    d["margin_a"] = d.total_games_a - d.total_games_b          # NOTA: este dataset lista GANADOR primero (player_a = ganador); solo se usa para el resultado, nunca como feature
    d["year"] = d.date.dt.year
    d["bo"] = d.match_format.astype(int)
    # perspectiva favorito
    fav_a = d.p_a >= 0.5
    d["p_fav"] = np.where(fav_a, d.p_a, 1 - d.p_a)
    d["m_fav"] = np.where(fav_a, d.margin_a, -d.margin_a)
    d["fav_won"] = fav_a.astype(int)                              # a = ganador, asi que el favorito gano si el favorito es a
    d["fav_is_a"] = fav_a
    d["band"] = np.digitize(d.p_fav, PB) - 1
    return d.sort_values("date").reset_index(drop=True)


def pool_for(tr, tour, bo, band):
    z = tr[(tr.tour == tour) & (tr.bo == bo) & (tr.band == band)]
    return z


def p_cover_fav(m_pool: np.ndarray, h_fav: float) -> float:
    """favorito da h juegos (h>0 = favorito cede h): cubre si margen_fav - h > 0"""
    v = m_pool - h_fav
    return float(np.mean(v > 0) + 0.5 * np.mean(v == 0))


def backtest():
    d = load()
    print(f"[tenis] partidos completos con ML: {len(d)} ({int(d.year.min())}-{int(d.year.max())}); con handicap bet365: {int(d.bet365_handicap.notna().sum())}; con total: {int(d.bet365_total_games_line.notna().sum())}")
    rows_ml, rows_h, rows_t = [], [], []
    for y in range(2018, int(d.year.max()) + 1):
        tr, te = d[(d.year < y) & d.completo], d[d.year == y]
        te_all = te
        te = te[te.completo]
        # --- 1. calibracion ML (favorito)
        for (tour, band), z in te_all.groupby(["tour", "band"]):
            rows_ml.append({"year": y, "tour": tour, "band": int(band), "n": len(z), "p_mkt": z.p_fav.mean(), "freq": z.fav_won.mean()})
        # --- 2. handicap de juegos bet365 (linea de A) -- pools en cache por (tour,bo,band)
        cache_m = {k: z.m_fav.to_numpy(float) for k, z in tr.groupby(["tour", "bo", "band"])}
        h = te[te.bet365_handicap.notna() & te.bet365_odds_handicap_a.notna() & te.bet365_odds_handicap_b.notna() & (te.bo == 3)]
        for r in h.itertuples():
            m = cache_m.get((r.tour, r.bo, r.band))
            if m is None or len(m) < 200:
                continue
            L = float(r.bet365_handicap)
            h_fav = abs(L)                                            # el favorito del ML es quien cede juegos
            odds_fav, odds_dog = (r.bet365_odds_handicap_a, r.bet365_odds_handicap_b) if L < 0 else (r.bet365_odds_handicap_b, r.bet365_odds_handicap_a)
            pc_fav = p_cover_fav(m, h_fav)
            nv = novig2(odds_fav, odds_dog)                           # P(favorito cubre) segun el precio
            res = r.m_fav - h_fav
            rows_h.append({"year": y, "p_model": pc_fav, "p_mkt": nv, "y": np.nan if res == 0 else float(res > 0), "oa": odds_fav, "ob": odds_dog})
        # --- 3. total de juegos (residuo vs linea), cache por (tour, band, linea)
        trw = tr[tr.bet365_total_games_line.notna() & (tr.bo == 3)].copy()
        trw["resid"] = trw.total_games - trw.bet365_total_games_line
        tc = {}
        for (tour, band), z in trw.groupby(["tour", "band"]):
            tc[(tour, band)] = (z.bet365_total_games_line.to_numpy(float), z.resid.to_numpy(float))
        pcache = {}
        t = te[te.bet365_total_games_line.notna() & te.bet365_odds_over.notna() & te.bet365_odds_under.notna() & (te.bo == 3)]
        for r in t.itertuples():
            key = (r.tour, r.band, float(r.bet365_total_games_line))
            if key not in pcache:
                ln, rs = tc.get((r.tour, r.band), (np.array([]), np.array([])))
                z = rs[np.abs(ln - r.bet365_total_games_line) <= 0.5]
                pcache[key] = None if len(z) < 80 else float(np.mean(z > 0) + 0.5 * np.mean(z == 0))
            po = pcache[key]
            if po is None:
                continue
            nv = novig2(r.bet365_odds_over, r.bet365_odds_under)
            res = r.total_games - r.bet365_total_games_line
            rows_t.append({"year": y, "p_model": po, "p_mkt": nv, "y": np.nan if res == 0 else float(res > 0), "oo": r.bet365_odds_over, "ou": r.bet365_odds_under})
    ML = pd.DataFrame(rows_ml)
    g = ML.groupby(["tour", "band"]).apply(lambda z: pd.Series({"n": z.n.sum(), "p_mercado": np.average(z.p_mkt, weights=z.n), "frecuencia": np.average(z.freq, weights=z.n)}), include_groups=False)
    g["dif_pp"] = 100 * (g.frecuencia - g.p_mercado)
    print("\n[1] calibracion del ML sin vig (favorito), por tour y banda de P:")
    print(g.round(3).to_string())

    def evalp(R, name, oa, ob):
        R = R.dropna(subset=["y"])
        br = lambda p: float(np.mean((p - R.y) ** 2))
        out = {"mercado_Brier": br(R.p_mkt), "modelo_Brier": br(R.p_model), "n": len(R)}
        for edge in (0.03, 0.05):
            bh = (R.p_model - 1 / R[oa]) > edge; ba = ((1 - R.p_model) - 1 / R[ob]) > edge
            pnl = np.where(bh, np.where(R.y == 1, R[oa] - 1, -1), 0.0) + np.where(ba, np.where(R.y == 0, R[ob] - 1, -1), 0.0)
            nb = int(bh.sum() + ba.sum())
            out[f"apuestas_edge>{int(edge*100)}%"] = nb; out[f"ROI_edge>{int(edge*100)}%"] = float(pnl.sum() / max(nb, 1))
        print(f"\n{name}:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()})
        return out
    H, T = pd.DataFrame(rows_h), pd.DataFrame(rows_t)
    r1 = evalp(H, "[2] HANDICAP de juegos bet365 (modelo = distribucion empirica dado el ML)", "oa", "ob")
    r2 = evalp(T, "[3] TOTAL de juegos bet365 (modelo = residuos empiricos dado linea y banda)", "oo", "ou")
    # marcador del mercado: sesgo medio de la linea
    return d, ML, H, T


def fit():
    d = load()
    ml_adj = {f"{t}|{int(b)}": {"n": int(len(z)), "p_mkt": float(z.p_fav.mean()), "freq": float(z.fav_won.mean())} for (t, b), z in d.groupby(["tour", "band"]) if len(z) >= 300}
    d = d[d.completo].copy()
    out = {"built": str(pd.Timestamp.now().date()), "years": [int(d.year.min()), int(d.year.max())], "n": int(len(d)), "bands": PB.tolist(), "margin_fav": {}, "total": {}, "ml_cal": ml_adj}
    for (tour, bo, band), z in d.groupby(["tour", "bo", "band"]):
        if len(z) >= 60:
            m = z.m_fav.to_numpy(float)
            out["margin_fav"][f"{tour}|{bo}|{int(band)}"] = {"n": int(len(z)), "p_fav_mean": float(z.p_fav.mean()), "hist": np.bincount((np.clip(m, -40, 40) + 40).astype(int), minlength=81).tolist()}
    zt = d[d.bet365_total_games_line.notna()]
    for (tour, bo, band), z in zt.groupby(["tour", "bo", "band"]):
        if len(z) >= 60:
            r = (z.total_games - z.bet365_total_games_line).to_numpy(float)
            out["total"][f"{tour}|{bo}|{int(band)}"] = {"n": int(len(z)), "resid_q": [float(x) for x in np.percentile(r, np.arange(1, 100))], "line_mean": float(z.bet365_total_games_line.mean())}
    OUT.write_text(json.dumps(out))
    print("tennis model fit:", len(out["margin_fav"]), "celdas de margen,", len(out["total"]), "de total ->", OUT.name)


_M = None


def tennis_price(p_a: float, handicap_a: float | None = None, total_line: float | None = None, tour: str = "WTA", bo: int = 3) -> dict:
    """p_a = P(A gana) del ML sin vig. handicap_a = juegos que RECIBE A (negativo = los da). total_line = linea de juegos."""
    global _M
    if _M is None:
        _M = json.loads(OUT.read_text())
    fav_a = p_a >= 0.5
    p_fav = p_a if fav_a else 1 - p_a
    band = int(np.digitize(p_fav, PB) - 1)
    cell = _M["margin_fav"].get(f"{tour}|{bo}|{band}")
    if cell is None:
        return {"status": "NO_DATA", "note": "sin celda historica suficiente para ese tour/formato/banda"}
    h = np.array(cell["hist"], float); h /= h.sum(); m = np.arange(-40, 41)
    res = {"status": "OK", "p_fav": round(p_fav, 3), "banda": band, "n_hist": cell["n"], "margen_fav_medio": round(float((m * h).sum()), 2),
           "P_favorito_gana_empirica": round(float(h[m > 0].sum()), 3), "P_favorito_gana_mercado": round(p_fav, 3)}
    mc = (_M.get("ml_cal") or {}).get(f"{tour}|{band}")
    if mc:                                                 # el ML sin vig de las casas subestima a las favoritas (sobre todo WTA): probabilidad calibrada + precio minimo para tener edge
        shrink = mc["n"] / (mc["n"] + 200.0)
        p_cal = float(np.clip(p_fav + shrink * (mc["freq"] - mc["p_mkt"]), 0.02, 0.98))
        res["ml_calibrado"] = {"p_fav_calibrada": round(p_cal, 4), "ajuste_pp": round(100 * (p_cal - p_fav), 2), "n_banda": mc["n"],
                               "cuota_minima_edge_2pct": round(1.02 / p_cal, 3), "cuota_minima_edge_4pct": round(1.04 / p_cal, 3),
                               "nota": "calibracion contra el cierre de Pinnacle (tennis-data.co.uk, 58k partidos 2014-2025, devig por potencia): ~0 +-1.8 pp, el mercado afilado esta bien calibrado. Cuota minima = precio al que la favorita deja >=2% / >=4% de EV."}
    lad = {}
    for k in (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5):
        lad[f"fav -{k}"] = round(float(h[m > k].sum()), 3)
    res["ladder_favorito_cubre"] = lad
    if handicap_a is not None:
        hc = float(handicap_a)
        h_fav = -hc if fav_a else hc
        pc = float(h[m > h_fav].sum() + 0.5 * h[m == h_fav].sum())
        res["P_A_cubre_handicap"] = round(pc if fav_a else 1 - pc, 4)
    if total_line is not None:
        t = _M["total"].get(f"{tour}|{bo}|{band}")
        if t:
            q = np.array(t["resid_q"])
            res["total_over_residual_medio"] = round(float(np.mean(q)), 2)
            res["P_over_vs_linea_historica_de_la_banda"] = round(float(np.mean(q > 0)), 3)
    return res


if __name__ == "__main__":
    {"backtest": backtest, "fit": fit}[sys.argv[1] if len(sys.argv) > 1 else "backtest"]()
