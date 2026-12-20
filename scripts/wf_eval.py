#!/usr/bin/env python3
"""wf_eval.py: evalua el backtest walk-forward (data/wf_2024.jsonl, wf_2025.jsonl). Decide CON DATOS:
  1) peso del simulador vs la linea de cierre para MARGEN, TOTAL y P(gana) (MAE / Brier / logloss, validacion cruzada por semana)
  2) sesgo del simulador (margen y total) y si una correccion lineal mejora
  3) calibracion de la DISTRIBUCION (cobertura de intervalos 50/80/90% y PIT) del simulador solo y centrado en el mercado -> importa para lineas alternas
  4) tasa de OT simulada vs real, y estabilidad Monte Carlo (error estandar de P(gana))
Salida: data/wf_eval.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent.parent / "data"


def load():
    rows = []
    for y in (2024, 2025):
        f = D / f"wf_{y}.jsonl"
        if f.exists(): rows += [json.loads(l) for l in f.open()]
    return pd.DataFrame(rows)


def devig(ml_h, ml_a):
    def p(o): return 100 / (o + 100) if o > 0 else -o / (-o + 100)
    qh, qa = p(ml_h), p(ml_a); lo, hi = .3, 3.
    for _ in range(50):
        k = (lo + hi) / 2; lo, hi = (k, hi) if qh ** k + qa ** k > 1 else (lo, k)
    return qh ** k / (qh ** k + qa ** k)


def main():
    d = load(); d = d.dropna(subset=["ml_home", "ml_away"]).reset_index(drop=True); n = len(d)
    if n < 40: print("pocos juegos:", n); return
    d["p_mkt"] = [devig(a, b) for a, b in zip(d.ml_home, d.ml_away)]; y = (d.margin_real > 0).astype(float) + 0.5 * (d.margin_real == 0)
    out = {"n_juegos": int(n), "por_temporada": d.groupby("season").size().to_dict()}
    ws = [0, .05, .1, .15, .2, .3, .4, .5, 1.0]
    mae = lambda e: float(np.mean(np.abs(e)))
    out["margen_MAE"] = {str(w): round(mae(d.margin_real - ((1 - w) * d.spread + w * d.sim_margin)), 3) for w in ws}
    out["total_MAE"] = {str(w): round(mae(d.total_real - ((1 - w) * d.total + w * d.sim_total)), 3) for w in ws}
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    br, ll = {}, {}
    for w in ws:
        p = 1 / (1 + np.exp(-((1 - w) * lg(d.p_mkt) + w * lg(d.sim_p_home)))); br[str(w)] = round(float(np.mean((p - y) ** 2)), 5); ll[str(w)] = round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5)
    out["pwin_Brier"], out["pwin_logloss"] = br, ll
    out["sesgo"] = {"margen_sim_menos_linea": round(float((d.sim_margin - d.spread).mean()), 3), "total_sim_menos_linea": round(float((d.sim_total - d.total).mean()), 3), "total_real_menos_linea": round(float((d.total_real - d.total).mean()), 3),
                    "total_real_menos_sim": round(float((d.total_real - d.sim_total).mean()), 3), "margen_real_menos_linea": round(float((d.margin_real - d.spread).mean()), 3)}
    # regresion: real ~ a + b*linea + c*sim (validacion cruzada por semana)
    def cv(target, line, sim):
        X = np.c_[np.ones(n), d[line], d[sim]]; yy = d[target].to_numpy(float); err_line, err_reg = [], []
        for wk in sorted(d.week.unique()):
            te = (d.week == wk).to_numpy(); tr = ~te
            if tr.sum() < 30: continue
            b = np.linalg.lstsq(X[tr], yy[tr], rcond=None)[0]; err_reg += list(np.abs(yy[te] - X[te] @ b)); err_line += list(np.abs(yy[te] - d[line].to_numpy(float)[te]))
        b = np.linalg.lstsq(X, yy, rcond=None)[0]; return {"coef_const_linea_sim": [round(float(v), 3) for v in b], "MAE_cv_regresion": round(float(np.mean(err_reg)), 3), "MAE_cv_linea": round(float(np.mean(err_line)), 3)}
    out["regresion_margen"] = cv("margin_real", "spread", "sim_margin"); out["regresion_total"] = cv("total_real", "total", "sim_total")
    # calibracion de distribucion: cobertura de intervalos con los cuantiles del simulador (1,3,..,99%)
    qs = np.arange(1, 100, 2)
    def cover(center_shift, key, real, mkt):
        res = {}
        for lo_, hi_ in ((25, 75), (10, 90), (5, 95)):
            li, hi_i = list(qs).index(lo_ + 0) if (lo_ in qs) else None, None
        return res
    def cov(key, real, shift):
        out_ = {}
        for lo_p, hi_p in ((26, 74), (11, 89), (5, 95)):          # 49%, 79%, 91% (cuantiles disponibles impares)
            i0, i1 = int(np.argmin(np.abs(qs - lo_p))), int(np.argmin(np.abs(qs - hi_p))); hits = []
            for r, s in zip(d.itertuples(), shift):
                Q = np.array(getattr(r, key)); hits.append(Q[i0] + s <= getattr(r, real) <= Q[i1] + s)
            out_[f"{qs[i0]}-{qs[i1]}%"] = round(float(np.mean(hits)), 3)
        return out_
    out["cobertura_margen_sim_puro"] = cov("margin_q", "margin_real", np.zeros(n)); out["cobertura_margen_centrado_mercado"] = cov("margin_q", "margin_real", (d.spread - d.sim_margin).to_numpy())
    out["cobertura_total_sim_puro"] = cov("total_q", "total_real", np.zeros(n)); out["cobertura_total_centrado_mercado"] = cov("total_q", "total_real", (d.total - d.sim_total).to_numpy())
    out["sd_margen"] = {"sim_medio": round(float(d.margin_sd.mean()), 2), "real_vs_linea": round(float((d.margin_real - d.spread).std()), 2)}; out["sd_total"] = {"sim_medio": round(float(d.total_sd.mean()), 2), "real_vs_linea": round(float((d.total_real - d.total).std()), 2)}
    # "real" OT rate: wf_*.jsonl never recorded whether the real game went to OT (only margin/total), and abs(margin) is never
    # negative, so a prior `np.mean(np.abs(d.margin_real) < 0)` silently reported 0.0 for every run instead of the true rate.
    out["OT"] = {"sim": round(float(d.ot_rate.mean()), 4), "real": None}
    out["MC_error_estandar_Pgana_pp"] = round(float(100 * np.mean(np.sqrt(d.sim_p_home * (1 - d.sim_p_home) / d.n))), 2)
    # apuestas con el edge del simulador (esperado ~50%)
    e = d.sim_margin - d.spread; big = e.abs() > 3; cov_ = np.where(e > 0, d.margin_real - d.spread > 0, d.margin_real - d.spread < 0)[big.to_numpy()]
    out["ATS_edge_sim_mayor_3pts"] = {"n": int(big.sum()), "acierto": round(float(np.mean(cov_)), 3) if big.sum() else None}
    (D / "wf_eval.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
