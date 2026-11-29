#!/usr/bin/env python3
"""
nfl_board.py — HOJA DE PRECIOS JUSTOS de la jornada NFL: para cada juego, la probabilidad y la CUOTA JUSTA de cada linea alterna (spread, ML, total).
Uso: abres Stake, ves que la linea alterna JAX -5.5 paga 1.59, y comparas contra la cuota justa de esta hoja; si tu cuota < justa, pagas de mas.
Motor: mercado ESPN (linea/total actuales) + motor calibrado line-model v2 (numeros clave, sd heterocedastico) y, opcional, 15% del simulador drive por drive.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import line_model_service as lm
import nfl_fair as nf
import nfl_ticket as nt
import nfl_sim_service as ns

_CACHE: dict = {}


def _cover(pmf, home_side, h):
    return nt.cover_prob(pmf, home_side, h)


def game_sheet(h: str, a: str, hs: float, total, sim_pmf=None, w_sim: float | None = None) -> dict:
    w_sim = nt.W_SIM if w_sim is None else w_sim                    # un solo peso para todo el motor (nfl_ticket.W_SIM, validado walk-forward)
    mk = nt.market_pmf(hs, total=total)
    pmf = {m: (1 - w_sim) * p + w_sim * sim_pmf.get(m, 0.0) for m, p in mk.items()} if sim_pmf else mk
    rows = []
    for d in (-6, -4.5, -3.5, -3, -2.5, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2.5, 3, 3.5, 4.5, 6):
        line_h = hs + d                      # handicap del local
        (pw_h, pp_h), (pw_a, pp_a) = nt.cover_probs(pmf, True, line_h), nt.cover_probs(pmf, False, -line_h)
        p = pw_h + 0.5 * pp_h; q = pw_a + 0.5 * pp_a
        if p > 0.03 and q > 0.03:
            # cuota justa = (1 - P(push)) / P(gana): en lineas enteras Stake REEMBOLSA el push, no lo paga como media victoria (1/p subestimaba la cuota justa ~1-4%)
            rows.append({"local": f"{h} {line_h:+g}", "p_local": round(p, 4), "cuota_justa_local": nt.fair_odds(pw_h, pp_h), "visita": f"{a} {-line_h:+g}", "p_visita": round(q, 4), "cuota_justa_visita": nt.fair_odds(pw_a, pp_a),
                         "p_push": round(pp_h, 4), "es_linea_de_mercado": d == 0})
    pw = _cover(pmf, True, 0.0)
    V = lm._nfl_v2()
    if V:                                                    # recalibracion Platt del P(gana) (validada walk-forward: deciles dentro de 3.9 pp)
        lg = np.log(np.clip(pw, 1e-4, 1 - 1e-4) / (1 - np.clip(pw, 1e-4, 1 - 1e-4)))
        pw = float(1 / (1 + np.exp(-(V["platt"]["a"] * lg + V["platt"]["b"]))))
    out = {"juego": f"{a} @ {h}", "mercado_local": hs, "total": total, "ml": {"p_local": round(pw, 4), "cuota_justa_local": round(1 / pw, 2), "p_visita": round(1 - pw, 4), "cuota_justa_visita": round(1 / (1 - pw), 2)},
           "spreads": rows}
    if total is not None:
        fair, M = nt._fair_params(), lm._model("nfl")
        if fair or M:
            if fair:                                             # exact distribution (nfl_fair); weights replace the old resampled pool
                grid = nf.TOTALS; tp = nf.distributions(fair, -hs, total)[1][0]
            else:
                grid = total + lm._pool(M["res_t"], M["res_t_ou"], total, 700); tp = np.full(len(grid), 1 / len(grid))
            def _tot_row(L):
                po, pu, pp = float(tp[grid > L].sum()), float(tp[grid < L].sum()), float(tp[grid == L].sum())     # push exacto (linea entera): reembolso, no media victoria
                return {"linea": L, "p_over": round(po + 0.5 * pp, 4), "cuota_justa_over": nt.fair_odds(max(po, 1e-6), pp), "p_under": round(pu + 0.5 * pp, 4), "cuota_justa_under": nt.fair_odds(max(pu, 1e-6), pp), "p_push": round(pp, 4)}
            out["totales"] = [_tot_row(L) for L in [total + d for d in (-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6)]]
    return out


def _sim_one(args):
    """top-level para ProcessPoolExecutor (macOS usa spawn): simula un juego y devuelve solo lo necesario."""
    h, a, n = args
    import nfl_sim_service as _ns
    r = _ns.simulate_matchup(h, a, n=n)
    if r.get("status") != "OK":
        return (h, a, None)
    return (h, a, {"pmf": {int(k): v for k, v in r["margin_pmf"].items()}, "info": {"margen_medio_local": r["margin_home_minus_away"]["mean"], "total_medio": r["total"]["mean"],
                                                                                      "p_local_gana": r["p_home_win"], "qbs": {k: v.get("name") for k, v in r["qbs"].items()}}})


def board(use_sim: bool = True, n_sim: int = 1500, ttl: int = 900) -> dict:
    key = (use_sim, n_sim)
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    lines = nt.espn_lines()
    todo = [(h, a) for (h, a), info in lines.items() if info["state"] == "pre" and info["home_spread"] is not None]
    sims = {}
    if use_sim and todo:
        from concurrent.futures import ProcessPoolExecutor
        try:
            with ProcessPoolExecutor(max_workers=min(6, len(todo))) as ex:
                for h, a, r in ex.map(_sim_one, [(h, a, n_sim) for h, a in todo]):
                    sims[(h, a)] = r
        except Exception:
            sims = {}
    opens = {}
    try:
        import daily_brief as db
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            for (h, a), o in zip(todo, ex.map(lambda ha: db.open_close("football/nfl", lines[ha]["event_id"]), todo)):
                opens[(h, a)] = o
    except Exception:
        pass
    games = []
    for (h, a), info in sorted(lines.items(), key=lambda kv: kv[1]["kickoff"]):
        if info["state"] != "pre" or info["home_spread"] is None:
            continue
        r = sims.get((h, a))
        sim_pmf, sim_info = (r["pmf"], r["info"]) if r else (None, None)
        g = game_sheet(h, a, info["home_spread"], info["total"], sim_pmf)
        g["kickoff"] = info["kickoff"]; g["sim"] = sim_info
        o = opens.get((h, a))
        if o:
            g["apertura_local"] = o["open"]; g["movimiento"] = round(info["home_spread"] - o["open"], 1)
        games.append(g)
    out = {"generado": time.strftime("%Y-%m-%d %H:%M:%S"), "n_juegos": len(games), "mezcla": (f"{(1 - nt.W_SIM) * 100:.0f}% mercado / {nt.W_SIM * 100:.0f}% simulador" if use_sim and nt.W_SIM > 0 else "solo mercado (peso del simulador 0: no mejora al cierre; solo informa QB/lesiones)"), "juegos": games}
    _CACHE[key] = (time.time(), out)
    return out


if __name__ == "__main__":
    b = board(use_sim="--nosim" not in sys.argv)
    print(json.dumps({"n": b["n_juegos"], "primero": b["juegos"][0] if b["juegos"] else None}, indent=1)[:2500])
