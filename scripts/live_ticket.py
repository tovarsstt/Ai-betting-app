#!/usr/bin/env python3
"""live_ticket.py: pega tu ticket NFL (texto de Stake) y lo re-calcula EN VIVO con marcador y reloj reales.
Por pierna: terminada -> resultado exacto; en juego -> simulador drive por drive que CONTINUA desde el marcador (nfl_live) y, como segunda opinion independiente,
la aproximacion analitica N(f*mu_pre, 13.2*sqrt(f)); no empezada -> probabilidad de mercado pregame.
Matematica: P(ticket) = producto de piernas (juegos distintos son independientes). Spread y TOTAL del mismo juego: corr(margen-spread, total-linea)=0.034 medido, asi que se multiplican (SGP spread+total); dos spreads del mismo juego se avisan.
Totales en vivo: total final ~ N(total_en_vivo_DK, 13.5*sqrt(f)), 85% mercado + 15% simulador (arreglo T).
Incertidumbre: error Monte Carlo por pierna se = sqrt(p(1-p)/n); el IC90 del ticket usa el metodo delta sobre log P (varianza relativa = suma de (se_i/p_i)^2).
Alerta 'discrepan' si simulador y analitico difieren > 8 pp en una pierna. Totales (mas/menos) en vivo no estan soportados todavia: se dicen, no se adivinan."""
from __future__ import annotations
import sys
from math import sqrt
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


W_MKT = 0.85
def w_mkt(f: float) -> float:
    """Peso del componente de MERCADO (normal alrededor de la linea en vivo). Con mucho tiempo (f >= 0.25) es 0.85 como pre-juego. Al acercarse el final la normal de sd pequena deja de representar
    el juego (no sabe de posesion, down, yarda ni de que los puntos llegan de 3 en 3 y 7 en 7) y el simulador con la jugada real pasa a mandar: baja linealmente hasta 0.15 en f = 0.
    HEURISTICA razonada (el sesgo de fuerza de equipos del simulador pesa ~f; el error de la normal crece cuando f -> 0): se valida con data/live_snapshots.jsonl cuando haya juegos terminados."""
    return 0.85 - 0.70 * (1 - min(max(f, 0.0) / 0.25, 1.0))


MODEL_SE = 0.03   # error de calibracion por pierna (lineas alternas max 1.5 pp, deciles hasta ~4 pp): la incertidumbre del MODELO, no solo la de la simulacion


LOG = Path(__file__).resolve().parent.parent / "data" / "ticket_log.jsonl"


def log_snapshot(P: dict, legs: list, out: dict) -> str:
    """Guarda cada analisis (ticket, probabilidades por pierna, marcador) para compararlo despues con el resultado real (ver ticket_settle.py). El id es estable: mismo ticket = mismo id."""
    import hashlib, json, time
    tid = hashlib.sha1(json.dumps([[l["team"], l["opp"], l["home"], l["kind"], l["line"], l["odds"]] for l in legs] + [P.get("stake"), P.get("payout")]).encode()).hexdigest()[:10]
    fechas = [g.get("date") for g in P["legs"]]
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": tid, "stake": P.get("stake"), "payout": P.get("payout"), "P_ticket": out["P_ticket"],
           "legs": [{**{k: l[k] for k in ("team", "opp", "home", "kind", "line", "odds")}, "date": fechas[i] if i < len(fechas) else None, "p": x.get("p"), "p_analitica": x.get("p_analitica"),
                     "p_simulador": x.get("p_simulador"), "marcador": x.get("marcador"), "estado": x.get("estado") or x.get("nota")} for i, (l, x) in enumerate(zip(legs, out["piernas"]))]}
    with LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return tid


def _total_leg(g: dict, lines: dict, st: dict, n: int) -> dict:
    """Pierna Mas/Menos de un total. Juego terminado -> exacto; en curso -> total en vivo de DK (ESPN core) + 15% simulador; no empezado -> total de mercado pregame."""
    import numpy as np, nfl_live as L, nfl_sim_service as ns
    from math import sqrt
    h, a = ns.team_code(g.get("first_listed") or ""), ns.team_code(g.get("second_listed") or "")
    over = g["team"].startswith("m") and "m\u00e1s" in g["team"] or g["team"].startswith("over")
    line, odds = float(g["line"]), g["odds"]
    r = {"leg": f"{'Mas' if over else 'Menos'} de {line:g}", "game": f"{a} @ {h}", "odds": odds, "total_leg": True}
    s = st.get((h, a))
    if not (h and a and s):
        r["nota"] = "juego no encontrado en la cartelera"; r["p"] = None; return r
    cur = s["score"][0] + s["score"][1]
    r["marcador"] = f"{a} {s['score'][1]} - {h} {s['score'][0]}"; r["estado"] = s["detail"]
    pick = (lambda x: x) if over else (lambda x: 1 - x)
    if s["state"] == "post":
        r["p"] = r["p_analitica"] = float(pick(float(cur > line))) if cur != line else 0.5; r["nota"] = "terminado"; return r
    if s["state"] == "in":
        f = s["gsec"] / 3600; sd = 13.5 * sqrt(max(f, 1e-6))
        ev = (lines.get((h, a)) or {}).get("event_id"); lm = L.live_market(ev)
        tot = (lm or {}).get("total") or (lines.get((h, a)) or {}).get("total")
        sim = L._sim((h, a, n, L.sim_start(s)))[2]
        ps = pick(float(np.mean(sim[1] > line))) if sim is not None else None
        if tot is None:                                       # sin total de mercado en vivo (ESPN lo retira al final): solo el simulador con la jugada real
            if ps is None:
                r["p"] = None; r["nota"] = "sin total de mercado y sin simulacion"; return r
            r.update({"p": round(ps, 4), "p_analitica": None, "p_simulador": round(ps, 4), "se_mc": round(sqrt(ps * (1 - ps) / n), 4), "en_juego": True, "nota": "solo simulador (sin total de mercado en vivo)"})
            return r
        mean = tot if (lm or {}).get("total") else cur + f * tot      # sin total en vivo, tot es el pregame: lo anotado + lo que falta
        pa = pick(1 - L.Phi((line - mean) / sd)); r["total_mercado_vivo" if (lm or {}).get("total") else "total_pregame"] = tot
        r.update({"p_analitica": round(pa, 4), "p_simulador": None if ps is None else round(ps, 4), "p": round(w_mkt(f) * pa + (1 - w_mkt(f)) * (ps if ps is not None else pa), 4), "peso_mercado": round(w_mkt(f), 2), "se_mc": 0.0 if ps is None else round((1 - w_mkt(f)) * sqrt(ps * (1 - ps) / n), 4), "en_juego": True})
        return r
    tot = (lines.get((h, a)) or {}).get("total")
    if tot is None:
        r["p"] = None; r["nota"] = "sin total de mercado"; return r
    r["p"] = r["p_analitica"] = round(pick(1 - L.Phi((line - tot) / 13.5)), 4); r["nota"] = "aun no empieza: total de mercado pregame, sd 13.5"
    return r


def analyze_text(text: str, n: int = 5000) -> dict:
    import ticket_parser as tp, nfl_sim_service as ns, nfl_live as L
    P = tp.parse(text)
    legs, bad, tot_legs = [], [], []
    for g in P["legs"]:
        h, a, t = ns.team_code(g.get("first_listed") or ""), ns.team_code(g.get("second_listed") or ""), ns.team_code(g["team"]) if g["kind"] != "total" else None
        if g["kind"] == "total":
            tot_legs.append(g); continue
        if not (h and a and t) or t not in (h, a):
            bad.append({"leg": g["team"], "motivo": "no se pudo mapear a equipos NFL"}); continue
        legs.append({"team": t, "opp": a if t == h else h, "home": h, "kind": g["kind"], "line": g["line"], "odds": g["odds"]})
    if not legs and not tot_legs:
        if bad and any("equipos NFL" in b.get("motivo", "") for b in bad):      # no son equipos NFL: probar college football
            try:
                import cfb_live
                r = cfb_live.analyze_text(text)
                if r.get("status") == "OK" and any(x.get("p") is not None for x in r["piernas"]):
                    t0 = (r["tickets"] or [{}])[0]
                    return {"status": "OK", "deporte": "cfb", "piernas": r["piernas"], "P_ticket": t0.get("P_ticket"), "P_ticket_IC90": t0.get("P_ticket_IC90", [None, None]), "cuota": t0.get("cuota"),
                            "stake": t0.get("stake"), "payout": t0.get("payout"), "EV_$": t0.get("EV_$"), "metodo": r["metodo"], "aviso": "; ".join(t0.get("notas", [])) or None, "no_soportadas": []}
            except Exception as e:
                bad.append({"leg": "college", "motivo": f"fallo cfb_live: {e!r}"[:120]})
        return {"status": "EMPTY", "no_soportadas": bad}
    games = [(l["home"], l["opp"] if l["team"] == l["home"] else l["team"]) for l in legs]
    dup = sorted({g for g in games if games.count(g) > 1})
    r = L.run(legs, n) if legs else {"piernas": [], "P_ticket_analitica": 1.0, "cuota": 1.0}
    if tot_legs:
        st, lines = L.states(), L.nt.espn_lines()
        for g in tot_legs:
            r["piernas"].append(_total_leg(g, lines, st, max(2000, n // 2)))
        import numpy as _np
        r["cuota"] = round(float(_np.prod([x["odds"] for x in r["piernas"]])), 2)
    rel2, P_t, P_sim_only, P_ana = 0.0, 1.0, 1.0, 1.0
    incompleto = False
    for x in r["piernas"]:
        p = x.get("p")
        if p is None:
            incompleto = True
            continue
        en_juego = "margen_final_esperado" in x
        if x.get("total_leg"):
            x.setdefault("se_mc", 0.0)
            if x.get("en_juego"):
                rel2 += (x["se_mc"] / max(x["p"], 1e-9)) ** 2
            if x["p"] not in (0.0, 1.0) and x.get("nota") != "terminado":
                rel2 += (MODEL_SE / max(x["p"], 1e-9)) ** 2
            P_t *= x["p"]; P_sim_only *= x.get("p_simulador") if x.get("p_simulador") is not None else x["p"]; P_ana *= x.get("p_analitica") if x.get("p_analitica") is not None else x["p"]
            continue
        if en_juego and x.get("p_analitica") is not None:
            # El simulador NO lee lineas y pierde contra el cierre (MAE 10.6 vs 9.9): igual que pre-juego se mezcla 85% mercado (analitica, que parte de la linea) + 15% simulador.
            x["p_simulador"] = p
            w = w_mkt(x.get("restante_seg", 3600) / 3600); x["peso_mercado"] = round(w, 2)
            x["p"] = round(w * x["p_analitica"] + (1 - w) * p, 4)
            x["se_mc"] = round((1 - w) * sqrt(p * (1 - p) / n), 4)
            if abs(p - x["p_analitica"]) > 0.08:
                x["discrepan"] = True
            rel2 += (x["se_mc"] / max(x["p"], 1e-9)) ** 2
        else:
            x["se_mc"] = 0.0
        if x["p"] not in (0.0, 1.0) and not str(x.get("nota", "")).startswith("terminado"):
            rel2 += (MODEL_SE / max(x["p"], 1e-9)) ** 2
        P_t *= x["p"]; P_sim_only *= p; P_ana *= x.get("p_analitica") if x.get("p_analitica") is not None else x["p"]
    P_t = None if incompleto else round(P_t, 4)
    half = 0.0 if incompleto else 1.645 * P_t * sqrt(rel2)
    out = {"status": "OK", "piernas": r["piernas"], "P_ticket": P_t, "P_ticket_solo_simulador": round(P_sim_only, 4), "P_ticket_analitica": round(P_ana, 4),
           "P_ticket_IC90": None if P_t is None else [round(max(P_t - half, 0), 4), round(min(P_t + half, 1), 4)], "nota_IC": "IC90 = error de simulacion + error de calibracion del modelo (3 pp por pierna no terminada)", "metodo": "mercado en vivo (normal) + simulador con la jugada real; el peso del simulador sube de 15% a 85% al acercarse el final",
           "cuota": r["cuota"], "no_soportadas": bad, "stake": P.get("stake"), "payout": P.get("payout")}
    if P_t is None:
        out["aviso_P"] = "Falta la probabilidad de al menos una pierna: no se calcula la del ticket (no se asume 100%)."
    elif P.get("stake") and P.get("payout"):
        out["EV_$"] = round(P_t * P["payout"] - P["stake"], 2)
        out["EV_$_IC90"] = [round(out["P_ticket_IC90"][0] * P["payout"] - P["stake"], 2), round(out["P_ticket_IC90"][1] * P["payout"] - P["stake"], 2)]
    if tot_legs:
        out["seguimiento"] = "no guardado: el liquidador aun no maneja piernas de totales (evita liquidar mal)"
    else:
      try:
        out["seguimiento"] = log_snapshot(P, legs, {**out, "piernas": [x for x in out["piernas"] if not x.get("total_leg")]})
      except Exception as e:
        out["seguimiento"] = f"no se pudo guardar: {e!r}"[:100]
    if dup:
        out["aviso"] = f"hay varias piernas del mismo juego {dup}: el producto asume independencia y puede estar mal"
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(analyze_text(sys.stdin.read()), ensure_ascii=False, indent=1))
