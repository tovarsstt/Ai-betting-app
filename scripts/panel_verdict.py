#!/usr/bin/env python3
"""panel_verdict.py: panel de 'agentes' especializados que miran UN ticket cada uno, en paralelo, y un juez que combina.
Idea tomada de openrig/Octop (varios agentes con rol fijo) pero sin LLM: cada agente es una funcion pura sobre el resultado del motor, asi es gratis,
determinista y auditable. Los agentes corren en hilos (el trabajo caro, la simulacion, ya se hizo una vez en analyze_any).

Agentes: precio, modelos, piernas, correlacion, frescura, historial. Cada uno devuelve {agente, estado: OK|WARN|BLOCK, nota}.
Juez: cualquier BLOCK -> PASAR; 2+ WARN -> RECORTAR; si no -> JUGAR. Nunca inventa probabilidades: solo lee las del motor.
Uso: python3 scripts/panel_verdict.py < ticket.txt"""
from __future__ import annotations
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for _p in (HERE.parent.parent.parent.parent / "scripts", HERE.parent / "scripts"):  # el linter vive en el repo base
    sys.path.append(str(_p))


def normalize(out: dict) -> dict:
    """Lleva la salida de cada deporte a una forma comun: legs [{juego, odds, p}], P, EV, IC."""
    s = out.get("sport")
    import ticket_parser as tp
    fechas = [tp.date_iso(l.get("date")) for l in (out.get("parseado") or {}).get("legs", [])]
    res = {"sport": s, "fechas": [f for f in fechas if f], "legs": [], "P": None, "P_mkt": None, "P_sim": None, "EV_pct": None, "EV_ic": None, "stake": None}
    if s == "nfl" and out.get("analisis"):
        a = out["analisis"]
        res["legs"] = [{"juego": l["game"], "odds": l["odds"], "p": l["p_final"]} for l in a["piernas"]]
        res.update(P=a.get("P_gana_ticket"), P_mkt=a.get("P_solo_mercado"), P_sim=a.get("P_solo_simulador"), EV_pct=a.get("EV_pct"), EV_ic=a.get("EV_pct_IC90"), stake=a.get("stake"))
    elif s in ("cfb", "nfl_multi") and out.get("piernas"):
        res["legs"] = [{"juego": l.get("juego"), "odds": l["odds"], "p": l["p"]} for l in out["piernas"]]
        res["multi"] = True
    elif s == "tennis":
        res["raw_tennis"] = True
        res["perfiles"] = out.get("perfiles", [])
    return res


def a_calendario(n):
    import datetime as dt
    hoy = dt.date.today().isoformat()
    if not n["fechas"]:
        return {"estado": "OK", "nota": "sin fecha en el ticket"}
    f = min(n["fechas"])
    if f < hoy:
        return {"estado": "BLOCK", "nota": f"el ticket es del {f}: el juego ya paso, el precio del motor no es pre-juego"}
    if f == hoy:
        return {"estado": "WARN", "nota": "juega hoy: confirma que no haya empezado (el motor usa lineas pre-juego)"}
    return {"estado": "OK", "nota": f"juega el {f}"}


def a_precio(n):
    ic, ev = n.get("EV_ic"), n.get("EV_pct")
    if ev is None:
        return {"estado": "OK", "nota": "sin EV agregado para este tipo de ticket (se revisan piernas)"}
    if ic and ic[1] < 0:
        return {"estado": "BLOCK", "nota": f"EV {ev}% y hasta el extremo optimista del IC90 ({ic[1]}%) es negativo: pagas de mas"}
    if ev < 0:
        return {"estado": "WARN", "nota": f"EV {ev}% (IC90 {ic}) cruza cero: no hay precio claro a tu favor"}
    return {"estado": "OK", "nota": f"EV {ev}% (IC90 {ic})"}


def a_modelos(n):
    pm, ps = n.get("P_mkt"), n.get("P_sim")
    if pm is None or ps is None:
        return {"estado": "OK", "nota": "un solo modelo disponible"}
    gap = abs(pm - ps)
    rel = gap / max(pm, ps, 1e-9)
    if rel > 0.25:
        return {"estado": "BLOCK", "nota": f"mercado {pm:.1%} vs simulador {ps:.1%}: desacuerdo grande (model_split), no se juega"}
    if rel > 0.10:
        return {"estado": "WARN", "nota": f"mercado {pm:.1%} vs simulador {ps:.1%}: desacuerdo moderado"}
    return {"estado": "OK", "nota": f"mercado {pm:.1%} y simulador {ps:.1%} coinciden"}


def a_piernas(n):
    legs = n["legs"]
    if not legs:
        return {"estado": "OK", "nota": "sin piernas legibles"}
    k = len(legs)
    chalk = [l for l in legs if l["odds"] < 1.50]
    soft = [l for l in legs if 1.50 <= l["odds"] < 1.90]
    notas, estado = [f"{k} piernas"], "OK"
    if k >= 5:
        estado = "BLOCK"; notas.append("5+ piernas: tu historial pierde dinero en esa forma")
    elif k == 4:
        estado = "WARN"; notas.append("4 piernas es el tope; 2-3 es lo que te ha dado ROI")
    if len(soft) > 1:
        estado = "BLOCK" if estado == "BLOCK" else "WARN"; notas.append(f"{len(soft)} favoritos suaves (1.50-1.90), maximo 1 por ticket")
    if chalk:
        notas.append(f"{len(chalk)} pierna(s) <1.50 (casi no pagan)")
    return {"estado": estado, "nota": "; ".join(notas)}


def a_correlacion(n):
    from collections import Counter
    c = Counter(l["juego"] for l in n["legs"] if l.get("juego"))
    rep = {g: v for g, v in c.items() if v > 1}
    if rep:
        return {"estado": "WARN", "nota": f"varias piernas del mismo juego {rep}: la conjunta NO es el producto, mira P del ticket completo"}
    return {"estado": "OK", "nota": "cada pierna en un juego distinto"}


def a_noticias(n):
    """Busca noticias de ultimas horas (lesiones/bajas) de cada juego con Agent-Reach+Exa. Solo contexto: avisa, no cambia probabilidades."""
    import datetime as dt, re
    juegos = sorted({l["juego"] for l in n["legs"] if l.get("juego")})[:4]
    if not juegos:
        return {"estado": "OK", "nota": "sin juegos para buscar"}
    import reach
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(juegos)) as ex:
        res = list(ex.map(lambda j: (j, reach.search(f"{j} NFL injury news ruled out questionable today", 3, "injuries and players ruled out in the last 24 hours")), juegos))
    hoy = dt.datetime.now(dt.timezone.utc).date().isoformat()
    flags = []
    for j, rs in res:
        for r in rs:
            if not r["fecha"].startswith(hoy):
                continue
            if re.search(r"ruled out|out for the|doubtful|concussion|leaves|exits|carted|unable to return|knocked out", r["titulo"] + " " + r["texto"][:300], re.I):
                flags.append(f"{j}: {r['titulo'][:90]}")
    if flags:
        return {"estado": "WARN", "nota": f"{len(flags)} noticia(s) de hoy sobre bajas: " + " | ".join(flags[:3])}
    return {"estado": "OK", "nota": f"sin bajas nuevas en la prensa de hoy ({len(juegos)} juego(s) revisados)"}


def a_perfil_nfl(n):
    """Contexto NFL (sede, descanso, QBs, estilo reciente). Informativo: nunca bloquea; avisa si falta algo o si hay QB suplente probable."""
    if n.get("sport") not in ("nfl", "nfl_multi"):
        return {"estado": "OK", "nota": "perfil NFL no aplica"}
    import nfl_profile
    notas, falt = [], []
    for j in sorted({l["juego"] for l in n["legs"] if l.get("juego")})[:4]:
        try:
            a, h = [x.strip() for x in j.split("@")]
            pf = nfl_profile.profile(h, a)
        except Exception as e:
            falt.append(f"{j}: {type(e).__name__}"); continue
        falt += pf.get("faltan", [])
        sede, qb = pf.get("sede", {}), pf.get("qb", {})
        notas.append(f"{j}: QB {qb.get('visita')} / {qb.get('local')}, techo {sede.get('techo')}, descanso {sede.get('descanso_visita')}/{sede.get('descanso_local')}")
    return {"estado": "WARN" if falt else "OK", "nota": "; ".join(notas)[:400] + (" | FALTAN: " + "; ".join(falt) if falt else "") + " (contexto, no edge)"}


def a_frescura(n):
    try:
        import claims_check
        rotas = [r["id"] for r in claims_check.check() if r["estado"] == "ROTA"]
        viejas = [r["id"] for r in claims_check.check() if r["estado"] == "VIEJA"]
    except Exception as e:
        return {"estado": "WARN", "nota": f"no pude revisar afirmaciones: {e!r}"[:120]}
    if rotas:
        return {"estado": "BLOCK", "nota": f"afirmaciones rotas: {rotas}. El motor cambio de opinion, revalida"}
    if viejas:
        return {"estado": "WARN", "nota": f"datos viejos: {viejas}"}
    return {"estado": "OK", "nota": "datos y afirmaciones al dia"}


def a_historial(n):
    legs = [{"decimal": l["odds"], "selection": str(l.get("juego"))} for l in n["legs"]]
    if not legs:
        return {"estado": "OK", "nota": "sin piernas"}
    saved = list(sys.path)          # slip_linter se pone a si mismo al FRENTE de sys.path (vive en el repo base): sin restaurar, los imports siguientes cargan copias viejas
    try:
        import slip_linter
        v = slip_linter.lint(legs)
    except Exception as e:
        return {"estado": "OK", "nota": f"linter no disponible ({type(e).__name__})"}
    finally:
        sys.path[:] = saved
    est = {"ACCEPT": "OK", "TRIM": "WARN", "REJECT": "BLOCK"}.get(v.status, "WARN")
    return {"estado": est, "nota": f"linter de tu historial: {v.status}; " + " | ".join(v.reasons[:2])}


AGENTES = {"calendario": a_calendario, "precio": a_precio, "modelos": a_modelos, "piernas": a_piernas, "correlacion": a_correlacion, "frescura": a_frescura, "noticias": a_noticias, "perfil_nfl": a_perfil_nfl, "historial": a_historial}


def panel_tenis(out: dict) -> dict:
    """Tenis: regla del usuario, SIEMPRE mirar sede, superficie, saque y breaks. Si falta algo se avisa; sin perfil no hay veredicto de JUGAR."""
    rs = []
    for pf in out.get("perfiles", []):
        falt = pf.get("faltan", [])
        sede = pf.get("sede")
        nota = f"{pf.get('partido')}: "
        if sede:
            nota += f"{sede['torneo_historial']} ({sede['surface']}, {'techado' if sede['indoor_share'] > .5 else 'aire libre'}, {sede['elevation_m']} m, velocidad pctl {sede['speed_pctl']}); "
        if pf.get("romper"):
            nota += f"romper A {pf['romper']['A_rompe_a_B_pct']}% / B {pf['romper']['B_rompe_a_A_pct']}%"
        rs.append({"agente": "perfil", "estado": "WARN" if falt else "OK", "nota": nota + (" | FALTAN: " + "; ".join(falt) if falt else "")})
    if not rs:
        rs.append({"agente": "perfil", "estado": "WARN", "nota": "sin perfil de partido"})
    return {"veredicto": "JUGAR" if all(r["estado"] == "OK" for r in rs) else "REVISAR_PERFIL", "agentes": rs, "sport": "tennis"}


def juez(rs: list[dict]) -> str:
    if any(r["estado"] == "BLOCK" for r in rs):
        return "PASAR"
    if sum(r["estado"] == "WARN" for r in rs) >= 2:
        return "RECORTAR"
    return "JUGAR"


def panel(out: dict) -> dict:
    n = normalize(out)
    if n.get("raw_tennis"):
        return panel_tenis(out)
    if not n["legs"]:
        return {"veredicto": "SIN_PANEL", "nota": "este tipo de ticket aun no tiene adaptador; usa el resultado del motor directo", "sport": n["sport"]}
    with ThreadPoolExecutor(max_workers=len(AGENTES)) as ex:
        futs = {k: ex.submit(f, n) for k, f in AGENTES.items()}
        rs = []
        for k, fu in futs.items():
            try:
                r = fu.result(timeout=60)
            except Exception as e:
                r = {"estado": "WARN", "nota": f"agente fallo: {e!r}"[:120]}
            rs.append({"agente": k, **r})
    return {"veredicto": juez(rs), "agentes": rs, "sport": n["sport"], "P": n.get("P")}


if __name__ == "__main__":
    import ticket_router
    txt = sys.stdin.read()
    r = panel(ticket_router._analyze_any(txt, 4000))
    print(json.dumps(r, ensure_ascii=False, indent=1))
