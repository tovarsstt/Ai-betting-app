#!/usr/bin/env python3
"""live_sgp.py: re-calcula EN VIVO un 'Multi apuesta del mismo partido' (NFL) con el estado real del juego Y las estadisticas parciales de cada jugador.
  * guion: simulador drive por drive desde el marcador, reloj, posesion, yarda, down y timeouts reales (nfl_live.sim_start)
  * jugadores: final = lo que ya llevan (box score de ESPN) + lo que falta (media del guion vivo escalada por la fraccion restante f, dispersion por sqrt(f))
  * touchdown: si ya anoto = 1; si no, tasa restante 1-(1-p)^f y, si su equipo esta en zona roja AHORA, se suma la probabilidad de esa serie (tasas de la liga: 1&gol cerca ~80%) por su parte de acarreos de gol (supuesto 50%, editable)
  APROXIMACION: la escala por tiempo restante no captura que el ritmo de juego (mas pases al ir abajo) cambia lo que falta; sirve para ver como va cada pierna, no como precio de mercado.
Uso: echo "<ticket>" | python3 scripts/live_sgp.py"""
from __future__ import annotations
import json, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import nfl_live as L, nfl_sgp_ticket as sg, nfl_sim_service as ns, nfl_ticket as nt


def box_now(event_id: str) -> dict:
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event_id}"), timeout=25))
    now = {}
    for t in d.get("boxscore", {}).get("players", []):
        for cat in t.get("statistics", []):
            labs = cat["labels"]
            for a in cat["athletes"]:
                nm = a["athlete"]["displayName"]; st = dict(zip(labs, a["stats"])); r = now.setdefault(nm, {})
                num = lambda k: float(str(st.get(k, 0) or 0).replace("--", "0").split("/")[-1]) if k in st else 0.0
                if cat["name"] == "passing": r["passing_yards"] = num("YDS")
                elif cat["name"] == "rushing": r["rushing_yards"] = num("YDS"); r["carries"] = num("CAR"); r["tds"] = r.get("tds", 0) + num("TD")
                elif cat["name"] == "receiving": r["receiving_yards"] = num("YDS"); r["receptions"] = num("REC"); r["tds"] = r.get("tds", 0) + num("TD")
    for r in now.values():
        if "rushing_yards" in r or "receiving_yards" in r:
            r["rush_rec"] = r.get("rushing_yards", 0.0) + r.get("receiving_yards", 0.0)       # mercado carrera + recepcion
    return now


def analyze_text(text: str, n: int = 12000, rb_share: dict | None = None, override: dict | None = None) -> dict:
    P = sg.parse_sgp(text)
    if not P or not P["teams"]: return {"status": "NO_SGP"}
    home, away = ns.team_code(P["teams"][0]), ns.team_code(P["teams"][1])
    st = L.states().get((home, away))
    if not st: return {"status": "JUEGO_NO_ENCONTRADO"}
    if st["state"] == "pre": return {"status": "NO_EMPIEZA", "nota": "el juego no ha empezado: usa el analisis pre-juego"}
    ev = (nt.espn_lines().get((home, away)) or {}).get("event_id")
    now = box_now(ev) if ev else {}
    for nm, d in (override or {}).items():          # cifras que muestra la casa (Stake): ellas liquidan, mandan sobre el box score de ESPN
        now.setdefault(nm, {}).update(d)
    f = max(st["gsec"], 1) / 3600.0
    off = (home, away)[st["poss"]] if st.get("poss") is not None else None
    live = {"start": L.sim_start(st) if st["state"] == "in" else None, "f_rem": f, "now": now, "sit": {"team": off, "yl": st.get("yl"), "down": st.get("down")}, "rb_share": rb_share or {}}
    info = nt.espn_lines().get((home, away)) or {}
    sp, tot = info.get("home_spread"), info.get("total")
    if sp is None:
        sp, tot = L.summary_pregame_line(ev)
    if sp is None:
        sp, tot = L.pregame_line(home, away)
    if sp is not None and st["state"] == "in":                  # margen final calibrado (marcador, reloj, bola, campo): el simulador solo pone la dependencia con los jugadores
        sgn = 0.0 if st.get("poss") is None else (1.0 if st["poss"] == 0 else -1.0)
        live["pregame"] = (-float(sp), float(tot or 44.0))
        live["margin_dist"] = L.state_mean_sd(st["score"][0] - st["score"][1], f, -float(sp), float(tot or 44.0), sgn, float(st.get("yl") or 75.0))
        live["margin_sample"] = L.late_final_margins(st["score"][0] - st["score"][1], f, -float(sp), sgn, float(st.get("yl") or 75.0), float(st.get("down") or 1.0))   # ultimos 18 min: margen discreto de jugadas parecidas
    r = sg.analyze(text, n, live=live)
    r["estado_juego"] = {"marcador": f"{away} {st['score'][1]} - {home} {st['score'][0]}", "reloj": st["detail"], "bola": off, "situacion": st.get("sit_text"), "ultima": (st.get("last") or "").strip()[:100], "fraccion_restante": round(f, 3)}
    r["estadisticas_actuales"] = {k: v for k, v in now.items() if any(k.split()[-1] in x["leg"] for x in r.get("piernas", []))}
    return r


if __name__ == "__main__":
    print(json.dumps(analyze_text(sys.stdin.read()), ensure_ascii=False, indent=1))
