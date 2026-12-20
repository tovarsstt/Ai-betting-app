#!/usr/bin/env python3
"""
nfl_live.py — NFL EN VIVO: estado real de cada juego (ESPN: marcador, periodo, reloj) -> el simulador drive por drive CONTINUA desde ese marcador y reloj.
Entrega por juego: P(gana), margen y total final esperados, P(cubrir) de cada linea; y para tu ticket la probabilidad conjunta y el EV del cash-out si lo hay.
Cruce independiente: aproximacion analitica con la linea de mercado de pregame (margen restante ~ N(f*mu_pre, 13.2*sqrt(f))). Sin linea de mercado EN VIVO: el simulador vivo no esta validado
contra precios en vivo (el pregame tampoco le gana al cierre), asi que tomalo como referencia de probabilidad, no como senal.
"""
from __future__ import annotations
import json, re, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from math import erf, sqrt

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns
import nfl_ticket as nt


def _yards_to_goal(poss_text: str | None, off_abbr: str | None) -> float | None:
    """ESPN da 'LAC 13' = el balon esta en la yarda 13 del lado de LAC. Si el ataque ES LAC es su propia yarda 13 (87 yardas a la zona rival); si el ataque es el rival, esta a 13 yardas de anotar."""
    import re
    if not poss_text or not off_abbr: return None
    if re.match(r"^\s*50\s*$", poss_text): return 50.0                 # midfield comes without a team prefix
    m = re.match(r"^\s*([A-Za-z]+)\s+(\d+)\s*$", poss_text)
    if not m: return None
    side, n = m.group(1).upper(), float(m.group(2))
    return 100.0 - n if side == off_abbr.upper() else n


def sim_start(s: dict) -> dict:
    """Estado real del juego para el simulador: marcador, reloj, posesion, yardas a la zona, down, distancia y timeouts."""
    st = {"score": s["score"], "gsec": s["gsec"], "poss": s["poss"], "yl": s.get("yl"), "down": s.get("down"), "ytg": s.get("dist"),
          "timeouts": s["tos"] if s.get("tos") and None not in s["tos"] else None}
    if s.get("ot") and s["poss"] is not None:                            # overtime: the sim needs ot=True (its clock is the 10:00 OT clock) and who opened the OT
        st.update({"ot": True, "ot_first": s.get("ot_first", s["poss"]), "ot_drives": s.get("ot_drives", 0)})
    return st


def _state_from_event(e: dict):
    """((home_code, away_code), state dict) from one ESPN scoreboard event."""
    c = e["competitions"][0]; s = e["status"]
    h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
    hc, ac = ns.team_code(h["team"]["abbreviation"]) or h["team"]["abbreviation"], ns.team_code(a["team"]["abbreviation"]) or a["team"]["abbreviation"]
    clk = s.get("displayClock", "0:00"); mm, ss = (clk.split(":") + ["0"])[:2]
    secs = int(mm) * 60 + int(ss)
    per = int(s.get("period", 0))
    ot = per >= 5 and s["type"]["state"] == "in"
    gsec = (4 - per) * 900 + secs if 1 <= per <= 4 else (secs if ot else 0)   # in OT the sim clock is the OT clock (was 0 -> the sim ended instantly and returned the current score as the final)
    sit = c.get("situation") or {}
    poss_id = sit.get("possession")
    poss = None
    if poss_id is not None:
        poss = 0 if str(poss_id) == str(h["team"]["id"]) else 1 if str(poss_id) == str(a["team"]["id"]) else None
    if poss is None and sit.get("down") in (1, 2, 3, 4) and sit.get("downDistanceText") and re.search(r"\b(kicks|punts)\b", (sit.get("lastPlay") or {}).get("text", "")):
        m_ = re.search(r"\bat ([A-Z]{2,3}) (\d+)", sit["downDistanceText"])        # tras un kickoff/punt el balon esta en la yarda del equipo que RECIBIO
        if m_:
            for idx_, tm_ in enumerate((h, a)):
                if tm_["team"]["abbreviation"].upper() == m_.group(1):
                    poss = idx_
                    sit = {**sit, "possessionText": f"{m_.group(1)} {m_.group(2)}"}
    lp = sit.get("lastPlay") or {}
    post_score = False
    if s["type"]["state"] == "in" and (lp.get("scoreValue") or 0) > 0 and "safety" not in ((lp.get("type") or {}).get("text", "") + lp.get("text", "")).lower():
        scorer = str(((lp.get("end") or {}).get("team") or {}).get("id") or (lp.get("team") or {}).get("id") or "")
        if scorer in (str(h["team"]["id"]), str(a["team"]["id"])):         # the last posted play is a score: the next snap is a kickoff, the scorer's rival receives (ESPN's possession field is not reliable in that window;
            poss = 1 if scorer == str(h["team"]["id"]) else 0              # without this the sim started the scorer at the goal line again or flipped a coin for the kickoff)
            sit = {**sit, "down": 1, "distance": 10, "possessionText": None}; post_score = True
    drive_res = str((lp.get("drive") or {}).get("result") or "").upper()
    if not post_score and s["type"]["state"] == "in" and poss is not None and drive_res in ("TD", "FG", "TOUCHDOWN", "FIELD GOAL"):
        poss = 1 - poss                                                    # a timeout/no-play posted after the score: its drive already scored, ESPN still credits the scorer; the rival receives the kickoff
        sit = {**sit, "down": 1, "distance": 10, "possessionText": None}; post_score = True
    st = {"state": s["type"]["state"], "score": [int(h["score"] or 0), int(a["score"] or 0)], "period": per, "clock": clk, "gsec": gsec, "ot": ot, "poss": poss, "detail": s["type"]["shortDetail"], "down": sit.get("down"), "dist": sit.get("distance"), "yl": 75.0 if post_score else _yards_to_goal(sit.get("possessionText"), (h if poss == 0 else a)["team"]["abbreviation"] if poss is not None else None),
          "tos": [sit.get("homeTimeouts"), sit.get("awayTimeouts")], "last": (sit.get("lastPlay") or {}).get("text"), "sit_text": sit.get("downDistanceText"), "espn_wp_home": ((sit.get("lastPlay") or {}).get("probability") or {}).get("homeWinPercentage")}
    return (hc, ac), st


def states() -> dict:
    d = json.load(urllib.request.urlopen(urllib.request.Request("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"), timeout=25))
    return dict(_state_from_event(e) for e in d["events"])


def _sim(args):
    h, a, n, start = args
    import nfl_sim_service as _ns
    r = _ns.simulate_matchup(h, a, n=n, return_arrays=True, start=start)
    if r.get("status") != "OK":
        return (h, a, None)
    return (h, a, (np.asarray(r["_arrays"][0], float), np.asarray(r["_arrays"][1], float)))


def Phi(x): return 0.5 * (1 + erf(x / sqrt(2)))


SD_A, SD_B = 15.1, 175.8        # sd_rem^2 = A + B*f; ajuste con 1021 partidos 2023-26 (2023-24 entrena, 2025-26 prueba): log-loss 0.5093 -> 0.4969. La regla vieja 13.2*sqrt(f) dejaba las colas muy estrechas al final


def sd_remaining(f: float) -> float:
    """desviacion del margen que falta por jugar; f = fraccion de juego restante"""
    return sqrt(SD_A + SD_B * f)


def analytic(cur_margin: float, f: float, mu_pre: float, handicap: float) -> float:
    """P(margen final del equipo + handicap > 0): restante ~ N(f*mu_pre, sd_remaining(f)); f = fraccion de juego que falta; mu_pre = margen esperado pregame del equipo."""
    if f <= 0:
        return float(cur_margin + handicap > 0)
    sd = sd_remaining(f)
    return 1 - Phi((-(cur_margin + handicap) - f * mu_pre) / sd)


def pregame_spread(h: str, a: str, lines: dict) -> float | None:
    """Spread del LOCAL (negativo = local favorito). ESPN QUITA las cuotas de los juegos en curso, asi que se usa la ultima foto guardada antes del kickoff (line_snapshots.jsonl)."""
    sp = (lines.get((h, a)) or {}).get("home_spread")
    if sp is not None:
        return sp
    here = Path(__file__).resolve().parent.parent
    for base in (here, here.parent.parent.parent):
        f = base / "data" / "line_snapshots.jsonl"
        if not f.exists():
            continue
        best = None
        for line in f.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("sport") == "nfl" and r.get("spread") is not None and (ns.team_code(r.get("home") or "") or r.get("home")) == h and (ns.team_code(r.get("away") or "") or r.get("away")) == a:
                best = r["spread"]          # el archivo va en orden cronologico: se queda con la ultima
        if best is not None:
            return best
    return None


def live_market(event_id: str | None, league: str = "nfl") -> dict | None:
    """Cuotas EN VIVO de DraftKings via ESPN core API (proveedor 'DraftKings - Live Odds'; el scoreboard las quita en juegos en curso; descubierto por ingenieria inversa del endpoint).
    Devuelve spread del LOCAL (negativo = local favorito), total y P(local gana) quitando el margen del moneyline (potencia)."""
    if not event_id:
        return None
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://sports.core.api.espn.com/v2/sports/football/leagues/{league}/events/{event_id}/competitions/{event_id}/odds"), timeout=20))
        it = next(i for i in d.get("items", []) if "Live" in i["provider"]["name"])
        h, a = it["homeTeamOdds"]["current"], it["awayTeamOdds"]["current"]
        sp = float(h["pointSpread"]["american"])
        dh, da = float(h["moneyLine"]["decimal"]), float(a["moneyLine"]["decimal"])
        qh, qa = 1 / dh, 1 / da
        lo, hi = .3, 3.0
        for _ in range(60):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if qh ** k + qa ** k > 1 else (lo, k)
        return {"home_spread": sp, "total": it.get("overUnder"), "p_home_win": qh ** k / (qh ** k + qa ** k), "fuente": it["provider"]["name"]}
    except Exception:
        return None


def adjust_stale_line(ev: str | None, score: list, lm: dict | None, snap_path=None) -> dict | None:
    """La linea 'Live Odds' de ESPN VA ATRASADA (visto: mismo spread despues de que el marcador cambio 7 puntos). Con las tomas de live_snapshots.jsonl se busca cuando aparecio ese mismo spread
    y se desplaza por el cambio de marcador desde entonces (un punto de marcador ~ un punto de margen final esperado). Si no hay historial, se deja igual y se avisa."""
    if not lm or not ev:
        return lm
    here = Path(__file__).resolve().parent.parent
    f = Path(snap_path) if snap_path else None
    if f is None:
        for base in (here, here.parent.parent.parent):
            f = base / "data" / "live_snapshots.jsonl"
            if f.exists():
                break
    if f is None or not f.exists():
        return {**lm, "sin_historial": True}
    first = None
    for line in f.open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("event") != ev:
            continue
        if r.get("live_home_spread") == lm["home_spread"]:
            if first is None:
                first = r
        else:
            first = None            # la linea cambio: reinicia la racha de "mismo spread"
    if first is None:
        return {**lm, "sin_historial": True}
    shift = (score[0] - score[1]) - (first["score_h"] - first["score_a"])
    if shift == 0:
        return lm
    return {**lm, "home_spread": lm["home_spread"] - shift, "p_home_win": None, "ajustada_por_marcador": shift}


_STATE = None


def state_mean_sd(cur_home: float, f: float, mu_home: float, total: float, sgn: float, yardline_100: float, params: dict | None = None) -> tuple[float, float]:
    """(media, sd) del margen FINAL del local desde el estado: media = actual + k*f*spread + sgn*min(1,6f)*(c0+c1*fp+c2*fp^2) (sgn = +1 si el local tiene la bola), fp = (100-yardline_100)/100;
    mas efecto marcador s1*actual*f + s2*actual*sqrt(f); varianza = a + b*f + c*f*(total-45)/10. Parametros de data/nfl_live_state.json (OLS, 39,200 jugadas 2021-26;
    entrenado 2021-24 y probado en 2025-26 baja el log-loss de 0.3747 a 0.3635).
    No usa el mercado en vivo (la linea viva de DK llega atrasada); mu_home es la media pregame del local (positivo = local favorito).
    params: otros parametros con la misma forma (college: data/cfb_live_state.json, con su total de referencia 'total_ref')."""
    global _STATE
    if _STATE is None:
        _STATE = json.loads((Path(__file__).resolve().parent.parent / "data" / "nfl_live_state.json").read_text())
    P = params or _STATE
    b, vb, tref = P["b"], P["vb"], float(P.get("total_ref", 45.0))
    fp, w = (100.0 - yardline_100) / 100.0, min(1.0, 6.0 * f)
    mean = cur_home + b[0] * f * mu_home + sgn * w * (b[1] + b[2] * fp + b[3] * fp * fp)
    if len(b) >= 6:                                    # efecto marcador: el que va ganando juega a cuidar la ventaja y esta se encoge
        mean += b[4] * cur_home * f + b[5] * cur_home * sqrt(f)
    return mean, sqrt(max(vb[0] + vb[1] * f + vb[2] * f * (total - tref) / 10.0, 4.0))


_LATE: dict = {}
LATE_F_MAX = 0.3                                   # 18 minutos: la tabla solo trae jugadas con 1080 s o menos
LATE_SCALE = (0.02, 5.0, 2.0, 4.0, 1.0)            # escala de distancia: f, yardline_100, ventaja, spread, down (yarda estricta: en zona roja cada yarda cambia la chance de TD)
LATE_CFG = {"nfl": ("nfl_late_states.npz", LATE_SCALE, (21, 17)),                       # tabla, escala, tope de (ventaja, spread)
            "college-football": ("cfb_late_states.npz", (0.03, 8.0, 3.0, 6.0, 1.0), (28, 28))}   # college: ESPN pbp FBS 2023-25 (scripts/build_cfb_live_state.py)


def late_final_margins(cur_home: float, f: float, mu_home: float, sgn: float, yardline_100: float, down: float = 1.0, k: int = 500, league: str = "nfl") -> np.ndarray | None:
    """Margen FINAL del local en los ultimos 18 minutos: las k jugadas historicas mas parecidas (data/nfl_late_states.npz, nflverse 2016-26) y lo que cambio
    el margen desde ahi hasta el final. Discreto como el marcador real (masa en 'no cambia', saltos de 3 y 7) en vez de la normal, que con poco reloj
    inventaba cambios chicos: entrenado 2016-24 y probado 2025-26, log-loss 0.385 -> 0.355 (zona roja con 3.6 min o menos 0.438 -> 0.293).
    College (league='college-football'): prueba 2025, ultimo 30% del juego, log-loss 0.175 -> 0.156 (zona roja final 0.276 -> 0.169).
    None si falta mas de 18 minutos o no se sabe quien tiene la bola (sgn = 0)."""
    if f > LATE_F_MAX or not sgn:
        return None
    fname, scale, (cl, cm) = LATE_CFG[league]
    if league not in _LATE:
        z = np.load(Path(__file__).resolve().parent.parent / "data" / fname)
        X = np.c_[z["f"], z["yl"], np.clip(z["lead_o"], -cl, cl), np.clip(z["mu_o"], -cm, cm), z["down"]] / np.array(scale)
        _LATE[league] = (X.astype(np.float32), z["dO"].astype(float))
    X, dO = _LATE[league]
    q = np.array([f, yardline_100, np.clip(sgn * cur_home, -cl, cl), np.clip(sgn * mu_home, -cm, cm), max(down or 1.0, 1.0)]) / np.array(scale)
    idx = np.argpartition(((X - q) ** 2).sum(1), k)[:k]
    return cur_home + sgn * dO[idx]


def analytic_state(cur_home: float, f: float, mu_home: float, total: float, sgn: float, yardline_100: float, T: float) -> float:
    """P(margen FINAL del local > T) con posesion y campo (ver state_mean_sd)."""
    if f <= 0:
        return float(cur_home > T)
    mean, sd = state_mean_sd(cur_home, f, mu_home, total, sgn, yardline_100)
    return 1 - Phi((T - mean) / sd)


def live_cover(cm: float, f: float, lm: dict, side_home: bool, hc: float, sd_full: float | None = None) -> float:
    """P(margen final del equipo + handicap > 0) usando el mercado EN VIVO: media del margen final = -spread (del equipo); dispersion implicita del moneyline si es consistente,
    si no sd_remaining(f) (o sd_full*sqrt(f) si se pasa sd_full). Con el juego terminado (f=0) es exacto."""
    if f <= 0:
        return float(cm + hc > 0)
    mean_h = -lm["home_spread"]                       # margen final esperado del LOCAL
    sd0 = sd_remaining(f) if sd_full is None else sd_full * sqrt(f)
    pw = lm.get("p_home_win")
    sd = sd0
    if pw is not None and abs(mean_h) >= 1 and 0.55 < max(pw, 1 - pw) < 0.97:
        from statistics import NormalDist
        z = NormalDist().inv_cdf(max(pw, 1 - pw))
        sd = min(max(abs(mean_h) / z, 0.6 * sd0), 1.25 * sd0)
    mean_t = mean_h if side_home else -mean_h
    return 1 - Phi((-hc - mean_t) / sd)


def run(legs: list[dict], n: int = 5000) -> dict:
    st = states(); lines = nt.espn_lines()
    games = sorted({(lg["home"], lg["opp"] if lg["team"] == lg["home"] else lg["team"]) for lg in legs})
    jobs = []
    for (h, a) in games:
        s = st.get((h, a))
        if s and s["state"] == "in":
            jobs.append((h, a, n, sim_start(s)))
    sims = {}
    with ProcessPoolExecutor(max_workers=min(6, max(len(jobs), 1))) as ex:
        for h, a, r in ex.map(_sim, jobs):
            sims[(h, a)] = r
    rows, p_ticket, p_ana, missing = [], 1.0, 1.0, []
    for lg in legs:
        h = lg["home"]; a = lg["opp"] if lg["team"] == h else lg["team"]; s = st.get((h, a)); side_home = lg["team"] == h
        hc = 0.0 if lg["kind"] == "ml" else float(lg["line"])
        r = {"leg": f"{lg['team']} {'ML' if lg['kind']=='ml' else f'{hc:+g}'}", "game": f"{a} @ {h}", "odds": lg["odds"], "marcador": f"{a} {s['score'][1]} - {h} {s['score'][0]}" if s else None, "estado": s["detail"] if s else None}
        if s and s["state"] == "in":
            _bola = (h, a)[s["poss"]] if s.get("poss") is not None else None
            r["situacion"] = ("bola: %s" % _bola if _bola else "bola: sin dato") + (" | %s" % s["sit_text"] if s.get("sit_text") else "") + (" | timeouts local/visita %s/%s" % tuple(s["tos"]) if s.get("tos") and None not in s["tos"] else "") + (" | ultima: %s" % (s["last"] or "").strip()[:80] if s.get("last") else "")
        if s and s["state"] == "post":
            cm = (s["score"][0] - s["score"][1]) * (1 if side_home else -1); p = float(cm + hc > 0) if cm + hc != 0 else 0.5; r.update({"p": p, "p_analitica": p, "nota": "terminado"})
        elif s and s["state"] == "in" and sims.get((h, a)):
            M = sims[(h, a)][0]; mt = M if side_home else -M
            p = float(np.mean(mt + hc > 0) + 0.5 * np.mean(mt + hc == 0))
            cm = (s["score"][0] - s["score"][1]) * (1 if side_home else -1)
            sp = pregame_spread(h, a, lines); mu_pre = (-sp if sp is not None else 0.0) * (1 if side_home else -1)
            pa = analytic(cm, s["gsec"] / 3600, mu_pre, hc)
            ev_ = (lines.get((h, a)) or {}).get("event_id")
            lm = adjust_stale_line(ev_, s["score"], live_market(ev_))
            if lm:
                pa = live_cover(cm, s["gsec"] / 3600, lm, side_home, hc); r["mercado_vivo"] = f"{h} {lm['home_spread']:+g}, total {lm['total']}" + (f" (linea atrasada, ajustada {lm['ajustada_por_marcador']:+d} por marcador)" if lm.get("ajustada_por_marcador") else "")
            pp_ = float(np.mean(mt + hc == 0))
            r.update({"p": round(p, 4), "p_analitica": round(pa, 4), "margen_final_esperado": round(float(mt.mean()), 1), "restante_seg": s["gsec"]})
            if pp_ > 0:                                    # integer line: a push refunds the leg, p above counts it as half a win -> the fair price is 1 + P(lose)/P(win), not 1/p
                r["p_push"] = round(pp_, 4); r["cuota_justa"] = round(1 + (1 - pp_ - (p - 0.5 * pp_)) / max(p - 0.5 * pp_, 1e-9), 2)
        elif s and s["state"] == "in":                     # in progress but the sim failed: say so (it used to fall through to the 'not started' pregame probability)
            r.update({"p": None, "p_analitica": None, "nota": "en juego pero el simulador no respondio: sin probabilidad"})
        else:
            sp = pregame_spread(h, a, lines)
            pm = nt.cover_prob(nt.market_pmf(sp), side_home, None if lg["kind"] == "ml" else hc) if sp is not None else None
            r.update({"p": None if pm is None else round(pm, 4), "p_analitica": None if pm is None else round(pm, 4), "nota": "aun no empieza: probabilidad de mercado pregame"})
        if "cuota_justa" not in r: r["cuota_justa"] = None if not r.get("p") else round(1 / r["p"], 2)
        if r.get("p") is None or r.get("p_analitica") is None: missing.append(r["leg"])     # a leg without a probability used to multiply the ticket by 1.0 (= certain win)
        else: p_ticket *= r["p"]; p_ana *= r["p_analitica"]
        rows.append(r)
    odds = float(np.prod([l["odds"] for l in legs]))
    if missing:
        return {"piernas": rows, "P_ticket_sim": None, "P_ticket_analitica": None, "cuota": round(odds, 2), "EV_por_$1_sim": None, "EV_por_$1_analitico": None, "piernas_sin_probabilidad": missing}
    return {"piernas": rows, "P_ticket_sim": round(p_ticket, 4), "P_ticket_analitica": round(p_ana, 4), "cuota": round(odds, 2), "EV_por_$1_sim": round(p_ticket * odds - 1, 3), "EV_por_$1_analitico": round(p_ana * odds - 1, 3)}


if __name__ == "__main__":
    L = lambda t, o, h, k, line, od: {"team": t, "opp": o, "home": h, "kind": k, "line": line, "odds": od}
    legs = [L("MIN", "NO", "NO", "spread", 0.5, 1.60), L("PIT", "IND", "PIT", "ml", None, 1.45), L("HOU", "TEN", "TEN", "spread", -5.5, 1.85),
            L("GB", "CHI", "GB", "spread", -7.5, 1.65), L("NE", "LV", "NE", "spread", -7.5, 1.90), L("NYJ", "CLE", "NYJ", "spread", -3.5, 1.65)]
    r = run(legs, 5000)
    for x in r["piernas"]: print(x)
    print({k: v for k, v in r.items() if k != "piernas"})


def summary_pregame_line(event_id: str | None, league: str = "nfl") -> tuple[float | None, float | None]:
    """(spread del local, total) de cierre desde el 'pickcenter' del resumen de ESPN, que sigue publicado con el juego en curso (el scoreboard quita las cuotas).
    league: 'nfl' o 'college-football'. Se salta el proveedor 'Live Odds' (es la linea en vivo, no el cierre)."""
    if not event_id:
        return None, None
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/football/{league}/summary?event={event_id}"), timeout=20))
    except Exception:
        return None, None
    for p in d.get("pickcenter") or []:
        if p.get("spread") is not None and "live" not in str((p.get("provider") or {}).get("name", "")).lower():
            return float(p["spread"]), (float(p["overUnder"]) if p.get("overUnder") is not None else None)
    try:                                                 # tarde en el juego el pickcenter queda vacio; el endpoint core de cuotas conserva el cierre
        u = f"https://sports.core.api.espn.com/v2/sports/football/leagues/{league}/events/{event_id}/competitions/{event_id}/odds"
        d = json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=20))
    except Exception:
        return None, None
    for p in d.get("items") or []:
        if p.get("spread") is not None and "live" not in str((p.get("provider") or {}).get("name", "")).lower():
            return float(p["spread"]), (float(p["overUnder"]) if p.get("overUnder") is not None else None)
    return None, None


def pregame_line(h: str, a: str):
    """(spread del local, total) de la ultima foto guardada de ese juego (line_snapshots.jsonl); (None, None) si no hay."""
    here = Path(__file__).resolve().parent.parent
    for base in (here, here.parent.parent.parent):
        f = base / "data" / "line_snapshots.jsonl"
        if not f.exists():
            continue
        best = None
        for line in f.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("sport") == "nfl" and r.get("spread") is not None and (ns.team_code(r.get("home") or "") or r.get("home")) == h and (ns.team_code(r.get("away") or "") or r.get("away")) == a:
                best = (r["spread"], r.get("total"))
        if best:
            return best
    return None, None
