#!/usr/bin/env python3
"""cfb_live.py: tickets de COLLEGE FOOTBALL en vivo (spread, ML, Mas/Menos). Mismo metodo que NFL pero SIN simulador (no existe uno para college):
P = mercado en vivo de DraftKings (ESPN core, proveedor 'Live Odds', desplazado si va atrasado) + marcador y reloj reales.
sd del margen final de todo el juego = 15.1 y del total = 15.7: medidas contra la linea de cierre de ESPN BET en 2,710 partidos FBS 2023-25 (API core de ESPN), planas por tamano del spread y por total;
con ellas la normal acierta las lineas alternas (favorito -7: real 0.691, normal 0.680; total +10: real 0.271, normal 0.263). Sin linea en vivo: modelo de estado de college (bola, yarda, marcador; data/cfb_live_state.json, valida tambien la escala sqrt(f)).
Juego terminado -> exacto. No empezado -> spread/total de mercado pregame con la misma normal. Sin linea de mercado -> se dice, no se inventa."""
from __future__ import annotations
import json, re, sys, urllib.request
from math import sqrt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import nfl_live as L
import cfb_ticket as ct
import ticket_parser as tp

SD_MARGIN, SD_TOTAL, MODEL_SE = 15.1, 15.7, 0.04
_SF = Path(__file__).resolve().parent.parent / "data" / "cfb_live_state.json"
STATE = json.loads(_SF.read_text()) if _SF.exists() else None      # modelo de estado de college (posesion, yarda, marcador): solo sin linea en vivo


def board(iso: str) -> list[dict]:
    day = iso.replace("-", "")
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=300&dates={day}"), timeout=25))
    out = []
    for e in d.get("events", []):
        c = e["competitions"][0]; s = e["status"]
        h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
        clk = s.get("displayClock", "0:00"); mm, ss = (clk.split(":") + ["0"])[:2]; per = int(s.get("period", 0))
        gsec = (4 - per) * 900 + int(mm) * 60 + int(ss) if 1 <= per <= 4 else 0
        o = (c.get("odds") or [{}])[0]; sp = None; det = o.get("details")
        if det and det != "EVEN":
            try:
                tok = det.rsplit(" ", 1); v = float(tok[1]); sp = v if ct._norm(tok[0]) & ct._norm(h["team"]["displayName"]) else -v
            except Exception:
                sp = None
        ev = {"id": e["id"], "home": h["team"]["displayName"], "away": a["team"]["displayName"], "state": s["type"]["state"], "score": [int(h["score"] or 0), int(a["score"] or 0)],
              "gsec": gsec, "detail": s["type"].get("detail") or s["type"].get("shortDetail"), "home_spread": sp, "total": o.get("overUnder")}
        if ev["state"] == "in" and sp is None:                    # el scoreboard quita las cuotas al empezar: cierre desde el resumen de ESPN (o core odds)
            ev["home_spread"], t = L.summary_pregame_line(e["id"], "college-football"); ev["total"] = ev["total"] or t
        if ev["state"] == "in":                                   # bola y yarda (mismo lector que la NFL)
            try:
                st = L._state_from_event(e)[1]
                ev["sgn"] = 0.0 if st["poss"] is None else (1.0 if st["poss"] == 0 else -1.0); ev["yl"] = st["yl"]; ev["down"] = st.get("down")
            except Exception:
                pass
        out.append(ev)
    return out


def _leg(g: dict, ev: dict) -> dict:
    kind, line, odds = g["kind"], g.get("line"), g["odds"]
    home_first = ct._norm(g.get("first_listed") or "") & ct._norm(ev["home"])
    r = {"_gid": ev["id"], "game": f"{ev['away']} @ {ev['home']}", "odds": odds, "marcador": f"{ev['away']} {ev['score'][1]} - {ev['home']} {ev['score'][0]}", "estado": ev["detail"]}
    cm_home = ev["score"][0] - ev["score"][1]; f = ev["gsec"] / 3600
    if kind == "total":
        over = "más" in g["team"] or g["team"].startswith("over")
        r["leg"] = f"{'Mas' if over else 'Menos'} de {line:g}"; cur = sum(ev["score"]); r["_var"] = "total"; r["_dir"] = 1 if over else -1
        if ev["state"] == "post":
            r["p"] = 0.5 if cur == line else float((cur > line) == over); r["nota"] = "terminado"; return r
        lm = L.live_market(ev["id"], "college-football") if ev["state"] == "in" else None
        tot = (lm or {}).get("total") or ev["total"]
        if tot is None:
            r["p"] = None; r["nota"] = "sin total de mercado"; return r
        mean, sd = tot, SD_TOTAL
        if ev["state"] == "in" and not (lm or {}).get("total"):          # sin total en vivo: lo anotado + lo que falta del pregame (+ bola y yarda si se sabe)
            TS = (STATE or {}).get("total")
            if TS and ev.get("yl") is not None:
                b, vb = TS["b"], TS["vb"]; fp, w = (100.0 - float(ev["yl"])) / 100.0, min(1.0, 6.0 * f)
                mean = cur + b[0] * f * tot + w * (b[1] + b[2] * fp + b[3] * fp * fp)
                sd = sqrt(max(vb[0] + vb[1] * f + vb[2] * f * (tot - STATE.get("total_ref", 55.0)) / 10.0, 4.0))
            else:
                mean, sd = cur + f * tot, SD_TOTAL * sqrt(max(f, 1e-6))
        elif ev["state"] == "in":
            sd = SD_TOTAL * sqrt(max(f, 1e-6))
        p = 1 - L.Phi((line - mean) / sd); r["p"] = round(p if over else 1 - p, 4); r["total_mercado"] = tot
        if ev["state"] == "pre": r["nota"] = "aun no empieza: total de mercado pregame"
        return r
    # spread / ml: el equipo de la pierna es g['team']
    team_is_home = bool(ct._norm(g["team"]) & ct._norm(ev["home"])) and not (ct._norm(g["team"]) & ct._norm(ev["away"]) and len(ct._norm(g["team"]) & ct._norm(ev["away"])) > len(ct._norm(g["team"]) & ct._norm(ev["home"])))
    hc = 0.0 if kind == "ml" else float(line)
    r["leg"] = f"{g['team']} {'ML' if kind == 'ml' else f'{hc:+g}'}"; r["_var"] = "margin"; r["_dir"] = 1 if team_is_home else -1
    cm = cm_home if team_is_home else -cm_home
    if ev["state"] == "post":
        r["p"] = float(cm + hc > 0) if cm + hc != 0 else 0.5; r["nota"] = "terminado"; return r
    if ev["state"] == "in":
        lm = L.adjust_stale_line(ev["id"], ev["score"], L.live_market(ev["id"], "college-football"))
        if lm:
            r["p"] = round(L.live_cover(cm_home, f, lm, team_is_home, hc, SD_MARGIN), 4); r["fuente"] = "DK en vivo" + (" (ajustada por atraso)" if lm.get("ajustada_por_marcador") else ""); return r
    sp = ev["home_spread"]
    if sp is None:
        r["p"] = None; r["nota"] = "sin linea de mercado para este juego"; return r
    mean_h = -sp; mean_t = mean_h if team_is_home else -mean_h
    late = L.late_final_margins(cm_home, f, mean_h, float(ev.get("sgn") or 0.0), float(ev["yl"]), float(ev.get("down") or 1.0), league="college-football") \
        if ev["state"] == "in" and ev.get("yl") is not None else None
    if late is not None:           # ultimos 18 min sin linea en vivo: margenes finales de las 500 jugadas historicas mas parecidas (discreto como el marcador real)
        mt = (late if team_is_home else -late) + hc
        r["p"] = round(float((mt > 0).mean() + 0.5 * (mt == 0).mean()), 4); r["fuente"] = "pregame + 500 vecinos historicos de final de partido (sin linea en vivo)"
        return r
    if ev["state"] == "in" and STATE and ev.get("yl") is not None:   # sin linea en vivo: modelo de estado de college (pbp ESPN 2023-25; ver data/cfb_live_state.json)
        m_h, sd = L.state_mean_sd(cm_home, f, mean_h, float(ev.get("total") or 55.0), float(ev.get("sgn") or 0.0), float(ev["yl"]), params=STATE)
        mean_t = m_h if team_is_home else -m_h
    elif ev["state"] == "in":      # sin linea en vivo ni estado: pregame desplazado por el marcador
        mean_t = cm + f * mean_t
        sd = SD_MARGIN * sqrt(max(f, 1e-6))
    else:
        sd = SD_MARGIN
    r["p"] = round(1 - L.Phi((-hc - mean_t) / sd), 4); r["fuente"] = "pregame" if ev["state"] == "pre" else ("pregame + marcador + bola y yarda (sin linea en vivo)" if STATE and ev.get("yl") is not None else "pregame + marcador (sin linea en vivo)")
    return r


def joint(rows: list[dict]) -> tuple[float | None, list[str]]:
    """P conjunta de las piernas de UN ticket. Piernas del mismo juego y la misma variable (margen o total) estan ANIDADAS o se oponen: dentro de una direccion manda la mas estricta
    (min de probabilidades); dos direcciones opuestas sobre la misma variable = intervalo: max(0, p_arriba + p_abajo - 1) (exacto para eventos monotonos). Variables distintas (margen vs total) y
    juegos distintos se multiplican (corr margen-total 0.03 medida en NFL; para college se asume igual)."""
    notes, groups = [], {}
    for r in rows:
        if r.get("p") is None:
            return None, notes
        groups.setdefault((r["_gid"], r["_var"]), {1: [], -1: []})[r["_dir"]].append(r["p"])
    P = 1.0
    for (gid, var), d in groups.items():
        up = min(d[1]) if d[1] else None; dn = min(d[-1]) if d[-1] else None
        if up is not None and dn is not None:
            pj = max(0.0, up + dn - 1); notes.append(f"{var}: piernas opuestas del mismo juego -> intervalo")
        else:
            pj = up if up is not None else dn
        if (len(d[1]) > 1) or (len(d[-1]) > 1):
            notes.append(f"{var}: lineas anidadas del mismo juego, manda la mas estricta")
        P *= pj
    return P, notes


def analyze_text(text: str) -> dict:
    tks = tp.parse_many(text)
    rows, out_t = [], []
    for t in tks:
        trows, odds, rel2 = [], 1.0, 0.0
        for g in t["legs"]:
            iso = tp.date_iso(g.get("date")) or ""
            evs = board(iso) if iso else []
            ev = ct.match_game(evs, g.get("first_listed") or "", g.get("second_listed") or "")
            if not ev:
                trows.append({"leg": g["team"], "nota": "juego no encontrado en la cartelera de ESPN", "p": None, "odds": g["odds"], "_gid": None, "_var": None, "_dir": 0}); continue
            r = _leg(g, ev); trows.append(r); odds *= g["odds"]
            if r.get("p") not in (None, 0.0, 1.0) and r.get("nota") != "terminado":
                rel2 += (MODEL_SE / max(r["p"], 1e-9)) ** 2
        P_t, notes = joint(trows)
        rows += trows
        tk = {"cuota": round(odds, 2), "stake": t.get("stake"), "payout": t.get("payout"), "P_ticket": None if P_t is None else round(P_t, 4), "notas": notes}
        if P_t is not None:
            half = 1.645 * P_t * sqrt(rel2); tk["P_ticket_IC90"] = [round(max(P_t - half, 0), 4), round(min(P_t + half, 1), 4)]
            if t.get("payout") and t.get("stake"):
                tk["EV_$"] = round(P_t * t["payout"] - t["stake"], 2)
        out_t.append(tk)
    for r in rows:
        for k in ("_gid", "_var", "_dir"):
            r.pop(k, None)
    return {"status": "OK" if rows else "EMPTY", "deporte": "cfb", "tickets": out_t, "piernas": rows,
            "metodo": "mercado en vivo DK (ESPN core) + marcador/reloj; SIN simulador; sd margen 15.0, total 14.5 (supuestos), error de modelo 4 pp por pierna",
            "nota": "Cada ticket se calcula con piernas independientes; si dos tickets comparten juego estan correlacionados (usa Ticket Lab normal para el portafolio)."}


if __name__ == "__main__":
    print(json.dumps(analyze_text(sys.stdin.read()), ensure_ascii=False, indent=1))
