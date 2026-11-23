#!/usr/bin/env python3
"""ticket_settle.py: compara lo que dijimos con lo que paso. Lee data/ticket_log.jsonl (cada 'Actualizar en vivo' guarda un snapshot), busca el marcador final en ESPN
(scoreboard por fecha) y mide: por pierna, p inicial (primer snapshot = lo mas parecido a pre-juego) y p final antes del cierre contra el resultado real.
Metricas: Brier por pierna, tabla de calibracion por bandas, y por ticket si gano. Con pocos datos solo reporta n: no concluye.
Uso: python3 scripts/ticket_settle.py   -> imprime y escribe data/ticket_settle.json"""
import json, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import ticket_parser as tp, nfl_sim_service as ns

D = Path(__file__).resolve().parent.parent / "data"
_cache = {}


def finals(date_iso: str) -> dict:
    ymd = date_iso.replace("-", "")
    if ymd in _cache: return _cache[ymd]
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={ymd}"), timeout=25))
    out = {}
    for e in d["events"]:
        c = e["competitions"][0]
        if e["status"]["type"]["state"] != "post": continue
        h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
        out[(ns.team_code(h["team"]["abbreviation"]) or h["team"]["abbreviation"], ns.team_code(a["team"]["abbreviation"]) or a["team"]["abbreviation"])] = (int(h["score"]), int(a["score"]))
    _cache[ymd] = out; return out


def leg_won(l: dict, fin: tuple) -> float | None:
    hs, as_ = fin
    m = (hs - as_) * (1 if l["team"] == l["home"] else -1)
    hc = 0.0 if l["kind"] == "ml" else float(l["line"])
    v = m + hc
    return None if v == 0 else float(v > 0)     # empate exacto = devolucion (push): no cuenta


def main():
    path = D / "ticket_log.jsonl"
    if not path.exists(): print("sin tickets guardados todavia"); return
    snaps = [json.loads(x) for x in path.open()]
    by = {}
    for s in snaps: by.setdefault(s["id"], []).append(s)
    rows, tickets = [], []
    for tid, ss in by.items():
        first, last = ss[0], ss[-1]
        res = []
        for i, l in enumerate(first["legs"]):
            dt = tp.date_iso(l.get("date")) if l.get("date") else None
            fin = finals(dt).get((l["home"], l["opp"] if l["team"] == l["home"] else l["team"])) if dt else None
            if fin is None: res.append(None); continue
            y = leg_won(l, fin)
            if y is None: res.append(None); continue
            rows.append({"ticket": tid, "leg": f"{l['team']} {l['kind']} {l['line']}", "p_inicial": first["legs"][i]["p"], "p_ultima": last["legs"][i]["p"], "gano": y, "estado_inicial": first["legs"][i].get("estado")})
            res.append(y)
        if res and all(r is not None for r in res):
            tickets.append({"ticket": tid, "gano": float(all(res)), "P_inicial": first["P_ticket"], "stake": first["stake"], "payout": first["payout"]})
    out = {"n_piernas": len(rows), "n_tickets": len(tickets), "piernas": rows, "tickets": tickets}
    if rows:
        import numpy as np
        for k in ("p_inicial", "p_ultima"):
            p = np.array([r[k] for r in rows], float); y = np.array([r["gano"] for r in rows])
            out["brier_" + k] = float(np.mean((p - y) ** 2))
        p0 = np.array([r["p_inicial"] for r in rows], float); y = np.array([r["gano"] for r in rows])
        out["calibracion_p_inicial"] = [{"banda": f"{lo:.1f}-{hi:.1f}", "n": int(((p0 >= lo) & (p0 < hi)).sum()), "p_media": float(p0[(p0 >= lo) & (p0 < hi)].mean()), "frecuencia": float(y[(p0 >= lo) & (p0 < hi)].mean())}
                                        for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01)) if ((p0 >= lo) & (p0 < hi)).sum()]
        out["nota"] = "n pequeno: no concluir hasta tener 100+ piernas" if len(rows) < 100 else "muestra util"
    (D / "ticket_settle.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("piernas",)}, ensure_ascii=False, indent=1)[:2500])


if __name__ == "__main__":
    main()
