#!/usr/bin/env python3
"""tennis_live_watch.py (lector JS: el icono SVG junto al nombre en la pagina /es/sports/live/tennis marca QUIEN SACA; 6to campo = 0/1): tenis en VIVO de Stake -> (1) margen de la casa en vivo, (2) 'fuerza implicita' del mercado (delta de punto de servicio que hace que el modelo en vivo coincida con la cuota) y
(3) como se mueve esa fuerza entre fotos: si el mercado cambia mas/menos de lo que el marcador justifica.
Entrada: lineas 'A - B|set|sets_a,sets_b,games_a,games_b[,pts_a,pts_b]|odd_a|odd_b' (salida del lector JS de la pestaña en vivo) con marca de tiempo. Salida: data/stake_tennis_live.jsonl + reporte.
Uso: python3 scripts/tennis_live_watch.py add "<ts>" < lineas.txt ; python3 scripts/tennis_live_watch.py report"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import tennis_games_model as tg
D = Path(__file__).resolve().parent.parent / "data"; F = D / "stake_tennis_live.jsonl"


def num(x): return float(x.replace(",", ".")) if "," in x and x.count(",") == 1 and len(x.split(",")[1]) == 2 else None


def parse(lines, ts):
    out = []
    for ln in lines:
        p = ln.strip().split("|")
        if len(p) < 5: continue
        names, st, nums, oa, ob = p[0], p[1], p[2], p[3], p[4]
        try: oa, ob = float(oa.replace(",", ".")), float(ob.replace(",", "."))
        except Exception: continue
        n = [int(x) if x.isdigit() else x for x in nums.split(",")]
        if len(n) < 4: continue
        a, b = names.split(" - ") if " - " in names else names.split(" / ") if False else (names, "")
        srv = int(p[5]) if len(p) > 5 and p[5] in ("0", "1") else None        # icono de saque de la pagina: 0 = saca A, 1 = saca B
        out.append({"ts": ts, "match": names, "server": srv, "tour": (p[6] if len(p) > 6 else None), "estado": st, "sets": [n[0], n[1]], "games": [n[2], n[3]], "pts": n[4:6] if len(n) >= 6 else None, "odds": [oa, ob], "doubles": " / " in names})
    return out


def devig(oa, ob):
    qa, qb = 1 / oa, 1 / ob; lo, hi = .3, 3.
    for _ in range(50):
        k = (lo + hi) / 2; lo, hi = (k, hi) if qa ** k + qb ** k > 1 else (lo, k)
    return qa ** k / (qa ** k + qb ** k)


def model_p(delta, s, sets, games, tour_s, pts=None, server=None):
    """P(A gana) desde el marcador con servicio de A = tour_s+delta, B = tour_s-delta; promedia quien saca (desconocido)."""
    pa, pb = tour_s + delta, tour_s - delta
    r = 0.0
    for sv in ((0, 1) if server is None else (server,)):
        kw = {"pts_a": pts[0], "pts_b": pts[1]} if pts and all(x is not None for x in pts) else {}
        r += tg.live_state_probs(pa, pb, sets[0], sets[1], games[0], games[1], server=sv, n_sims=2500, **kw)["match_prob_a"] / (2 if server is None else 1)
    return r


def implied_delta(p_mkt, sets, games, tour_s, pts=None, server=None):
    lo, hi = -0.14, 0.14
    for _ in range(12):
        d = (lo + hi) / 2
        if model_p(d, 0, sets, games, tour_s, pts, server) < p_mkt: lo = d
        else: hi = d
    return (lo + hi) / 2


def _first_last(n):
    n = n.strip()
    return f"{n.split(', ')[1]} {n.split(', ')[0]}" if ", " in n else n


def calib():
    """Modelo (ratings + marcador + puntos + saque) vs mercado devig por foto, por circuito. Salta tie-breaks (6-6) y partidos sin ratings."""
    import urllib.request, statistics as st
    rows = [json.loads(l) for l in F.open()]; res = []
    for r in rows:
        if r.get("doubles") or r.get("tour") not in ("ATP", "WTA") or r.get("server") is None or r["games"] == [6, 6] or r["estado"] == "Interrumpido": continue
        a, b = [_first_last(x) for x in r["match"].split(" - ")]
        body = {"player_a": a, "player_b": b, "sets_a": r["sets"][0], "sets_b": r["sets"][1], "games_a": r["games"][0], "games_b": r["games"][1], "server": r["server"], "best_of": 3}
        if r.get("pts") and all(isinstance(x, int) and x in (0, 1, 2, 3, 4) or x in ("0", "15", "30", "40", "A") for x in r["pts"]):
            body["pts_a"], body["pts_b"] = [str(x) for x in r["pts"]]
        try:
            q = urllib.request.Request("http://localhost:8001/tennis-live", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}); d = json.loads(urllib.request.urlopen(q, timeout=90).read())
        except Exception: continue
        if d.get("status") != "OK": continue
        pm = devig(*r["odds"]); res.append({"ts": r["ts"], "match": r["match"], "tour": r["tour"], "p_model": d["match_prob_a"], "pregame": d.get("pregame_match_prob_a"), "p_mkt": pm, "gap": d["match_prob_a"] - pm})
    out = {}
    for tour in ("ATP", "WTA"):
        g = [x["gap"] for x in res if x["tour"] == tour]
        if g: out[tour] = {"n_fotos": len(g), "n_partidos": len({x["match"] for x in res if x["tour"] == tour}), "gap_medio_pp": round(100 * st.mean(g), 1), "gap_abs_medio_pp": round(100 * st.mean([abs(x) for x in g]), 1)}
    per = {}
    for x in res: per.setdefault(x["match"], []).append(x)
    out["por_partido"] = {m: {"tour": v[0]["tour"], "modelo_pregame": v[0]["pregame"], "gap_medio_pp": round(100 * st.mean([y["gap"] for y in v]), 1), "n": len(v)} for m, v in per.items()}
    (D / "tennis_live_calibration.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def main():
    cmd = sys.argv[1]
    if cmd == "calib": return calib()
    if cmd == "add":
        ts = sys.argv[2]; rows = parse(sys.stdin.read().splitlines(), ts)
        with F.open("a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print(len(rows), "filas"); return
    rows = [json.loads(l) for l in F.open()]; by = {}
    for r in rows: by.setdefault(r["match"], []).append(r)
    for m, seq in by.items():
        if seq[0]["doubles"]: continue
        tour_s = 0.57 if any(w in m for w in ("Sawangkaew", "Frech", "Sakkari", "Vekic")) else 0.64
        print(f"\n{m}  (servicio base {tour_s})")
        prev = None
        for r in seq:
            if r["estado"] == "Interrumpido": continue
            pm = devig(*r["odds"]); hold = 1 / r["odds"][0] + 1 / r["odds"][1] - 1
            d = implied_delta(pm, r["sets"], r["games"], tour_s, r.get("pts"), r.get("server"))
            mv = "" if prev is None else f"  dFuerza {100*(d-prev):+.2f}pt"
            print(f"  {r['ts']}  sets {r['sets']} juegos {r['games']} pts {r['pts']}  cuotas {r['odds']}  P_mkt(A) {pm:.3f}  margen {100*hold:.1f}%  fuerza_impl {100*d:+.2f}pt{mv}")
            prev = d


if __name__ == "__main__":
    main()
