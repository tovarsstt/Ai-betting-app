#!/usr/bin/env python3
"""live_parlays.py: valora parlays en vivo con UNA simulacion conjunta (mismos partidos simulados para todas las patas del mismo juego).

  python3 scripts/live_parlays.py TICKETS.json [--dir SLATE_DIR] [--n 300000] [--m 8]

TICKETS.json (privado, fuera del repo): {"tickets": {"A": {"stake": 5, "pay": 56.15, "legs": [LEG, ...]}}}
  LEG = {"t":"yds","g":"IND@PHI","tm":"IND","pl":"Taylor","stat":"rushY","line":70.5,"cur":17}      yardas del jugador (suma lo ya hecho + lo que queda)
      | {"t":"cnt","g":"BUF@GB","tm":"GB","pl":"Love","stat":"passTD","line":1.5,"cur":1}                 conteo (TD de pase): cur + los que faltan > line
      | {"t":"atd","g":"KC@CIN","tm":"KC","pl":"Kelce"}                                            touchdown en cualquier momento (aun sin anotar)
      | {"t":"ml","g":"DEN@NYJ","side":"away"} | {"t":"spread","g":"ATL@CLE","side":"home","line":-11.5} | {"t":"tt","g":"CHI@MIA","side":"away","line":32.5}
Estado en vivo (marcador, reloj) viene de ESPN. Lo que queda del juego: x_rem = f*mu + sqrt(f)*(x-mu) (movimiento browniano: la media escala con el tiempo, la desviacion con su raiz), lo que conserva la correlacion guion/jugador.
Mejora de sesgo: la media de cada jugador se encoge hacia su promedio real de 2026 (peso m juegos de prior = --m): factor = (m*sim + n*real)/(m+n)/sim; igual para P(TD) con Beta. --m 1e9 = sim cruda."""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def remaining(x: np.ndarray, w: np.ndarray, f: float) -> np.ndarray:
    """lo que queda de una variable acumulada cuando falta la fraccion f del juego (f=1: el juego completo)"""
    mu = float((w * x).sum())
    return f * mu + np.sqrt(f) * (x - mu)


def remaining_count(x: np.ndarray, f: float, rng) -> np.ndarray:
    """TD o conteos que faltan: Poisson con la tasa simulada de cada juego por la fraccion que queda"""
    return rng.poisson(np.maximum(x, 0.0) * f)


def shrink_factor(sim_mean: float, real_mean: float, n: int, m: float) -> float:
    return 1.0 if sim_mean <= 0 or n == 0 else (m * sim_mean + n * real_mean) / (m + n) / sim_mean


def shrink_p(p_sim: float, td_games: int, n: int, m: float) -> float:
    return (m * p_sim + td_games) / (m + n)


# efecto del marcador sobre lo que queda (nflverse 2023-26, 2046 equipo-juegos, ajustado por promedio propio): cada punto de ventaja al medio tiempo
# cambia las yardas de la 2a mitad en -1.4% (pase) y +0.8% (carrera). Fuera de muestra 2026: MAE pase 42.6 -> 39.1, carrera 25.4 -> 25.0.
LEAD_COEF = {"passY": -0.014, "recY": -0.014, "rushY": 0.008}


def lead_factor(stat: str, lead: float, f: float) -> float:
    """multiplicador de las yardas que quedan segun el marcador (lead = puntos a favor del equipo del jugador). Pleno con la mitad jugada; se diluye antes."""
    w = min(1.0, max(0.0, (1.0 - f) / 0.5))
    return float(np.clip(1.0 + LEAD_COEF[stat] * lead * w, 0.5, 1.5))


def frac_left(st: dict) -> float:
    if st["state"] == "pre": return 1.0
    if st["state"] == "post": return 0.0
    mm, ss = (int(x) for x in st["clock"].split(":")[:2]); q = st["period"]
    return max(((4 - q) * 15 + mm + ss / 60) / 60, 0.01) if q <= 4 else 0.05


def live_state() -> dict:
    import nfl_sim_service as ns
    out = {}
    for e in ns._fetch("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates=" + pd.Timestamp.now("America/New_York").strftime("%Y%m%d"))["events"]:
        c = {x["homeAway"]: x for x in e["competitions"][0]["competitors"]}; ab = lambda s: ns._ABBR_ALIASES.get(c[s]["team"]["abbreviation"], c[s]["team"]["abbreviation"])
        s = e["status"]; out[f"{ab('away')}@{ab('home')}"] = {"state": s["type"]["state"], "period": s.get("period", 0), "clock": s.get("displayClock", "0:00"), "a": int(c["away"]["score"] or 0), "h": int(c["home"]["score"] or 0), "det": s["type"]["shortDetail"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("tickets"); ap.add_argument("--dir", default=None); ap.add_argument("--n", type=int, default=300_000); ap.add_argument("--m", type=float, default=8.0); ap.add_argument("--score", action="append", default=[], help="corrige el marcador de ESPN (va con retraso): KC@CIN=13-20 (visitante-local)")
    a = ap.parse_args(argv)
    import pickle
    import nfl_sim_service as ns
    from nfl_slate_final import tilt
    from nfl_slate_report import dk_lines, devig_ml
    from nfl_slate_props import latest_slate_dir, load_pbp
    sd = Path(a.dir or latest_slate_dir()); allp = pickle.load(open(sd / "slate_props.pkl", "rb")); summ = {f"{r['away']}@{r['home']}": r for r in json.loads((sd / "slate_summary.json").read_text())}
    T = json.loads(Path(a.tickets).read_text())["tickets"]; live = live_state()
    for o in a.score:
        g, sc = o.split("="); live[g]["a"], live[g]["h"] = (int(x) for x in sc.split("-"))
    rng = np.random.default_rng(11)
    logs = pd.read_parquet(HERE.parent / "data" / "nfl_player_logs.parquet"); logs = logs[logs.season == logs.season.max()]
    pbp = load_pbp(None); pbp = pbp[pbp.season == pbp.season.max()] if "season" in pbp else pbp
    import nfl_slate_final as nf
    sb = {}
    for e in ns._fetch("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates=" + pd.Timestamp.now("America/New_York").strftime("%Y%m%d"))["events"]:
        c = {x["homeAway"]: x for x in e["competitions"][0]["competitors"]}; ab = lambda s: ns._ABBR_ALIASES.get(c[s]["team"]["abbreviation"], c[s]["team"]["abbreviation"]); sb[f"{ab('away')}@{ab('home')}"] = e["id"]
    games = sorted({l["g"] for t in T.values() for l in t["legs"]}); S = {}
    for g in games:
        P = allp[g]["P"]; line = dk_lines(sb[g]); w = nf.tilt(P["M"], P["T"], devig_ml(line["home_ml"], line["away_ml"]), line["total"])
        S[g] = {"w": w, "idx": rng.choice(len(w), a.n, p=w), "f": frac_left(live[g]), "st": live[g], "P": P}

    def leg_outcome(l, m):
        s = S[l["g"]]; P, w, ix, f, st = s["P"], s["w"], s["idx"], s["f"], s["st"]
        if l["t"] in ("ml", "spread", "tt"):
            Hh, Aa = (st["h"] + remaining(P["H"], w, f), st["a"] + remaining(P["A"], w, f)) if f < 1 else (P["H"], P["A"])
            Hh, Aa = Hh[ix], Aa[ix]
            if l["t"] == "tt": return (Aa if l["side"] == "away" else Hh) > l["line"]
            mg = Hh - Aa if l["side"] == "home" else Aa - Hh
            return mg > (l.get("line", 0) * -1 if l["t"] == "spread" else 0)
        key = next(k for k in P if k.startswith(l["tm"] + "|") and l["pl"].lower() in k.lower() and k.endswith(" " + ("ATD" if l["t"] == "atd" else l["stat"])))
        x = np.asarray(P[key], float); pre = float((w * x).sum())
        if l["t"] == "cnt": return (l["cur"] + remaining_count(x[ix], f, rng)) > l["line"] if f < 1 else x[ix] > l["line"]
        if l["t"] == "atd":
            nm = key.split("|", 1)[1].rsplit(" ", 1)[0]; d = pbp[(pbp.posteam == l["tm"]) & ((pbp.rusher_player_name == nm) | (pbp.receiver_player_name == nm))]
            n, td = d.game_id.nunique(), d[((d.rush_touchdown == 1) | (d.pass_touchdown == 1))].game_id.nunique()
            p = shrink_p(pre, td, n, m); l["_info"] = f"{nm} P(TD) sim {pre:.2f} real {td}/{n} -> {p:.2f}"
            return rng.random(a.n) < 1 - (1 - p) ** f
        col = {"passY": "passing_yards", "rushY": "rushing_yards", "recY": "receiving_yards"}[l["stat"]]
        r = logs[(logs.team == l["tm"]) & logs.player_display_name.str.contains(l.get("hist", l["pl"]), case=False, regex=False)][col]
        fac = shrink_factor(pre, float(r.mean()) if len(r) else 0.0, len(r), m); l["_info"] = f"{key} media sim {pre:.0f} real {r.mean():.0f} (n={len(r)}) factor {fac:.2f}"
        y = np.maximum(x * fac, 0.0); y = np.maximum(remaining(y, w, f), 0.0)[ix] if f < 1 else y[ix]
        if f < 1: lead = (st["h"] - st["a"]) if l["tm"] == l["g"].split("@")[1] else (st["a"] - st["h"]); lf = lead_factor(l["stat"], lead, f); y = y * lf; l["_info"] += f" lider {lead:+d} factor marcador {lf:.2f}"
        return (l["cur"] + y) > l["line"] if f < 1 else y > l["line"]
    out, won = {}, {}
    for name, t in T.items():
        ok = np.ones(a.n, bool)
        for l in t["legs"]:
            o = leg_outcome(l, a.m); ok &= o; l["_p"] = float(o.mean())
        won[name] = ok; out[name] = float(ok.mean())
    print(f"m={a.m}  n={a.n}")
    for name, t in T.items():
        print(f"{name}: apuesta {t['stake']} pago {t['pay']}  P={out[name]*100:.2f}%  EV={out[name]*t['pay']-t['stake']:+.2f}   patas " + ", ".join(f"{l['_p']*100:.0f}%" for l in t["legs"]))
        for l in t["legs"]:
            if "_info" in l: print("     ", l["_info"])
    # los parlays de un mismo juego comparten muestras de ese juego; juegos distintos son independientes: los resultados conjuntos salen de las mismas filas
    stake = sum(t["stake"] for t in T.values()); net = sum(won[k] * T[k]["pay"] for k in T) - stake
    print(f"TOTAL apostado {stake:.2f} | neto esperado {net.mean():+.2f} | mediana {np.median(net):+.2f} | P(ningun parlay) {(~np.any([won[k] for k in T], axis=0)).mean()*100:.1f}% | P(neto>0) {(net>0).mean()*100:.1f}% | P(neto>=+20) {(net>=20).mean()*100:.1f}% | p5 {np.percentile(net,5):+.1f} p95 {np.percentile(net,95):+.1f}")
    return out, net


if __name__ == "__main__":
    main()
