#!/usr/bin/env python3
"""tennis_profile.py: perfil OBLIGATORIO de un partido de tenis: donde se juega (torneo, ciudad, altitud, techado, superficie, velocidad de la sede),
saque de cada jugador (ace, 1er saque, puntos ganados al 1er y 2o, salvadas/convertidas de break point), probabilidad de mantener y de romper, forma.
Datos reales: ESPN scoreboard (torneo/sede), tennis-data.co.uk (/tmp/td, historial por sede), data/tennis_serve.json, data/tennis_form.json, Open-Meteo geocoding (altitud).
Si algo falta lo dice en 'faltan': nunca inventa.  Uso: python3 scripts/tennis_profile.py "Jannik Sinner" "Carlos Alcaraz" """
from __future__ import annotations
import glob, json, re, sys, urllib.parse, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _b in (ROOT, ROOT.parent.parent.parent):   # worktree o repo base
    if (_b / "data" / "tennis_serve.json").exists():
        DATA = _b / "data"; break
else:
    DATA = ROOT / "data"
VEN = ROOT / "data" / "tennis_venues.json"
TD = Path("/tmp/td")


def _j(u, t=30):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=t))


def name_key(full: str):
    toks = str(full).replace(".", "").replace(",", " ").split()
    if len(toks) < 2: return None
    if len(toks[-1]) == 1: return (toks[-2].lower(), toks[-1][0].lower())
    return (toks[-1].lower(), toks[0][0].lower())


def build_venues() -> dict:
    """Historial por sede (tennis-data): superficie, % techado, juegos/set, % tiebreak, % favorito gana; altitud via geocoding."""
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(str(TD / "[mw]20*.xlsx"))):
        d = pd.read_excel(f); d["tour"] = "WTA" if Path(f).name.startswith("w") else "ATP"; rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    sets = ["W1", "L1", "W2", "L2", "W3", "L3", "W4", "L4", "W5", "L5"]
    d[sets] = d[sets].apply(pd.to_numeric, errors="coerce")
    d = d[d.Comment == "Completed"].copy()
    d["games"] = d[sets].fillna(0).sum(axis=1)
    d["nsets"] = d[[c for c in sets if c.startswith("W")]].notna().sum(axis=1)
    tb = sum(((d[a] == 7) & (d[b] == 6)) | ((d[a] == 6) & (d[b] == 7)) for a, b in zip(sets[0::2], sets[1::2]))
    d["tb"] = tb
    d = d[d.nsets > 0]
    out = {}
    for (loc, tn), g in d.groupby(["Location", "Tournament"]):
        if len(g) < 60: continue
        out[tn.strip()] = {"ciudad": loc.strip(), "n": int(len(g)), "surface": g.Surface.mode().iat[0], "indoor_share": round(float((g.Court == "Indoor").mean()), 2),
                            "games_per_set": round(float(g.games.sum() / g.nsets.sum()), 2), "tiebreak_per_set": round(float(g.tb.sum() / g.nsets.sum()), 3),
                            "tours": sorted(g.tour.unique().tolist())}
    for tn, v in out.items():
        try:
            r = _j("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + urllib.parse.quote(v["ciudad"]))["results"][0]
            v["elevation_m"] = r.get("elevation"); v["country"] = r.get("country")
        except Exception:
            v["elevation_m"] = None
    allg = np.array([v["games_per_set"] for v in out.values()]); allt = np.array([v["tiebreak_per_set"] for v in out.values()])
    for v in out.values():   # indice de velocidad: percentil medio de juegos/set y tiebreaks (mas alto = mas rapido, mas saque)
        v["speed_pctl"] = round(float((np.mean(allg < v["games_per_set"]) + np.mean(allt < v["tiebreak_per_set"])) / 2), 2)
    VEN.write_text(json.dumps(out, ensure_ascii=False, indent=1)); return out


def venues() -> dict:
    return json.loads(VEN.read_text()) if VEN.exists() else (build_venues() if TD.exists() else {})


def find_event(a: str, b: str) -> dict | None:
    ka, kb = name_key(a), name_key(b)
    for tour in ("atp", "wta"):
        try:
            sb = _j(f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard")
        except Exception:
            continue
        for e in sb.get("events", []):
            for gr in e.get("groupings", []):
                for c in gr.get("competitions", []):
                    ks = {name_key(x.get("athlete", {}).get("displayName", "")) for x in c.get("competitors", [])}
                    if ka in ks and kb in ks:
                        return {"torneo": e.get("name"), "sede": (e.get("venue") or {}).get("displayName"), "cancha": (c.get("venue") or {}).get("court"), "tour": tour.upper(), "fecha": c.get("date")}
    return None


_GEN = {"open", "masters", "atp", "wta", "international", "championships", "cup", "tournament", "classic", "the", "of", "de", "rolex", "bnp", "paribas", "internazionali", "d", "italia", "presented", "by"}


def _toks(t: str) -> set:
    return {w for w in re.findall(r"[a-z]+", (t or "").lower()) if w not in _GEN and len(w) > 2}


def match_venue(ev: dict | None, hint: str | None = None) -> tuple[str | None, dict | None]:
    """Empata por palabras distintivas del torneo (ESPN) contra los torneos del historial; si no, por ciudad de la sede."""
    V = venues()
    et = _toks((ev or {}).get("torneo")) | _toks(hint)
    city = _toks((ev or {}).get("sede"))
    best, sc = None, 0
    for tn, v in V.items():
        t = _toks(tn) | _toks(v.get("ciudad"))
        score = 2 * len(et & t) + len(city & t)
        if score > sc:
            best, sc = tn, score
    return (best, V[best]) if best and sc >= 2 else (None, None)


def hold_prob(p: float) -> float:
    """P(mantener) con prob de ganar punto al saque p (formula exacta del game, deuce incluido)."""
    q = 1 - p
    pre = p**4 * (1 + 4*q + 10*q**2)
    return pre + 20 * p**3 * q**3 * (p**2 / (1 - 2*p*q))


def player(name: str) -> dict:
    S = json.load(open(DATA / "tennis_serve.json"))["players"]
    try: F = json.load(open(DATA / "tennis_form.json"))["players"]
    except Exception: F = {}
    k = name_key(name); key = f"{k[0]}|{k[1]}" if k else None
    s, f = S.get(key), F.get(key)
    if not s: return {"jugador": name, "datos_saque": False}
    p_srv = s["first_serve_pct"] * s["first_serve_win_pct"] + (1 - s["first_serve_pct"]) * s["second_serve_win_pct"]
    r = {"jugador": name, "datos_saque": True, "n_partidos_ponderados": s["n"], "ace_pct": round(s["ace_rate"] * 100, 1), "primer_saque_pct": round(s["first_serve_pct"] * 100, 1),
         "gana_1er_saque": round(s["first_serve_win_pct"] * 100, 1), "gana_2o_saque": round(s["second_serve_win_pct"] * 100, 1), "puntos_al_saque": round(p_srv * 100, 1),
         "mantiene_game_pct": round(hold_prob(p_srv) * 100, 1), "bp_salvados_pct": round(s["bp_save_pct"] * 100, 1), "bp_convertidos_pct": round(s["bp_convert_pct"] * 100, 1), "_p_srv": p_srv}
    if f: r["forma"] = {k_: f.get(k_) for k_ in ("form", "streak", "decider", "tb", "comeback")}
    return r


def profile(a: str, b: str, hint: str | None = None) -> dict:
    ev = find_event(a, b)
    loc, v = match_venue(ev, hint)
    pa, pb = player(a), player(b)
    faltan = []
    if not ev: faltan.append("torneo/sede (no encontre el partido en la cartelera ESPN de hoy)")
    if not v: faltan.append("historial de la sede (superficie/velocidad)")
    for p in (pa, pb):
        if not p["datos_saque"]: faltan.append(f"estadisticas de saque de {p['jugador']}")
    out = {"partido": f"{a} vs {b}", "evento": ev, "sede": ({"torneo_historial": loc, **v} if v else None), "A": pa, "B": pb, "faltan": faltan}
    if pa["datos_saque"] and pb["datos_saque"]:
        # prob de romper = 1 - mantener del rival (punto al saque del rival; sin ajuste por resto: no hay estadistica de resto por jugador en la fuente)
        out["romper"] = {"A_rompe_a_B_pct": round(100 - hold_prob(pb["_p_srv"]) * 100, 1), "B_rompe_a_A_pct": round(100 - hold_prob(pa["_p_srv"]) * 100, 1),
                         "nota": "usa el saque del rival tal cual; el resto de cada jugador no esta en la fuente"}
    for p in (pa, pb): p.pop("_p_srv", None)
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        v = build_venues(); print(len(v), "sedes"); sys.exit()
    print(json.dumps(profile(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None), ensure_ascii=False, indent=1))
