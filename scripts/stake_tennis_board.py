#!/usr/bin/env python3
"""stake_tennis_board.py: convierte el texto compacto leido de una pagina de partido de tenis de Stake (lineas unidas por '~', decimales con '.') al formato BOARD de tennis_slate_scan
y lo valora (simulacion punto a punto anclada al ML + mezcla 50/50 con el mercado). Tambien calcula probabilidades CONJUNTAS (mismo partido o varios) desde las mismas simulaciones.
Uso: python3 scripts/stake_tennis_board.py <archivo_con_una_linea_por_partido: 'A, X|B, Y|texto~compacto'>"""
import re, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import tennis_slate_scan as ts
import tennis_games_model as tgm


def num(x):
    try: return float(x)
    except Exception: return None


def parse(text, A, B):
    t = [x for x in text.split("~") if x]
    def after(title, n):
        i = next((k for k, x in enumerate(t) if x == title), None)
        return None if i is None else t[i + 1:i + 1 + n]
    m = {"A": A, "B": B, "name": f"{A.split(',')[0]} v {B.split(',')[0]}"}
    g = after("Ganador", 4)
    if g: m["ml"] = (num(g[1]), num(g[3]))
    s1 = after("1st set - ganador", 4)
    if s1: m["set1"] = (num(s1[1]), num(s1[3]))
    ws = {}
    for side, nm in (("A", A), ("B", B)):
        y = after(f"Gana un set {nm}", 4)
        if y: ws[side] = (num(y[1]), num(y[3]))
    if ws: m["wins_set"] = ws
    def pairs_name_line(title, stops):
        """'Nombre (linea)', cuota, 'Nombre (linea)', cuota ... -> [(nombre, linea, cuota)]"""
        i = next((k for k, x in enumerate(t) if x == title), None)
        if i is None: return []
        out = []; j = i + 1
        while j + 1 < len(t) and t[j] not in stops:
            mm = re.match(r"^(.*) \(([+-]?[\d.]+)\)$", t[j])
            if mm and num(t[j + 1]) is not None: out.append((mm.group(1), float(mm.group(2)), num(t[j + 1]))); j += 2
            else: break
        return out
    stops = {"Hándicap de Set", "Hándicap de juego", "Partidos totales", "1st set - total juegos", "Marcador exacto", "Doble resultado (Primer set/Partido)", "Ganador y total", "Total sets", "Sets exacto", "Cualquier set a cero"}
    sh = pairs_name_line("Hándicap de Set", stops)
    if sh:
        d = {}
        for nm, l, o in sh: d[("A" if nm.strip() == A.strip() else "B") + f"{l:+g}"] = o
        m["set_h"] = d
    gh = pairs_name_line("Hándicap de juego", stops); game_h = []
    A_rows = [(l, o) for nm, l, o in gh if nm.strip() == A.strip()]; B_rows = {l: o for nm, l, o in gh if nm.strip() != A.strip()}
    for l, o in A_rows:
        if -l in B_rows: game_h.append((l, o, B_rows[-l]))
    m["game_h"] = game_h
    def totals(title):
        i = next((k for k, x in enumerate(t) if x == title), None)
        if i is None: return []
        out = {}; j = i + 1
        while j + 1 < len(t):
            mm = re.match(r"^(más|menos) de ([\d.]+)$", t[j])
            if not mm: break
            out.setdefault(float(mm.group(2)), {})[mm.group(1)] = num(t[j + 1]); j += 2
        return [(L, v["más"], v["menos"]) for L, v in sorted(out.items()) if "más" in v and "menos" in v and v["más"] > 1.05 and v["menos"] > 1.05]
    m["tot"] = totals("Partidos totales"); m["s1tot"] = totals("1st set - total juegos")
    m.setdefault("s1tot", []); m.setdefault("combo", None); m.setdefault("double", None)
    return m


ALIAS = {"van de Zandschulp, Botic": "Zandschulp, Botic"}      # nombre de Stake -> clave de tennis_serve


def scan_match(m):
    S = ts._simulate(ALIAS.get(m["A"], m["A"]), ALIAS.get(m["B"], m["B"]), ts._devig(*m["ml"]))
    if S is None: return None, None
    P = ts.probs(S)
    # scan() de tennis_slate_scan exige combo/double; los omitimos si no estan
    mm = dict(m); mm["combo"] = m.get("combo") or dict(Ao=1, Bo=1, Au=1, Bu=1, L=22.5); mm["double"] = m.get("double") or 1.0
    bets = [b for b in ts.scan(mm, S) if not (b["basis"] == "MODEL-ONLY" and not m.get("combo"))]
    return bets, (S, P)


if __name__ == "__main__":
    for line in Path(sys.argv[1]).read_text().splitlines():
        A, B, txt = line.split("|", 2); m = parse(txt, A, B); bets, _ = scan_match(m)
        print(m["name"], "ML", m.get("ml"), "game_h", len(m["game_h"]), "tot", len(m["tot"]))
        for b in sorted(bets or [], key=lambda x: -x["p"])[:10]: print(f"   {b['bet']:<34} cuota {b['odds']:<5} p={b['p']:.3f} (modelo {b['model']:.3f}, mercado {b['market'] if b['market'] is None else round(b['market'],3)}) EV {100*b['ev']:+.1f}%")
