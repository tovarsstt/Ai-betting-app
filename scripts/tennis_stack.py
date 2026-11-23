#!/usr/bin/env python3
"""tennis_stack.py: probabilidad CONJUNTA de piernas del mismo partido (ML, set 1, gana un set, hándicap de sets/juegos, totales) desde la misma simulacion punto a punto anclada al ML,
y optimizacion de un ticket entre partidos: maximizar la cuota con P(conjunta) >= objetivo. Stake multiplica las cuotas de piernas correlacionadas en el cupon normal: aqui se mide cuanto vale eso."""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import stake_tennis_board as sb
import tennis_slate_scan as ts


def masks(m, S):
    P = ts.probs(S); r = S["rows"].astype(np.int32); sa, sb_ = r[:, 1], r[:, 2]; mar, tot, s1g = P["mar"], P["tot"], P["s1g"]
    A, B, s1w = P["A"], P["B"], P["s1w"]; L = {}
    a, b = m["A"].split(",")[0], m["B"].split(",")[0]
    def put(lbl, mask, odds, opp=None): L[lbl] = (np.asarray(mask, bool), float(odds), (ts._devig(float(odds), float(opp)) if opp else None))
    if m.get("ml"): put(f"{a} ML", A, m["ml"][0], m["ml"][1]); put(f"{b} ML", B, m["ml"][1], m["ml"][0])
    if m.get("set1"): put(f"{a} gana set 1", s1w == 0, m["set1"][0], m["set1"][1]); put(f"{b} gana set 1", s1w == 1, m["set1"][1], m["set1"][0])
    for side, nm, ms in (("A", a, sa), ("B", b, sb_)):
        if side in m.get("wins_set", {}): put(f"{nm} gana un set", ms >= 1, m["wins_set"][side][0], m["wins_set"][side][1]); put(f"{nm} NO gana un set", ms == 0, m["wins_set"][side][1], m["wins_set"][side][0])
    for k, o in (m.get("set_h") or {}).items():
        side, line = k[0], float(k[1:]); nm = a if side == "A" else b
        mine, opp = (sa, sb_) if side == "A" else (sb_, sa)
        sh = m["set_h"]; opk = ("B" if side == "A" else "A") + f"{-line:+g}"
        if line == -1.5: put(f"{nm} -1.5 sets", (mine == 2) & (opp == 0), o, sh.get(opk))
        elif line == 1.5: put(f"{nm} +1.5 sets", ~((opp == 2) & (mine == 0)), o, sh.get(opk))
    for Ln, oa, ob in m.get("game_h", []):
        put(f"{a} {Ln:+g} games", mar + Ln > 0, oa, ob); put(f"{b} {-Ln:+g} games", -mar - Ln > 0, ob, oa)
    for Ln, o, u in m.get("tot", []): put(f"Over {Ln:g} games", tot > Ln, o, u); put(f"Under {Ln:g} games", tot < Ln, u, o)
    for Ln, o, u in m.get("s1tot", []): put(f"Set1 Over {Ln:g}", s1g > Ln, o, u); put(f"Set1 Under {Ln:g}", s1g < Ln, u, o)
    return L


def family(lbl):
    if lbl.endswith(" ML"): return "ML"
    if lbl.endswith("gana set 1"): return "set1"
    if lbl.endswith("gana un set"): return "ws_" + lbl.replace("NO ", "").rsplit(" gana", 1)[0]
    if lbl.endswith(" sets"): return "set_h"
    if lbl.startswith("Set1 "): return "s1tot"
    if lbl.startswith(("Over ", "Under ")): return "tot"
    return "game_h"


def pareto(items):
    items.sort(key=lambda x: (-x[0], -x[1]))      # por P desc
    out, best = [], 0
    for P, O, lab in items:
        if O > best * 1.0001: out.append((P, O, lab)); best = O
    return out


def match_frontier(L, maxk=5, pmin=0.40, one_per_market=True):
    names = [n for n, v in L.items() if v[0].mean() >= pmin and v[1] > 1.0]
    names.sort(key=lambda n: -L[n][0].mean()); names = names[:22]
    cand = []
    for k in range(1, maxk + 1):
        for c in itertools.combinations(names, k):
            if one_per_market and len({family(x) for x in c}) < k: continue
            mk = np.logical_and.reduce([L[x][0] for x in c]); P = mk.mean()
            # cota por el mercado: P <= min P_mercado de las piernas; si el simulador es mas optimista que el mercado en la pierna mas estricta, se escala
            lo = min(c, key=lambda x: L[x][0].mean()); pm = L[lo][2]
            if pm is not None and L[lo][0].mean() > pm: P = P * pm / L[lo][0].mean()
            if P < pmin: continue
            cand.append((P, float(np.prod([L[x][1] for x in c])), c))
    return pareto(cand)


def combine(fronts, target=0.40):
    states = [(1.0, 1.0, ())]
    for name, fr in fronts:
        new = list(states)
        for P0, O0, lab0 in states:
            for P, O, lab in fr:
                if P0 * P >= target: new.append((P0 * P, O0 * O, lab0 + ((name, lab),)))
        states = pareto(new)
    return states
