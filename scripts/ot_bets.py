#!/usr/bin/env python3
"""ot_bets.py: simula el TIEMPO EXTRA de un juego empatado, serie por serie y jugada por jugada (simulador drive por drive desde el empate, 10 min, reglas de OT de la NFL),
y reparte las jugadas entre los jugadores de las apuestas (supuestos de reparto: ver SHARE) para evaluar piernas de jugador acumuladas (ya llevan X y suman lo que hagan en OT).
Lo que el motor NO sabe: quien gana el volado (50/50), quien es el corredor en cada jugada (se reparte por la cuota de acarreos del partido) ni la duracion exacta de cada serie mas alla del simulador.
El simulador empata demasiado en OT (~19% vs ~8% historico NFL): se reportan las dos versiones (cruda y con empates recalibrados a TIE_TARGET)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns

TIE_TARGET = 0.08


def run(home="ATL", away="BAL", score=(23, 23), n_per_boot=250, share=None, seed=11, start=None):
    """-> arrays por juego: ganador (+1 local, -1 visita, 0 empate) y, por jugador, carries/yards/td en OT."""
    S = {"home_rb": 0.85, "away_rb": 0.80, "home_rb_pass_td": 0.10, "away_rb_pass_td": 0.03, **(share or {})}   # parte de las corridas no-QB del equipo que hace el RB1; parte de los TD por pase que recibe
    nds, par = ns._load(); boots = par.get("boots") or [par["eff"]]
    rng = np.random.default_rng(seed)
    qbh, qba = "00-0039917", "00-0035993"
    res = {k: [] for k in ("win", "h_car", "h_yds", "h_td", "b_car", "b_yds", "b_td", "pts_h", "pts_a")}
    for b, eff in enumerate(boots):
        g = nds.GameSim(par, home, away, qbh, qba, eff=eff, seed=300 + b, neutral=False, avail=None)
        for _ in range(n_per_boot):
            o = g.play_game(trace=True, start=start or {"score": list(score), "gsec": 0.0, "poss": None, "yl": None, "timeouts": [3, 3]})
            hs, as_ = o["score"]
            hc = hy = ht = bc = by = bt = 0
            for (nd, q, gs, team, down, ytg, yl, kind, yds, txt) in o["log"]:
                if team == home:      # ATL = local: RB1 Bijan
                    if kind == "RUN" and rng.random() < S["home_rb"]:
                        bc += 1; by += yds
                        if yds >= yl: bt += 1
                    elif kind == "COMP" and yds >= yl and rng.random() < S["home_rb_pass_td"]:
                        bt += 1
                else:                 # BAL = visita: RB1 Henry
                    if kind == "RUN" and rng.random() < S["away_rb"]:
                        hc += 1; hy += yds
                        if yds >= yl: ht += 1
                    elif kind == "COMP" and yds >= yl and rng.random() < S["away_rb_pass_td"]:
                        ht += 1
            res["win"].append(1 if hs > as_ else -1 if hs < as_ else 0)
            res["h_car"].append(hc); res["h_yds"].append(hy); res["h_td"].append(ht); res["b_car"].append(bc); res["b_yds"].append(by); res["b_td"].append(bt)
            res["pts_h"].append(hs - score[0]); res["pts_a"].append(as_ - score[1])
    return {k: np.array(v) for k, v in res.items()}


def weights(win, tie_target=TIE_TARGET):
    t = float(np.mean(win == 0))
    if t <= 0 or t <= tie_target:
        return np.ones(len(win))
    return np.where(win == 0, tie_target / t, (1 - tie_target) / (1 - t))


def evaluate(R, now, w=None):
    """now = {'henry': (yds, car), 'bijan': (yds, car), 'penix_yds': y}. Devuelve probabilidades de cada pierna y de los tickets 1 y 2."""
    w = np.ones(len(R["win"])) if w is None else w
    P = lambda m: float(np.sum(w * m) / np.sum(w))
    hy, hc = now["henry"]; by, _ = now["bijan"]
    atl = R["win"] == 1
    L = {"ATL gana": atl,
         "Henry >74.5 yds": hy + R["h_yds"] > 74.5, "Henry >69.5 yds": hy + R["h_yds"] > 69.5, "Henry >18.5 acarreos": hc + R["h_car"] > 18.5,
         "Bijan >79.5 yds": by + R["b_yds"] > 79.5, "Bijan >80.5 yds": by + R["b_yds"] > 80.5, "Bijan TD": R["b_td"] >= 1, "Penix >199.5 yds": np.ones(len(atl), bool)}
    T1 = L["ATL gana"] & L["Henry >74.5 yds"] & L["Henry >18.5 acarreos"] & L["Bijan >79.5 yds"] & L["Penix >199.5 yds"]
    T2 = L["Henry >69.5 yds"] & L["Henry >18.5 acarreos"] & L["Bijan >80.5 yds"] & L["Bijan TD"]
    out = {k: round(P(v), 4) for k, v in L.items()}
    out["T1"] = round(P(T1), 4); out["T2"] = round(P(T2), 4)
    out["P(ATL)"] = round(P(R["win"] == 1), 4); out["P(BAL)"] = round(P(R["win"] == -1), 4); out["P(empate)"] = round(P(R["win"] == 0), 4)
    return out


if __name__ == "__main__":
    R = run()
    now = {"henry": (70.0, 17.0), "bijan": (86.0, 17.0), "penix_yds": 239.0}
    print("CRUDO     :", evaluate(R, now))
    print("EMPATE 8% :", evaluate(R, now, weights(R["win"])))
    print("OT: carreras medias Henry %.2f ; yardas medias %.1f ; Bijan TD %.1f%% ; puntos medios ATL %.2f BAL %.2f" % (R["h_car"].mean(), R["h_yds"].mean(), 100 * (R["b_td"] >= 1).mean(), R["pts_h"].mean(), R["pts_a"].mean()))
