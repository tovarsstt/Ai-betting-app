"""tennis_tilt.py — re-ponderacion de la simulacion v2 para que el MARGEN de juegos coincida con la distribucion empirica de partidos de tour (ver tennis_ml_calibration.py)."""
from pathlib import Path

_TM = None


def tilt_weights(r, p_a: float, tour: str, bo: int = 3, offset: float = 0.0):
    """Pesos de re-muestreo para que la distribucion de MARGEN de juegos del favorito coincida con la empirica de partidos de TOUR (Pinnacle, 55k partidos; ver tennis_ml_calibration.py).
    El simulador v2 subestima las colas grandes (P(fav -5.5) 0.38 vs 0.44 real con P=.78). Los pesos se calculan por separado para victorias y derrotas del favorito, asi que
    P(favorito gana) queda EXACTAMENTE en el ancla del ML y el resto de variables (total de juegos, sets) conservan su relacion con el margen. None si no hay celda."""
    import json, numpy as np
    global _TM
    if _TM is None:
        _TM = json.loads((Path(__file__).parent.parent / "data" / "line_model_tennis.json").read_text())
    p_fav = max(p_a, 1 - p_a)
    band = int(np.digitize(p_fav, [0.5, 0.58, 0.66, 0.74, 0.82, 0.90, 1.0001]) - 1)
    cell = (_TM.get("margin_fav") or {}).get(f"{tour}|{bo}|{band}")
    if not cell or cell.get("source") != "tennis-data Pinnacle":
        return None
    h = np.array(cell["hist"], float); m_grid = np.arange(-40, 41)
    fav_is_a = p_a >= 0.5
    mfav = np.asarray(r["margin"]) * (1 if fav_is_a else -1)
    mfav = np.clip(np.round(mfav).astype(int), -40, 40)
    # raking (IPF): (1) margen del favorito = pmf empirica de tour (por lado, asi P(fav gana) queda en el ancla) y (2) total de juegos = el del simulador ORIGINAL (conserva lo especifico de los jugadores)
    n = len(mfav)
    tot = np.clip(np.round(np.asarray(r["total"]) + offset).astype(int), 0, 79)
    tot_target = np.bincount(tot, minlength=80) / n
    side_tgt = []
    for sign, p_side in ((1, p_fav), (-1, 1 - p_fav)):
        t = np.where((m_grid * sign) > 0, h, 0.0); side_tgt.append((sign, p_side, t / max(t.sum(), 1e-12)))
    sets_t = cell.get("sets")
    sa = np.asarray(r["sets"])
    fs, os_ = (sa[:, 0], sa[:, 1]) if fav_is_a else (sa[:, 1], sa[:, 0])
    cat = np.where((fs == 2) & (os_ == 0), 0, np.where((fs == 2) & (os_ == 1), 1, np.where((os_ == 2) & (fs == 1), 2, 3)))     # 2-0, 2-1, 1-2, 0-2 (favorito primero)
    w = np.full(n, 1.0 / n)
    for _ in range(50):          # IPF convergence: 14 left the total-games marginal off by >1pp for some pairs (e.g. Svitolina/Li); 50 gets it under 0.1pp, still trivial cost
        for sign, p_side, tgt in side_tgt:                                      # paso 1: margen por lado
            sel = (mfav * sign) > 0
            cur = np.bincount(mfav[sel] + 40, weights=w[sel], minlength=81)
            tgt_mass = p_side * tgt
            ratio = np.where(cur > 0, tgt_mass / np.maximum(cur, 1e-15), 0.0)
            w[sel] = w[sel] * ratio[mfav[sel] + 40]
        w[mfav == 0] = 0.0
        w = w / w.sum()
        cur_t = np.bincount(tot, weights=w, minlength=80)                       # paso 2: total de juegos
        ratio_t = np.where(cur_t > 0, tot_target / np.maximum(cur_t, 1e-15), 0.0)
        w = w * ratio_t[tot]; w = w / w.sum()
        if sets_t:                                                              # paso 3: marcador en sets (la simulacion cruda sobreestima el 2-1 de la favorita)
            f20, f21, o21, o20 = sets_t["fav20"], sets_t["fav21"], sets_t["opp21"], sets_t["opp20"]
            tg = np.array([p_fav * f20 / max(f20 + f21, 1e-9), p_fav * f21 / max(f20 + f21, 1e-9), (1 - p_fav) * o21 / max(o21 + o20, 1e-9), (1 - p_fav) * o20 / max(o21 + o20, 1e-9)])   # condicional por lado, escalado al ANCLA (no a la frecuencia de la banda)
            cur_c = np.bincount(cat, weights=w, minlength=4)
            w = w * np.where(cur_c > 0, tg / np.maximum(cur_c, 1e-15), 0.0)[cat]; w = w / w.sum()
    return w / w.sum()
