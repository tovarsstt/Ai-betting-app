"""
build_cfb_live_state.py — parametros del modelo de estado en vivo de COLLEGE (data/cfb_live_state.json) para nfl_live.state_mean_sd(params=...)
y tabla de jugadas tardias (data/cfb_late_states.npz) para nfl_live.late_final_margins(league='college-football').
Misma forma que el de la NFL: media del margen final local = actual + k*f*spread + sgn*min(1,6f)*(c0+c1*fp+c2*fp^2) + s1*actual*f + s2*actual*sqrt(f);
varianza = a + b*f + c*f*(total-55)/10. Lee el play by play de ESPN (summary) de partidos FBS con linea de cierre y guarda solo el estado ANTES de cada jugada.
Entrada: JSON con [{id, season, spread (local), total, hs, as}, ...] (marcador final y cierre de ESPN core odds); CACHE: jsonl de estados ya bajados (se reanuda).
Uso: python3 scripts/build_cfb_live_state.py PARTIDOS.json CACHE.jsonl
"""
from __future__ import annotations
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "cfb_live_state.json"
URL = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?event={}"
PER_GAME, TOTAL_REF = 40, 55.0
NOTE = ("OLS sobre jugadas FBS 2023-25 (40 por partido, play by play de ESPN, marcador ANTES de la jugada). Validacion entrenando 2023-24 y probando 2025 (915 partidos): "
        "log-loss de lineas alternas 0.3092 (actual + f*spread, sd 15.1*sqrt f) a 0.3009; mejora en todos los tramos (ultimo 10% del juego 0.186 a 0.166). Total (clave 'total'): actual + k*f*total + bola; prueba 2025 log-loss 0.4114 (actual + f*total, sd 15.7*sqrt f) a 0.4080, ultimo 10% 0.212 a 0.189. Solo se usa sin linea en vivo.")


def summary_states(d: dict) -> list[list]:
    """[gsec, local_antes, visita_antes, +1 bola local / -1 visita, yardas a la end zone, down] por jugada de los 4 cuartos."""
    hid = next((c["team"]["id"] for c in d["header"]["competitions"][0]["competitors"] if c["homeAway"] == "home"), None)
    rows, ph, pa = [], 0, 0
    for dr in (d.get("drives") or {}).get("previous", []):
        for p in dr.get("plays", []):
            per, clk, st = (p.get("period") or {}).get("number"), (p.get("clock") or {}).get("displayValue"), p.get("start") or {}
            if per and clk and per <= 4 and st.get("down") in (1, 2, 3, 4) and st.get("yardsToEndzone") is not None and (st.get("team") or {}).get("id"):
                mm, ss = (clk.split(":") + ["0"])[:2]
                rows.append([(4 - per) * 900 + int(mm) * 60 + int(float(ss)), ph, pa, 1 if str(st["team"]["id"]) == str(hid) else -1, st["yardsToEndzone"], st["down"]])
            ph, pa = p.get("homeScore", ph), p.get("awayScore", pa)   # el marcador de la jugada es el de DESPUES: se aplica a la siguiente
    return rows


def state_frame(games: list[dict]) -> pd.DataFrame:
    """PER_GAME jugadas al azar por partido (semilla fija por id) para que ningun partido pese mas que otro."""
    R = []
    for g in games:
        rows = np.array(g["rows"], float)
        if len(rows) < PER_GAME:
            continue
        for gsec, h, a, s, yl, dn in rows[np.random.default_rng(int(g["id"]) % 10**6).choice(len(rows), PER_GAME, replace=False)]:
            R.append((g["id"], g["season"], gsec / 3600, h - a, s, yl, -g["spread"], g["total"], g["hs"] - g["as"], h + a, g["hs"] + g["as"]))
    d = pd.DataFrame(R, columns=["id", "season", "f", "cur", "sgn", "yl", "mu", "total", "fin", "cur_t", "fin_t"]).dropna()
    return d[(d.f > 0) & (d.f <= 1)]


def fit_state(d: pd.DataFrame) -> dict:
    w, fp = np.minimum(1, 6 * d.f), (100 - d.yl) / 100
    X = np.column_stack([d.f * d.mu, d.sgn * w, d.sgn * fp * w, d.sgn * fp ** 2 * w, d.cur * d.f, d.cur * np.sqrt(d.f)])
    rem = (d.fin - d.cur).to_numpy(float)
    b, *_ = np.linalg.lstsq(X, rem, rcond=None)
    V = np.column_stack([np.ones(len(d)), d.f, d.f * (d.total - TOTAL_REF) / 10])
    vb, *_ = np.linalg.lstsq(V, (rem - X @ b) ** 2, rcond=None)
    return {"b": [round(float(x), 4) for x in b], "vb": [round(float(x), 3) for x in vb], "total_ref": TOTAL_REF, "n": int(len(d)), "games": int(d.id.nunique())}


def late_table(games: list[dict], f_max: float = 0.3) -> dict:
    """Todas las jugadas del ultimo 30% del juego desde la OFENSIVA: f, yarda, ventaja, spread (positivo = ofensiva favorita), down y cuanto cambio el margen hasta el final (dO)."""
    R = [(gsec / 3600, yl, s * (h - a), -s * g["spread"], dn, s * (g["hs"] - g["as"]) - s * (h - a))
         for g in games for gsec, h, a, s, yl, dn in g["rows"] if 0 < gsec / 3600 <= f_max]
    A = np.array(R, float).reshape(-1, 6)
    return {k: A[:, i].astype(np.float32) for i, k in enumerate(("f", "yl", "lead_o", "mu_o", "down"))} | {"dO": A[:, 5].astype(np.int16)}


def fit_total(d: pd.DataFrame) -> dict:
    """Total final = actual + k*f*total + min(1,6f)*(c0+c1*fp+c2*fp^2) (la bola cerca de la end zone suma puntos sea de quien sea); varianza como el margen."""
    w, fp = np.minimum(1, 6 * d.f), (100 - d.yl) / 100
    X = np.column_stack([d.f * d.total, w, w * fp, w * fp ** 2])
    rem = (d.fin_t - d.cur_t).to_numpy(float)
    b, *_ = np.linalg.lstsq(X, rem, rcond=None)
    V = np.column_stack([np.ones(len(d)), d.f, d.f * (d.total - TOTAL_REF) / 10])
    vb, *_ = np.linalg.lstsq(V, (rem - X @ b) ** 2, rcond=None)
    return {"b": [round(float(x), 4) for x in b], "vb": [round(float(x), 3) for x in vb]}


def _fetch(g: dict) -> dict | None:
    try:
        d = json.load(urllib.request.urlopen(URL.format(g["id"]), timeout=30))
    except Exception as e:
        print(f"{g['id']}: {e}", file=sys.stderr)
        return None
    return {k: g[k] for k in ("id", "season", "spread", "total", "hs", "as")} | {"rows": summary_states(d)}


if __name__ == "__main__":
    games, cache = json.load(open(sys.argv[1])), Path(sys.argv[2])
    done = {json.loads(l)["id"] for l in cache.open()} if cache.exists() else set()
    with ThreadPoolExecutor(6) as ex, cache.open("a") as f:
        for r in ex.map(_fetch, [g for g in games if g["id"] not in done]):
            if r and r["rows"]:
                f.write(json.dumps(r) + "\n")
    G = [json.loads(l) for l in cache.open()]
    F = state_frame(G)
    P = fit_state(F) | {"total": fit_total(F)}
    OUT.write_text(json.dumps(P | {"note": NOTE}, indent=1))
    T = late_table(G)
    np.savez_compressed(OUT.with_name("cfb_late_states.npz"), **T)
    print(f"{P['games']} partidos, {P['n']} jugadas -> {OUT}; {len(T['f'])} jugadas tardias -> cfb_late_states.npz")
