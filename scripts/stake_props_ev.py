#!/usr/bin/env python3
"""stake_props_ev.py: pega los PROPS de jugador de Stake (el texto de la pagina: 'Jugador (POS)', mercado, 'Ultimos 5: ... linea', 'Sobre x / Debajo y') y devuelve P, cuota justa y EV de cada
mercado que el motor puede valorar. Pregame existen LINEAS ALTERNATIVAS de casi todo: ademas del precio de la linea pegada se imprime la ESCALERA completa (P de Over en 8 lineas) para que
compares con las alternas de Stake. Soportado: yardas de pase/acarreo/recepcion, recepciones, acarreos (motor conjunto: guion + residuos reales del equipo-partido), TD en cualquier momento
(RB1 con logistica; WR/TE/QB con tasa propia encogida y escala por puntos esperados del equipo), intentos/completos de pase (bitacora). Primera mitad / primer cuarto: APROXIMADO por fraccion
del volumen (marcado). NO soportado (se dice): mas largo, primer/ultimo TD, fumbles, patadores. El motor de props NO tiene edge validado contra cierres (corr -0.02): las diferencias grandes
son preguntas (rol, lesion, guion), no ventajas.  Uso: python3 scripts/stake_props_ev.py < props.txt"""
from __future__ import annotations
import re, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import nfl_sgp as S, nfl_sgp_ticket as sg, nfl_sim_service as ns, nfl_ticket as nt

W_MODEL = 0.10      # peso del modelo vs la linea del mercado en props: en 591 props reales mi desviacion contra la linea no predijo el resultado (corr -0.02) -> el mercado manda, el modelo aporta forma y correlacion


def devig2(over: float, under: float) -> float:
    """P(over) sin margen (potencia, 2 vias)."""
    qo, qu = 1 / over, 1 / under; lo, hi = 0.3, 3.0
    for _ in range(60):
        k = (lo + hi) / 2; lo, hi = (k, hi) if qo ** k + qu ** k > 1 else (lo, k)
    return float(qo ** k / (qo ** k + qu ** k))


def anchor(x: np.ndarray, L: float, p_target: float, rng) -> np.ndarray:
    """Desplaza la distribucion simulada x (aditivo, mantiene forma y orden = correlaciones entre piernas) hasta que P(x' > L) = p_target. Binarias: voltea una fraccion al azar."""
    if set(np.unique(x)) <= {0.0, 1.0}:
        m = float(x.mean())
        if abs(p_target - m) < 1e-4: return x
        y = x.copy()
        if p_target > m: idx = np.where(x == 0)[0]; y[idx[rng.random(len(idx)) < (p_target - m) / max(1 - m, 1e-9)]] = 1.0
        else: idx = np.where(x == 1)[0]; y[idx[rng.random(len(idx)) > p_target / max(m, 1e-9)]] = 0.0
        return y
    if np.allclose(x, np.round(x)):                         # conteos / yardas enteras: mezcla entre dos desplazamientos enteros consecutivos para alcanzar EXACTAMENTE p_target
        sft = 0
        while np.mean(x + sft + 1 > L) <= p_target and sft < 300: sft += 1
        while np.mean(x + sft > L) > p_target and sft > -300: sft -= 1
        pa, pb = float(np.mean(x + sft > L)), float(np.mean(x + sft + 1 > L)); f = (p_target - pa) / max(pb - pa, 1e-9)
        return x + sft + (rng.random(len(x)) < f).astype(float)
    lo, hi = -4 * (x.std() + 1), 4 * (x.std() + 1)
    for _ in range(50):
        mid = (lo + hi) / 2
        if float(np.mean(x + mid > L)) < p_target: lo = mid
        else: hi = mid
    return x + (lo + hi) / 2


PLAYER = re.compile(r"^(?P<n>.+?) \((?P<pos>[A-Z]{1,3})\)$"); NUM = re.compile(r"^-?\d+(?:\.\d+)?$"); ODDS = re.compile(r"^(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}$")
FRAC = {"1H": 0.485, "1Q": 0.235}                     # fraccion del volumen del partido (yardas/jugadas) que ocurre en la 1a mitad / 1er cuarto (nflverse 2023-26)
MKT = [("touchdown en cualquier momento", "anytime_td"), ("touchdowns de acarreo", "rush_td"), ("touchdowns recibidos", "rec_td"), ("pases de touchdown", "pass_td"), ("pases de touchdowns", "pass_td"),
       ("yardas por pases", "passing_yards"), ("yardas por acarreo", "rushing_yards"), ("yardas de recepci", "receiving_yards"), ("intentos de acarreo", "carries"), ("intentos de carreras", "carries"),
       ("intentos de pase", "attempts"), ("pases completados", "completions"), ("recepciones", "receptions")]


def _o(t: str) -> float:
    return float(t.replace(".", "").replace(",", "."))             # Stake: 1,87 -> 1.87 ; 1.234,00 -> 1234.0


def ou_probs(x: np.ndarray, L: float) -> tuple[float, float, float]:
    """(P(over), P(push), P(under)) of a simulated stat against line L. Push only exists on an integer line: Stake REFUNDS it (the 2-way prices are conditional on no push)."""
    return float(np.mean(x > L)), float(np.mean(x == L)) if L == int(L) else 0.0, float(np.mean(x < L))


def parse_props(text: str) -> list[dict]:
    lines = [l.strip() for l in text.replace("\r", "").split("\n") if l.strip()]
    out, player, pos, i = [], None, None, 0
    while i < len(lines):
        m = PLAYER.match(lines[i])
        if m: player, pos = m.group("n"), m.group("pos"); i += 1; continue
        if i + 1 < len(lines) and lines[i + 1].lower().startswith("últimos 5") and player:
            mk = lines[i]; j = i + 2; nums = []
            while j < len(lines) and NUM.match(lines[j]): nums.append(float(lines[j])); j += 1
            if j + 3 < len(lines) + 1 and lines[j].lower() == "sobre" and j + 3 < len(lines) and ODDS.match(lines[j + 1]) and lines[j + 2].lower() == "debajo" and ODDS.match(lines[j + 3]) and nums:
                out.append({"player": player, "pos": pos, "market": mk, "line": nums[-1], "last5": nums[:-1], "over": _o(lines[j + 1]), "under": _o(lines[j + 3])}); i = j + 4; continue
        i += 1
    return out


def classify(mk: str):
    t = mk.lower(); per = "1H" if ("1ra mitad" in t or "primera mitad" in t) else "1Q" if ("1er cuarto" in t or "primer cuarto" in t) else None
    base = re.sub(r",?\s*(1ra mitad|1er cuarto|primera mitad|primer cuarto)", "", t).strip()
    for k, v in MKT:
        if base.startswith(k): return v, per
    return None, per


def _logs(): return pd.read_parquet(sg.LOGS)


def _life(name, logs, col, n=17):
    nm = sg._norm(name); c = logs[logs.player_display_name.map(sg._norm) == nm].sort_values(["season", "week"], ascending=False)
    return c


def price_line(x: np.ndarray, L: float, over: float, under: float, rng) -> tuple[np.ndarray, dict]:
    """Blend the simulated stat x with the market for ONE line and price both sides. Returns (x anchored to the blended P(over), row fields).
    On an integer line the 2-way market prices are conditional on no push (Stake refunds a push), so the model is compared to the market as P(over | no push), the anchor
    target is P(over strict) = P(over | no push) * (1 - P(push)), and EV = P(win)*odds + P(push) - 1. Non-integer line: P(push) = 0, same numbers as before."""
    po0, pp0, pu0 = ou_probs(x, L)
    p_mod = po0 / (1 - pp0) if pp0 < 1 else 0.5
    p_mkt = devig2(over, under); p_bl = W_MODEL * p_mod + (1 - W_MODEL) * p_mkt
    x = anchor(x.astype(float), L, p_bl * (1 - pp0), rng)
    po, pp, pu = ou_probs(x, L)
    return x, {"P_modelo_puro": round(p_mod, 4), "P_mercado_sin_margen": round(p_mkt, 4), "media_modelo": round(float(x.mean()), 2), "P_over": round(po + 0.5 * pp, 4),
               "cuota_justa_over": round((1 - pp) / max(po, 1e-6), 2), "EV_over_pct": round(100 * (po * over + pp - 1), 1), "P_under": round(pu + 0.5 * pp, 4),
               "cuota_justa_under": round((1 - pp) / max(pu, 1e-6), 2), "EV_under_pct": round(100 * (pu * under + pp - 1), 1), "P_push": round(pp, 4)}


def price(props: list[dict], home: str, away: str, n_sim: int = 10000, return_arrays: bool = False) -> dict:
    logs = _logs(); sim = ns.simulate_matchup(home, away, n=n_sim, return_arrays=True)
    if sim.get("status") != "OK": return {"status": "SIM_ERROR", "detalle": sim.get("error")}
    M, T = np.asarray(sim["_arrays"][0], float), np.asarray(sim["_arrays"][1], float)
    inj = {i["player"] for i in (sim.get("injuries") or {}).get("items", []) if str(i.get("status", "")).lower() in ("out", "injured reserve", "ir", "doubtful")}
    exp_pts = {home: float((T + M).mean() / 2), away: float((T - M).mean() / 2)}
    engine_stat = {"passing_yards": ("passing_yards", "QB"), "rushing_yards": ("rushing_yards", "RB"), "receiving_yards": ("receiving_yards", "WR"), "receptions": ("receptions", "WR"), "carries": ("carries", "RB")}
    plist, keys, notes = [], {}, []
    for p in props:
        stat, per = classify(p["market"]); p["_stat"], p["_per"] = stat, per
        if p["player"] in inj: p["_skip"] = "OUT/IR segun ESPN"; continue
        if stat in engine_stat and p["pos"] in ("QB", "RB", "WR", "TE", "FB"):
            col, role = engine_stat[stat]
            if stat in ("rushing_yards", "carries") and p["pos"] not in ("RB", "FB"): p["_skip"] = "rushing de no-RB no modelado"; continue
            if stat in ("receiving_yards", "receptions") and p["pos"] == "RB": role = "WR"          # RB que recibe: se trata con el rol WR2 (aprox)
            k = f'{p["player"]}|{col}'
            if k not in keys:
                pl, err = sg.build_player(p["player"], col, role, home, away, logs)
                if err: p["_skip"] = err; continue
                pl["name"] = k; pl["_label"] = p["player"]; keys[k] = pl; plist.append(pl)
            p["_key"] = k
    arrs = S.simulate(plist, script=(M, T), seed=5, home_team=home)["stats"] if plist else {}
    rows = []; keep = {}
    for p in props:
        stat, per = p["_stat"], p["_per"]
        r = {"jugador": p["player"], "pos": p["pos"], "mercado": p["market"], "linea": p["line"], "cuota_over": p["over"], "cuota_under": p["under"], "ultimos5": p["last5"]}
        if p.get("_skip"): r["estado"] = "omitido: " + p["_skip"]; rows.append(r); continue
        x = None; metodo = None
        if "_key" in p:
            x = arrs[p["_key"]].astype(float); metodo = "motor conjunto (guion + residuos reales)"
        elif stat in ("anytime_td", "rush_td", "rec_td"):
            c = _life(p["player"], logs, None); d = pd.read_parquet("nfl-lesiones-modelo/data_cache/player_stats.parquet") if Path("nfl-lesiones-modelo/data_cache/player_stats.parquet").exists() else None
            ps = d[d.player_display_name.map(sg._norm) == sg._norm(p["player"])].sort_values(["season", "week"], ascending=False).head(17) if d is not None else None
            if ps is None or len(ps) < 4: r["estado"] = "omitido: sin bitacora de TDs"; rows.append(r); continue
            tdc = {"anytime_td": ps.rushing_tds.fillna(0) + ps.receiving_tds.fillna(0), "rush_td": ps.rushing_tds.fillna(0), "rec_td": ps.receiving_tds.fillna(0)}[stat]
            team = ps.iloc[0].get("team") if "team" in ps else None; tm = ps.iloc[0].get("recent_team", team)
            rate = (float((tdc >= 1).sum()) + 8 * 0.18) / (len(ps) + 8)                            # tasa de juego con TD, encogida a la base de la liga
            try:
                import roster_moves as _rm; tm = _rm.effective_team(p["player"], tm)
            except Exception: pass
            rng_p = np.random.default_rng(zlib.crc32(f"{p['player']}|{p['market']}".encode()))          # semilla PROPIA de cada prop: antes todos usaban la misma -> TDs perfectamente correlacionados entre jugadores
            own_pts = (T + M) / 2.0 if tm == home else (T - M) / 2.0 if tm == away else np.full(len(M), exp_pts.get(tm, 22.0))
            pt_row = 1 - (1 - min(rate, 0.9)) ** np.clip(own_pts / 22.0, 0.2, 3.0)                      # mas puntos del equipo en ESA simulacion -> mas probabilidad de TD (correlacion con el guion)
            x = (rng_p.random(len(M)) < pt_row).astype(float); metodo = f"tasa propia {rate:.2f} encogida, ligada a los puntos del equipo en cada simulacion"
        elif stat in ("attempts", "completions", "pass_td"):
            colmap = {"attempts": "attempts", "completions": "completions", "pass_td": "passing_tds"}
            d = pd.read_parquet("nfl-lesiones-modelo/data_cache/player_stats.parquet"); ps = d[d.player_display_name.map(sg._norm) == sg._norm(p["player"])].sort_values(["season", "week"], ascending=False)
            col = colmap[stat]; ps = ps[ps.attempts.fillna(0) >= 15].head(17)
            if len(ps) < 4 or col not in ps: r["estado"] = "omitido: poca bitacora"; rows.append(r); continue
            v = ps[col].fillna(0).to_numpy(float); w = 0.5 ** (np.arange(len(v)) / 6.0); mu = float((w * v).sum() / w.sum()); sd = float(np.sqrt((w * (v - mu) ** 2).sum() / w.sum()))
            z = (T - T.mean()) / T.std() * 0.15                                                       # el total simulado mueve un poco el volumen
            x = np.maximum(np.round(mu + sd * np.random.default_rng(zlib.crc32(f"{p['player']}|{p['market']}".encode())).standard_normal(len(M)) + mu * z * 0.5), 0); metodo = f"bitacora propia (media {mu:.1f}, sd {sd:.1f}), sin guion"
        else:
            r["estado"] = "no soportado (mas largo / primer-ultimo TD / fumbles / patadores)"; rows.append(r); continue
        if per:
            f = FRAC[per]; mu = x.mean()
            if stat in ("anytime_td", "rush_td", "rec_td"): x = (np.random.default_rng(zlib.crc32(f"{p['player']}|{p['market']}|{per}".encode())).random(len(x)) < (1 - (1 - x.mean()) ** f)).astype(float)
            else: x = np.maximum(np.round(f * mu + np.sqrt(f) * (x - mu)), 0)
            metodo += f" | {per} APROXIMADO (fraccion {f})"
        L = p["line"]
        x, fields = price_line(x, L, p["over"], p["under"], np.random.default_rng(11))
        keep[(p["player"], p["market"], L)] = x
        r.update(fields); r["metodo"] = metodo
        if stat not in ("anytime_td", "rush_td", "rec_td") and x.max() > 3:                      # escalera de lineas alternas
            qs = np.unique(np.floor(np.percentile(x, [10, 25, 40, 50, 60, 75, 90])) + 0.5); qs = qs[qs > 0]      # sin lineas negativas (piso en 0)
            r["escalera_over"] = [{"linea": float(q), "P_over": round(float(np.mean(x > q)), 3), "cuota_justa": round(1 / max(float(np.mean(x > q)), 1e-6), 2)} for q in qs]
        r["estado"] = "ok"; rows.append(r)
    out = {"status": "OK", "partido": f"{away} @ {home}", "filas": rows, "peso_modelo": W_MODEL}
    if return_arrays: out["_arrays"] = keep; out["_M"] = M; out["_T"] = T
    return out


if __name__ == "__main__":
    txt = sys.stdin.read(); props = parse_props(txt); print(len(props), "props leidos")
    home, away = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("LA", "BUF")
    res = price(props, home, away)
    ok = [r for r in res["filas"] if r.get("estado") == "ok"]
    for r in sorted(ok, key=lambda r: -max(r["EV_over_pct"], r["EV_under_pct"])):
        b = "OVER" if r["EV_over_pct"] >= r["EV_under_pct"] else "UNDER"; ev = max(r["EV_over_pct"], r["EV_under_pct"])
        print(f'{r["jugador"][:20]:20} {r["mercado"][:38]:38} L {r["linea"]:6} modelo {r["media_modelo"]:7} P(over) {100*r["P_over"]:5.1f}%  mejor {b} EV {ev:+6.1f}%  [{r["metodo"][:48]}]')
    print("omitidos/no soportados:", Counter if False else len([r for r in res["filas"] if r.get("estado") != "ok"]))
