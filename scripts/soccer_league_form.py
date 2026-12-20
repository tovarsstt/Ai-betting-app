"""
soccer_league_form.py: estado reciente de una liga leido de football-data.co.uk (temporada en curso y la anterior, gratis, sin llave).
Repite los partidos en orden, sin mirar el futuro, y guarda:
  * tasa de amarillas de la liga (local y visitante, vida media 80 partidos): la tasa cambia mucho entre temporadas (Serie A 5.09 por partido en 2019-20, 3.29 en 2026-27);
  * razon real/esperado de amarillas del arbitro (solo ligas que lo publican: Premier, Championship);
  * razon real/esperado de amarillas propias y provocadas de cada equipo;
  * razon real/esperado de corners a favor y en contra de cada equipo (esperado = data/soccer/corners_model.json con los precios de cierre).
Las mismas funciones arman los datos de ajuste (scripts/build_soccer_form_models.py) y el contexto en produccion (match_form), asi no se separan.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HP = {"league_hl": 80, "ref_hl": 10, "ref_k": 6, "team_hl": 15, "team_k": 8, "corner_hl": 20, "corner_k": 30}
PRIOR_HY, PRIOR_AY, PRIOR_N = 1.85, 2.1, 20
FEATURES = ["lg_hy", "lg_ay", "ref", "h_card_for", "h_card_drawn", "a_card_for", "a_card_drawn",
            "h_corner_for", "h_corner_against", "a_corner_for", "a_corner_against"]
_CACHE: dict = {}
_WARMING: dict = {}
_CORNERS = Path(__file__).resolve().parent.parent / "data" / "soccer" / "corners_model.json"


def prices(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """x1 = log(P local / P visitante), x2 = logit P(mas 2.5) del cierre sin margen (Pinnacle, si no el promedio); NaN si falta."""
    def pick(*cols):                     # fila por fila: Pinnacle si esta, si no el promedio (las temporadas juntas no traen las mismas columnas)
        out = np.full(len(d), np.nan)
        for c in reversed(cols):
            if c in d:
                v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)
                out = np.where(v > 1, v, out)
        return out
    c1, cx, c2 = pick("PSCH", "AvgCH"), pick("PSCD", "AvgCD"), pick("PSCA", "AvgCA")
    co, cu = pick("PC>2.5", "AvgC>2.5"), pick("PC<2.5", "AvgC<2.5")
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (c1 > 1) & (cx > 1) & (c2 > 1) & (co > 1) & (cu > 1)
        x1 = np.where(ok, np.log(c2 / c1), np.nan)
        x2 = np.where(ok, np.log(cu / co), np.nan)
    return x1, x2


def _corner_expect(cp: dict, lg: str, x1: float, x2: float) -> tuple[float, float]:
    x = (x1, x2, abs(x1))
    out = []
    for side in ("home", "away"):
        p = cp[side]
        out.append(math.exp(p["a"].get(lg, p["a_pooled"]) + sum(b * v for b, v in zip(p["b"], x))))
    return out[0], out[1]


def _new_state() -> dict:
    return {"lg": [0.0, 0.0, 0.0], "ref": {}, "team": {}, "corner": {}}


def _features(S: dict, home: str, away: str, referee: str | None) -> dict:
    lw = S["lg"]
    lh = (lw[0] + PRIOR_HY * PRIOR_N) / (lw[2] + PRIOR_N)
    la = (lw[1] + PRIOR_AY * PRIOR_N) / (lw[2] + PRIOR_N)
    r = S["ref"].get(referee) if referee else None
    k, kc = HP["team_k"], HP["corner_k"]
    t = lambda name: S["team"].get(name, (0.0, 0.0, 0.0, 0.0))
    c = lambda name: S["corner"].get(name, (0.0, 0.0, 0.0, 0.0))
    th, ta, ch, ca = t(home), t(away), c(home), c(away)
    return {"lg_hy": math.log(lh), "lg_ay": math.log(la),
            "ref": math.log((r[0] + HP["ref_k"]) / (r[1] + HP["ref_k"])) if r else 0.0,
            "h_card_for": math.log((th[0] + k) / (th[1] + k)), "h_card_drawn": math.log((th[2] + k) / (th[3] + k)),
            "a_card_for": math.log((ta[0] + k) / (ta[1] + k)), "a_card_drawn": math.log((ta[2] + k) / (ta[3] + k)),
            "h_corner_for": math.log((ch[0] + kc) / (ch[1] + kc)), "h_corner_against": math.log((ch[2] + kc) / (ch[3] + kc)),
            "a_corner_for": math.log((ca[0] + kc) / (ca[1] + kc)), "a_corner_against": math.log((ca[2] + kc) / (ca[3] + kc))}


def _update(S: dict, f: dict, row: dict, corners_exp: tuple[float, float] | None) -> None:
    dl, dr = 0.5 ** (1 / HP["league_hl"]), 0.5 ** (1 / HP["ref_hl"])
    dt_, dc = 0.5 ** (1 / HP["team_hl"]), 0.5 ** (1 / HP["corner_hl"])
    hy, ay = row.get("HY"), row.get("AY")
    if hy is not None and ay is not None and not (math.isnan(hy) or math.isnan(ay)):
        eh, ea = math.exp(f["lg_hy"]), math.exp(f["lg_ay"])
        lw = S["lg"]
        S["lg"] = [lw[0] * dl + hy, lw[1] * dl + ay, lw[2] * dl + 1]
        ref = row.get("Referee")
        if isinstance(ref, str) and ref:
            q = S["ref"].get(ref, (0.0, 0.0))
            S["ref"][ref] = (q[0] * dr + hy + ay, q[1] * dr + eh + ea)
        for team, own, oe, opp, ope in ((row["HomeTeam"], hy, eh, ay, ea), (row["AwayTeam"], ay, ea, hy, eh)):
            q = S["team"].get(team, (0.0, 0.0, 0.0, 0.0))
            S["team"][team] = (q[0] * dt_ + own, q[1] * dt_ + oe, q[2] * dt_ + opp, q[3] * dt_ + ope)
    hc, ac = row.get("HC"), row.get("AC")
    if corners_exp is not None and hc is not None and ac is not None and not (math.isnan(hc) or math.isnan(ac)):
        eh, ea = corners_exp
        for team, fa, fe, ga, ge in ((row["HomeTeam"], hc, eh, ac, ea), (row["AwayTeam"], ac, ea, hc, eh)):
            q = S["corner"].get(team, (0.0, 0.0, 0.0, 0.0))
            S["corner"][team] = (q[0] * dc + fa, q[1] * dc + fe, q[2] * dc + ga, q[3] * dc + ge)


def replay(d: pd.DataFrame, league: str, cp: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Una liga en orden de fecha -> (features ANTES de cada partido, estado final)."""
    cp = cp or json.loads(_CORNERS.read_text())
    d = d.sort_values("Date", kind="stable").reset_index(drop=True)
    x1, x2 = prices(d)
    S, rows = _new_state(), []
    cols = [c for c in ("HomeTeam", "AwayTeam", "HY", "AY", "HC", "AC", "Referee") if c in d]
    for i, row in enumerate(d[cols].to_dict("records")):
        for c in ("HY", "AY", "HC", "AC"):
            row[c] = float(row[c]) if c in row and row[c] is not None and not pd.isna(row[c]) else None
        f = _features(S, row["HomeTeam"], row["AwayTeam"], row.get("Referee") if isinstance(row.get("Referee"), str) else None)
        rows.append(f)
        ce = _corner_expect(cp, league, x1[i], x2[i]) if np.isfinite(x1[i]) and np.isfinite(x2[i]) else None
        _update(S, f, row, ce)
    return pd.DataFrame(rows, columns=FEATURES).assign(x1=x1, x2=x2), S


def _seasons(today: dt.date | None = None) -> tuple[str, str]:
    t = today or dt.date.today()
    y = t.year if t.month >= 7 else t.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}", f"{(y - 1) % 100:02d}{y % 100:02d}"


def league_frame(code: str, ttl: int = 6 * 3600, fetch: bool = True) -> pd.DataFrame:
    """Temporada anterior + en curso de football-data.co.uk, en orden de fecha (cache de 6 horas).
    fetch=False: solo la cache; si no esta, la baja en segundo plano para la proxima consulta y levanta LookupError (no bloquea)."""
    hit = _CACHE.get(code)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    if not fetch:
        _warm(code)
        raise LookupError("not cached yet, downloading in the background for the next request")
    d = _download(code)
    _CACHE[code] = (time.time(), d)
    return d


def _warm(code: str) -> None:
    t = _WARMING.get(code)
    if t is not None and t.is_alive():
        return

    def run():
        try:
            _CACHE[code] = (time.time(), _download(code))
        except Exception:                      # offline: the next request tries again
            pass
    _WARMING[code] = threading.Thread(target=run, daemon=True)
    _WARMING[code].start()


def _download(code: str) -> pd.DataFrame:
    cur, prev = _seasons()
    frames = []
    for season in (prev, cur):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv",
                                                                headers={"User-Agent": "Mozilla/5.0"}), timeout=8).read()
            frames.append(pd.read_csv(io.BytesIO(raw), encoding="latin1", on_bad_lines="skip"))
        except Exception:
            pass
    if not frames:
        raise RuntimeError(f"sin datos de football-data para {code}")
    d = pd.concat(frames, ignore_index=True)
    d["Date"] = pd.to_datetime(d.Date, dayfirst=True, errors="coerce")
    return d.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).sort_values("Date", kind="stable").reset_index(drop=True)


def match_form(code: str, home: str, away: str, referee: str | None = None, fetch: bool = True) -> dict | None:
    """Features de un partido por jugar (mismas que en el ajuste) o None si un equipo no se encuentra con certeza.
    fetch=False: solo cache (LookupError si aun no esta)."""
    import soccer_profile as sp
    d = league_frame(code, fetch=fetch)
    h, a = sp.find_team(d, home), sp.find_team(d, away)
    if not h or not a:
        return None
    _, S = replay(d, code)
    ref = None
    if referee and "Referee" in d:
        known = {r for r in d.Referee.dropna().unique() if isinstance(r, str)}
        same = [r for r in known if r.split()[-1].lower() == referee.split()[-1].lower()]
        ref = referee if referee in known else (same[0] if len(same) == 1 else None)      # apellido solo si es unico
    return {**_features(S, h, a, ref), "league": code, "home": h, "away": a, "referee": ref,
            "matches_seen": int(len(d))}
