#!/usr/bin/env python3
"""soccer_profile.py: perfil de nicho de un partido de futbol (como el de tenis y NFL), con datos REALES de la temporada en curso (football-data.co.uk, gratis, sin llave):
por equipo, ultimos 6 partidos y splits local/visita: goles a favor/en contra, xG a favor/en contra (cuando la fuente lo trae), tiros y tiros a puerta, corners, tarjetas, faltas,
% BTTS, % Over 2.5, % porteria en cero, % de goles en el 1er tiempo, descanso en dias, forma W/D/L, y el arbitro mas reciente de la liga con su promedio de tarjetas.
ES CONTEXTO, NO EDGE (el escaneo de niche stats no supero la linea de cierre). Si el equipo no se encuentra con certeza, lo dice ('faltan'); nunca adivina.
Ligas con datos: E0 E1 SP1 I1 D1 F1 N1 P1 (+ otras si se pide). Uso: python3 scripts/soccer_profile.py "Arsenal" "Chelsea" E0"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import datetime as dt, io, json, re, sys, time, unicodedata, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

SEASON = None
_C: dict = {}
LEAGUES = {"E0": "Premier League", "E1": "Championship", "SP1": "La Liga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1", "N1": "Eredivisie", "P1": "Primeira Liga"}
ALIAS = {"manchester united": "man united", "manchester city": "man city", "nottingham forest": "nott'm forest", "atletico madrid": "ath madrid", "athletic club": "ath bilbao", "real betis": "betis",
         "real sociedad": "sociedad", "rayo vallecano": "vallecano", "inter milan": "inter", "ac milan": "milan", "internazionali": "inter", "bayern munich": "bayern munich", "borussia dortmund": "dortmund",
         "borussia monchengladbach": "m'gladbach", "bayer leverkusen": "leverkusen", "eintracht frankfurt": "ein frankfurt", "paris saint-germain": "paris sg", "olympique marseille": "marseille",
         "olympique lyonnais": "lyon", "wolverhampton wanderers": "wolves", "newcastle united": "newcastle", "tottenham hotspur": "tottenham", "west ham united": "west ham", "leeds united": "leeds",
         "brighton & hove albion": "brighton", "afc bournemouth": "bournemouth", "leicester city": "leicester", "sheffield united": "sheffield united", "sporting cp": "sp lisbon"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()
    return ALIAS.get(s, re.sub(r"\b(fc|cf|afc|sc|ac|club|de|the|real|united|city)\b", " ", s).replace("  ", " ").strip() if s not in ALIAS else ALIAS[s])


def _season() -> str:
    t = dt.date.today(); y = t.year if t.month >= 7 else t.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def league_df(code: str, ttl: int = 6 * 3600) -> pd.DataFrame:
    hit = _C.get(code)
    if hit and time.time() - hit[0] < ttl: return hit[1]
    frames = []
    for season in (_season(), f"{int(_season()[:2]) - 1:02d}{int(_season()[2:]) - 1:02d}"):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv", headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
            d = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig"); d["season"] = season; frames.append(d)
        except Exception:
            pass
        if frames and len(frames[0]) >= 60: break           # con 60+ partidos de esta temporada alcanza; si no, se completa con la anterior
    if not frames: raise RuntimeError(f"sin datos de {code}")
    d = pd.concat(frames, ignore_index=True)
    d["Date"] = pd.to_datetime(d.Date, dayfirst=True, errors="coerce"); d = d.dropna(subset=["Date", "FTHG", "FTAG"]).sort_values("Date").reset_index(drop=True)
    _C[code] = (time.time(), d); return d


def find_team(d: pd.DataFrame, name: str) -> str | None:
    teams = sorted(set(d.HomeTeam) | set(d.AwayTeam)); n = _norm(name)
    ex = [t for t in teams if _norm(t) == n]
    if len(ex) == 1: return ex[0]
    toks = set(n.split())
    cand = [(len(toks & set(_norm(t).split())) / max(len(toks), 1), t) for t in teams]
    cand = sorted(cand, reverse=True)
    if cand and cand[0][0] >= 0.99 and (len(cand) < 2 or cand[1][0] < 0.99): return cand[0][1]
    return None


def _rows(d: pd.DataFrame, team: str, n: int = 6, venue: str | None = None) -> pd.DataFrame:
    h = d[d.HomeTeam == team].assign(side="H"); a = d[d.AwayTeam == team].assign(side="A")
    x = pd.concat([h, a]).sort_values("Date")
    if venue: x = x[x.side == venue]
    return x.tail(n)


def team_stats(d: pd.DataFrame, team: str, n: int = 6, venue: str | None = None) -> dict | None:
    x = _rows(d, team, n, venue)
    if len(x) < 3: return None
    H = x.side == "H"
    def pick(h_col, a_col):
        return np.where(H, x[h_col], x[a_col]) if h_col in x and a_col in x else None
    gf, ga = pick("FTHG", "FTAG"), pick("FTAG", "FTHG")
    out = {"partidos": int(len(x)), "forma": "".join("W" if f > g else "D" if f == g else "L" for f, g in zip(gf, ga)), "goles_favor": round(float(np.mean(gf)), 2), "goles_contra": round(float(np.mean(ga)), 2),
           "btts_pct": round(100 * float(np.mean((gf > 0) & (ga > 0))), 0), "over25_pct": round(100 * float(np.mean(gf + ga > 2.5)), 0), "porteria_cero_pct": round(100 * float(np.mean(ga == 0)), 0)}
    for key, (hc, ac) in {"tiros": ("HS", "AS"), "tiros_puerta": ("HST", "AST"), "corners": ("HC", "AC"), "faltas": ("HF", "AF"), "amarillas": ("HY", "AY"), "xg": ("HxG", "AxG")}.items():
        f, c = pick(hc, ac), pick(ac, hc)
        if f is not None and np.isfinite(np.nanmean(f)):
            out[key + "_favor"] = round(float(np.nanmean(f)), 2); out[key + "_contra"] = round(float(np.nanmean(c)), 2)
    if "HTHG" in x and "HTAG" in x:
        tot = float(np.sum(gf + ga)); h1 = float(np.sum(np.where(H, x.HTHG, x.HTAG) + np.where(H, x.HTAG, x.HTHG)))
        out["goles_1er_tiempo_pct"] = round(100 * h1 / tot, 0) if tot > 0 else None
    out["ultimo_partido"] = str(x.Date.iloc[-1].date()); out["descanso_dias"] = (dt.date.today() - x.Date.iloc[-1].date()).days
    return out


def profile(home: str, away: str, league: str) -> dict:
    out = {"partido": f"{home} vs {away}", "liga": LEAGUES.get(league, league), "faltan": []}
    try:
        d = league_df(league)
    except Exception as e:
        out["faltan"].append(f"datos de la liga {league}: {e!r}"[:100]); return out
    th, ta = find_team(d, home), find_team(d, away)
    for nm, t in ((home, th), (away, ta)):
        if not t: out["faltan"].append(f"no encontre con certeza a '{nm}' en {league} (alias)")
    out["fuente"] = f"football-data.co.uk, temporada {_season()} ({len(d)} partidos en la base)"
    if th: out["local"] = {"equipo": th, "ultimos6": team_stats(d, th), "en_casa": team_stats(d, th, 6, "H")}
    if ta: out["visita"] = {"equipo": ta, "ultimos6": team_stats(d, ta), "de_visita": team_stats(d, ta, 6, "A")}
    if th and ta and out["local"]["ultimos6"] and out["visita"]["ultimos6"]:
        a, b = out["local"]["en_casa"] or out["local"]["ultimos6"], out["visita"]["de_visita"] or out["visita"]["ultimos6"]
        out["lectura"] = {"goles_esperados_aprox": round((a["goles_favor"] + b["goles_contra"]) / 2 + (b["goles_favor"] + a["goles_contra"]) / 2, 2),
                          "corners_totales_aprox": round(((a.get("corners_favor", 0) + b.get("corners_contra", 0)) + (b.get("corners_favor", 0) + a.get("corners_contra", 0))) / 2, 1) if "corners_favor" in a and "corners_favor" in b else None,
                          "btts_promedio_pct": round((a["btts_pct"] + b["btts_pct"]) / 2, 0), "over25_promedio_pct": round((a["over25_pct"] + b["over25_pct"]) / 2, 0),
                          "nota": "promedios de una muestra de 6 partidos: ruido alto, sirven para contexto y para detectar datos raros, no como precio"}
    if "Referee" in d and len(d):
        r = d[d.Referee.notna()].tail(1)
        if len(r): out["arbitro_reciente_liga"] = str(r.Referee.iloc[0])
    out["nota"] = "CONTEXTO, no edge: las niche stats no superaron la linea de cierre en el escaneo (data/niche_stats_scan.json)"
    return out


if __name__ == "__main__":
    print(json.dumps(profile(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "E0"), ensure_ascii=False, indent=1, default=str)[:4000])
