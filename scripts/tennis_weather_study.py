#!/usr/bin/env python3
"""tennis_weather_study.py: ¿el clima (calor, viento, lluvia) mueve los juegos totales de tenis MAS ALLA de lo que ya implica el ML de Pinnacle?
Idea tomada de gods-eye-view (capas de clima gratis). Datos: tennis-data.co.uk (/tmp/td/*.xlsx), geocoding + archivo diario de Open-Meteo (gratis, sin llave).
Modelo base: total_juegos ~ f(P(fav) por bandas) + superficie + mejor-de + tour (OLS). Prueba: coeficientes de clima sobre el RESIDUO, solo partidos al aire libre completados.
Salida: data/tennis_weather_study.json. Solo se reporta como efecto si p<0.01 y el signo es estable por ano; si no, 'no mueve'."""
import glob, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path("/tmp/td"); OUT = Path(__file__).parent.parent / "data" / "tennis_weather_study.json"
CACHE = Path(__file__).parent.parent / "data" / "_weather_cache.json"


def power2(oa, ob):
    qa, qb = 1 / oa, 1 / ob; lo, hi = .3, 3.
    for _ in range(50):
        k = (lo + hi) / 2
        if qa ** k + qb ** k > 1: lo = k
        else: hi = k
    return qa ** k / (qa ** k + qb ** k)


def j(u):
    for i in range(3):
        try: return json.load(urllib.request.urlopen(u, timeout=40))
        except Exception: time.sleep(2 + i * 3)
    return None


def geo(loc):
    r = j("https://geocoding-api.open-meteo.com/v1/search?count=1&language=en&name=" + urllib.parse.quote(loc))
    return (r["results"][0]["latitude"], r["results"][0]["longitude"]) if r and r.get("results") else None


def weather(item):
    loc, (la, lo) = item
    r = j(f"https://archive-api.open-meteo.com/v1/archive?latitude={la}&longitude={lo}&start_date=2014-01-01&end_date=2025-12-31&daily=temperature_2m_max,wind_speed_10m_max,precipitation_sum,relative_humidity_2m_mean&timezone=auto")
    return loc, (r or {}).get("daily")


def main():
    rows = []
    for f in sorted(glob.glob(str(SRC / "[mw]20*.xlsx"))):
        d = pd.read_excel(f); d["tour"] = "WTA" if Path(f).name.startswith("w") else "ATP"; rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d = d[(d.Comment == "Completed") & (d.Court == "Outdoor")].dropna(subset=["PSW", "PSL", "Location", "Date"]).copy()
    d = d[(d.PSW > 1) & (d.PSL > 1)]
    sets = ["W1", "L1", "W2", "L2", "W3", "L3", "W4", "L4", "W5", "L5"]
    d[sets] = d[sets].apply(pd.to_numeric, errors="coerce")
    d["games"] = d[sets].fillna(0).sum(axis=1); d = d[d.games > 6]
    d["Date"] = pd.to_datetime(d.Date); d["day"] = d.Date.dt.strftime("%Y-%m-%d")
    d["pfav"] = [max(power2(a, b), 1 - power2(a, b)) for a, b in zip(d.PSW, d.PSL)]
    locs = sorted(d.Location.unique())
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    need = [l for l in locs if l not in cache]
    with ThreadPoolExecutor(6) as ex:
        coords = dict(zip(need, ex.map(geo, need)))
    items = [(l, c) for l, c in coords.items() if c]
    with ThreadPoolExecutor(4) as ex:
        for loc, w in ex.map(weather, items):
            if w: cache[loc] = {"time": w["time"], "t": w["temperature_2m_max"], "wind": w["wind_speed_10m_max"], "rain": w["precipitation_sum"], "rh": w["relative_humidity_2m_mean"]}
    CACHE.write_text(json.dumps(cache))
    idx = {l: {t: i for i, t in enumerate(v["time"])} for l, v in cache.items()}
    def pick(l, day, k):
        i = idx.get(l, {}).get(day); return cache[l][k][i] if i is not None else np.nan
    for k in ("t", "wind", "rain", "rh"):
        d[k] = [pick(l, dy, k) for l, dy in zip(d.Location, d.day)]
    d = d.dropna(subset=["t", "wind", "rain", "rh"]).copy()
    d["bo5"] = (d["Best of"] == 5).astype(float); d["WTA"] = (d.tour == "WTA").astype(float)
    X0 = pd.concat([pd.get_dummies(pd.cut(d.pfav, [.5, .58, .66, .74, .82, .9, 1.01]), dtype=float).iloc[:, 1:], pd.get_dummies(d.Surface, dtype=float).iloc[:, 1:], d[["bo5", "WTA"]]], axis=1)
    X0.columns = [str(c) for c in X0.columns]; X0.insert(0, "c", 1.0)
    y = d.games.to_numpy(float)
    b0 = np.linalg.lstsq(X0.to_numpy(), y, rcond=None)[0]; res = y - X0.to_numpy() @ b0
    from scipy import stats
    out = {"n": int(len(d)), "sd_resid": float(res.std()), "efectos": {}}
    for k, scale, name in (("t", 10, "por +10C (max diario)"), ("wind", 10, "por +10 km/h (max diario)"), ("rain", 5, "por +5 mm de lluvia en el dia"), ("rh", 20, "por +20 pts de humedad")):
        z = (d[k].to_numpy(float) - d[k].mean()) / scale
        Z = np.c_[np.ones(len(z)), z]
        beta = np.linalg.lstsq(Z, res, rcond=None)[0]; e = res - Z @ beta
        se = np.sqrt(e.var(ddof=2) / (z.var() * len(z)))
        p = 2 * (1 - stats.norm.cdf(abs(beta[1] / se)))
        yrs = {int(yr): float(np.polyfit(z[(d.Date.dt.year == yr).to_numpy()], res[(d.Date.dt.year == yr).to_numpy()], 1)[0]) for yr in sorted(d.Date.dt.year.unique()) if ((d.Date.dt.year == yr).sum() > 500)}
        signos = np.mean([np.sign(v) == np.sign(beta[1]) for v in yrs.values()])
        out["efectos"][k] = {"juegos_" + name: float(beta[1]), "se": float(se), "p": float(p), "anos_mismo_signo": float(signos)}
    out["conclusion"] = {k: ("efecto real" if v["p"] < .01 and v["anos_mismo_signo"] >= .75 else "no mueve") for k, v in out["efectos"].items()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
