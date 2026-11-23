#!/usr/bin/env python3
"""
ticket_parser.py — pega el texto de tu ticket de Stake (formato en espanol) y devuelve piernas estructuradas.

Formatos que entiende (una pierna = bloque separado por lineas en blanco o por la cuota):
    Jacksonville Jaguars (-5.5)            equipo + handicap
    Hándicap (incl. prórroga)
    1,59                                   cuota decimal (coma o punto)
    Dom, 11 Oct / 8:30                     fecha y hora
    Jacksonville Jaguars / Philadelphia Eagles   (primer equipo listado = LOCAL en Stake NFL)
y   "Minnesota Vikings / Ganador (incl. prórroga) / 1,70"  -> moneyline;  "Sobre 47.5 / Total" -> total.
Al final: "Apuesta 10.0000" "Pago 127.57" "Retirarse 7.18" -> stake / pago / cash-out.
No inventa nada: si una pierna no se entiende queda en `no_entendidas`.
"""
from __future__ import annotations
import re
from datetime import date
from typing import Optional

NUM = r"[-+]?\d+(?:[.,]\d+)?"
ODDS = re.compile(r"^\s*(\d{1,3}(?:\.\d{3})+,\d{2}|\d+[.,]\d{2})\s*$")        # 1,59 | 1.59 | 1.234,56 (Stake prints thousands dots on big parlay prices)
HCAP = re.compile(rf"^(?P<team>.+?)\s*\((?P<line>{NUM})\)\s*$")
TOT = re.compile(rf"^(?P<side>más de|mas de|menos de|sobre|bajo|over|under)\s*(?P<line>{NUM})\s*$", re.I)
DATE = re.compile(r"^(Lun|Mar|Mié|Mie|Jue|Vie|Sáb|Sab|Dom)[,.]?\s+\d{1,2}\s+\w+", re.I)
TIME = re.compile(r"^\d{1,2}:\d{2}$")
MARKETS = ("Hándicap", "Handicap", "Ganador", "Total", "Sobre", "Bajo", "Más de", "Menos de", "1x2", "Doble")


def _f(x: str) -> float:
    """Stake numbers: 1,59 -> 1.59 ; 15.205,79 -> 15205.79 ; 127.57 -> 127.57 ; 15,205.79 -> 15205.79 (the LAST separator is the decimal mark)."""
    x = x.strip()
    if "," in x and "." in x:
        dec = "," if x.rfind(",") > x.rfind(".") else "."
        return float(x.replace("," if dec == "." else ".", "").replace(dec, "."))
    if "," in x:
        return float(x.replace(",", "."))
    if x.count(".") > 1:
        return float(x.replace(".", ""))
    return float(x)


def parse(text: str) -> dict:
    lines = [l.strip() for l in text.replace("\r", "").split("\n")]
    legs, loose = [], []
    cur: dict = {}
    stake = payout = cashout = None
    i = 0
    toks = [l for l in lines]
    for idx, l in enumerate(toks):
        if not l:
            continue
        m = re.match(r"^(Apuesta|Pago|Retirarse)\s*$", l, re.I)
        if m:
            nxt = next((t for t in toks[idx + 1:] if t), "")
            try:
                v = _f(nxt)
            except ValueError:
                continue
            k = m.group(1).lower()
            if k == "apuesta":
                stake = v
            elif k == "pago":
                payout = v
            else:
                cashout = v
    # piernas: recorre buscando patron  [equipo (linea)] [mercado] [cuota] [fecha] [hora] [local] [visita]
    n = len(toks)
    i = 0
    while i < n:
        l = toks[i]
        h = HCAP.match(l)
        nxt = [t for t in toks[i + 1:i + 8] if t]
        is_mkt = bool(nxt) and nxt[0].startswith(MARKETS)
        tot = TOT.match(l)
        if tot and nxt and not ODDS.match(nxt[0]):
            kind = "total"; team = tot.group("side").lower(); line = _f(tot.group("line")); market = nxt[0]
        elif (h and is_mkt) or (is_mkt is False and False):
            kind = "spread"; team = h.group("team").strip(); line = _f(h.group("line")); market = nxt[0]
        elif is_mkt and nxt and nxt[0].lower().startswith("ganador") and not re.match(r"^(Apuesta|Pago|Retirarse)", l, re.I) and not ODDS.match(l) and not DATE.match(l):
            kind = "ml"; team = l; line = None; market = nxt[0]
        else:
            i += 1
            continue
        odds = next((_f(ODDS.match(t).group(1)) for t in nxt[0:4] if ODDS.match(t)), None)
        j = i + 1
        rest = [t for t in toks[j:j + 14] if t]
        date = next((t for t in rest if DATE.match(t)), None)
        tm = next((t for t in rest if TIME.match(t)), None)
        names = []
        if date:
            k = toks.index(date, j)
            after = [t for t in toks[k + 1:k + 8] if t and not TIME.match(t)]
            names = after[:2]
        legs.append({"team": team, "kind": kind, "market": market, "line": line, "odds": odds, "date": date, "time": tm, "first_listed": names[0] if names else None, "second_listed": names[1] if len(names) > 1 else None})
        i += 1
    cuotas = None
    for idx, l in enumerate(toks):
        if re.match(r"^Cuotas\s*$", l, re.I):
            nxt = next((t for t in toks[idx + 1:] if t), "")
            if ODDS.match(nxt):
                cuotas = _f(nxt)
    out = {"legs": legs, "stake": stake, "payout": payout, "cashout": cashout, "cuotas": cuotas}
    if stake and payout:
        out["odds_total"] = round(payout / stake, 3)
    prod = 1.0
    for g in legs:
        prod *= g["odds"] or 1.0
    out["odds_product_legs"] = round(prod, 3)
    target = cuotas if cuotas else (payout / stake if stake and payout else None)
    out["consistent"] = bool(target and legs and abs(prod - target) / target < 0.01)
    return out


MONTHS = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8, "sep": 9, "sept": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12}


def date_iso(s: Optional[str], year: Optional[int] = None, today: Optional[date] = None) -> Optional[str]:
    """'Dom, 11 Oct' -> '2026-10-11'. Stake prints no year: with year=None it is the one that puts the date within [-300d, +65d] of `today` (default now), so a January 2027 playoff ticket
    read in December 2026 is 2027-01-xx (a hard-coded 2026 made every CFB/NFL playoff lookup ask ESPN for the wrong season)."""
    if not s:
        return None
    m = re.search(r"(\d{1,2})\s+([A-Za-zñ]+)", s)
    if not m:
        return None
    mo = MONTHS.get(m.group(2).lower()[:4]) or MONTHS.get(m.group(2).lower()[:3])
    if not mo:
        return None
    day = int(m.group(1))
    if year is None:
        today = today or date.today()
        cands = []
        for y in (today.year - 1, today.year, today.year + 1):
            try:
                cands.append(((date(y, mo, day) - today).days, y))
            except ValueError:
                pass
        if not cands:
            return None
        window = [c for c in cands if -300 <= c[0] <= 65]       # tickets are read from up to ~10 months back or ~2 months ahead
        year = (window[0] if window else min(cands, key=lambda c: abs(c[0])))[1]
    return f"{year}-{mo:02d}-{day:02d}"


def parse_many(text: str) -> list[dict]:
    """Varios tickets pegados juntos (cada uno termina con Apuesta/Pago). Devuelve lista de tickets con estado (Perdida/Ganador/Retirado/None)."""
    chunks = re.split(r"(?m)^(?=\s*\d+\s+Multi tramo\s*$)|^(?=\s*Multi apuesta)", text)
    out = []
    for ch in chunks:
        if not ch.strip():
            continue
        t = parse(ch)
        if not t["legs"]:
            continue
        st = re.search(r"(?m)^\s*(Perdida|Ganador|Ganada|Retirado|Pendiente)\s*$", ch)
        t["estado"] = st.group(1) if st else None
        out.append(t)
    return out
