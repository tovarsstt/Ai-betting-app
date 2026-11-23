#!/usr/bin/env python3
"""stake_pnl.py — real P&L from the Stake settled-bets history (data/stake_history/bets.csv): by period, sport, league, weekday, bet type, legs, odds band.

  python3 scripts/stake_pnl.py                # full report to the terminal (+ data/stake_pnl.json)
  python3 scripts/stake_pnl.py --asof 2026-11-22

Refresh the history first (Chrome/pane JS crawl -> scripts/stake_history.py parse). ROI = (returned - staked) / staked, cash-outs count at their payout,
weekday = date of the LAST leg. Open tickets are not in the file. Sport/league are inferred from the leg text (Stake does not label them): see classify().
"""
from __future__ import annotations
import argparse, json, re, sys
from datetime import date, timedelta
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "stake_history" / "bets.csv"
sys.path.insert(0, str(Path(__file__).parent))
from stake_history import NFL, NBA, MLB, NCAAF_HINT, ticket_odds   # reuse the team lists + cash-out-aware ticket odds

CLUBS = {
 "Premier League": "Arsenal|Chelsea|Liverpool|Manchester|Tottenham|Newcastle|Aston Villa|West Ham|Brighton|Everton|Fulham|Wolves|Crystal Palace|Brentford|Bournemouth|Nottingham|Leeds|Sunderland|Burnley",
 "La Liga": "Real Madrid|Barcelona|Atlético|Sevilla|Valencia|Villarreal|Betis|Real Sociedad|Athletic|Girona|Osasuna|Celta|Rayo|Getafe|Mallorca|Alavés|Espanyol|Elche|Levante|Oviedo",
 "Serie A": "Juventus|Inter|Milan|Napoli|Roma|Lazio|Atalanta|Fiorentina|Bologna|Torino|Genoa|Udinese|Sassuolo|Cagliari|Lecce|Parma|Como|Cremonese|Pisa",
 "Bundesliga": "Bayern|Dortmund|Leipzig|Leverkusen|Frankfurt|Stuttgart|Wolfsburg|Freiburg|Hoffenheim|Gladbach|Mainz|Augsburg|Union Berlin|Bremen|Heidenheim|Köln|Hamburg",
 "Ligue 1": "PSG|Paris|Marseille|Lyon|Monaco|Lille|Nice|Rennes|Lens|Strasbourg|Nantes|Toulouse|Brest|Auxerre|Reims|Metz|Lorient|Angers",
 "MLS/otras": "Inter Miami|LA Galaxy|LAFC|Seattle Sounders|Toronto FC|Cruz Azul|América|Chivas|Tigres|Boca|River Plate|Flamengo|Palmeiras|Benfica|Porto|Sporting|Ajax|PSV|Feyenoord|Celtic|Rangers",
}
SOCCER_CUES = r"Empate|Ambos equipos|1x2|Doble Oportunidad|Córners|Tiros de esquina|Totales asiáticos|Tarjetas|Se clasifica|Resultado|1st gol|Mitad|clasifica"
NATIONS = "Argentina|Brasil|Marruecos|Francia|España|Alemania|Inglaterra|Portugal|Países Bajos|Noruega|Japón|México|Suiza|Argelia|Jordania|Haití|Escocia|Uzbekistán|Estados Unidos|Australia|Turquía|Egipto|Colombia|Uruguay|Croacia|Bélgica|Senegal|Canadá|Ecuador|Paraguay|Corea|Irán|Arabia|Túnez|Ghana|Costa de Marfil|Suecia|Austria|Bosnia|Panamá|Cabo Verde|Sudáfrica|Qatar|Nueva Zelanda|Curazao|Chequia|RD Congo|Irak"

WNBA_T = "Aces|Dream|Sky|Wings|Fever|Sparks|Lynx|Liberty|Mercury|Storm|Mystics|Valkyries|Tempo|Fire"
LMB_T = "Saraperos|Dorados de Chihuahua|Pericos|Diablos Rojos|Sultanes|Tigres de Quintana|Charros|Algodoneros|Guerreros de Oaxaca|Olmecas|Leones de Yucatán|Bravos de León|Rieleros|Toros de Tijuana|Acereros|Mariachis|Piratas de Campeche|Conspiradores"
MLB_CUE = r"innings|Strikeouts|Hits|plate appearance|pitches|Carreras|Bases totales|Home Run|Jonrones"
NFL_ONLY = r"Yardas|Touchdown|touchdown|Pases de Touchdown|Acarreo"

def _scores(t: str):
    m = re.search(r"\| (\d{1,3}) \| (\d{1,3}) \| (?:Cuotas|Sí|Gana|[A-ZÁÉ])", t)
    return (int(m.group(1)), int(m.group(2))) if m else None

def classify(t: str, dt: str) -> tuple[str, str]:
    """(sport, league). Month gating separates the overlapping seasons (Cardinals/Giants/Tigers...), final scores separate basketball from football."""
    m = int(dt[5:7]) if dt else 0
    t = str(t)
    if re.search(r"super over|cricket", t, re.I): return "Cricket", "Cricket"
    if re.search(r"Winner - 20|Campe[oó]n|Copa Mundial 20", t) and not re.search(NFL, t): return "Futuros", "Futuros"
    if re.search(rf"\b({LMB_T})\b", t): return "Béisbol", "LMB (México)"
    if re.search(MLB_CUE, t) and re.search(rf"\b({MLB})\b", t) and m in (3, 4, 5, 6, 7, 8, 9, 10, 11): return "Béisbol", "MLB"
    if re.search(rf"\b({WNBA_T})\b", t) and m in (5, 6, 7, 8, 9, 10) and not re.search(rf"\b({NFL})\b", t) or re.search(r"WNBA", t): return "Baloncesto", "WNBA"
    tennis = re.search(r"Gana un set|Set \d|Juegos|games|Sets", t) or re.search(r"\b[A-ZÁÉÍÓÚ][\w'\-áéíóú]+, [A-Z][\w'\-]+ \|", t)
    nfl_hit = bool(re.search(rf"\b({NFL})\b", t)) and m in (8, 9, 10, 11, 12, 1, 2)
    college = bool(re.search(NCAAF_HINT, t) or re.search(r"Cyclones|Cougars|Wolverines|Buckeyes|Gators|Sooners|Mustangs|Seminoles|Longhorns|Orange|Blazers|Illini|Midshipmen|Beavers|Fighting|Rebels|Aggies|Hurricanes", t))
    if nfl_hit and not (college and not re.search(NFL_ONLY, t)): return "NFL", "NFL"
    if re.search(rf"\b({NBA})\b", t) and m in (10, 11, 12, 1, 2, 3, 4, 5, 6, 7): return "Baloncesto", "NBA"
    if tennis: return "Tenis", "Tenis (ATP/WTA)"
    if college:
        sc = _scores(t)
        if re.search(NFL_ONLY, t): return "NCAA", "NCAAF"
        if sc and sum(sc) >= 110: return "NCAA", "NCAAB"
        if re.search(r"Rebotes|Asistencias|Triples", t): return "NCAA", "NCAAB"
        if m in (8, 9, 10) or (m in (11, 12, 1) and (not sc or sum(sc) < 110)): return "NCAA", "NCAAF"
        return "NCAA", "NCAAB"
    if re.search(rf"\b({MLB})\b", t) and m in (3, 4, 5, 6, 7, 8, 9, 10): return "Béisbol", "MLB"
    if re.search(SOCCER_CUES, t) or re.search(rf"\b({NATIONS})\b", t):
        if m in (6, 7) or re.search(rf"\b({NATIONS})\b", t): return "Fútbol", "Fútbol selecciones / Mundial"
        for lg, pat in CLUBS.items():
            if re.search(pat, t): return "Fútbol", lg
        return "Fútbol", "Fútbol clubes (otras)"
    for lg, pat in CLUBS.items():
        if re.search(pat, t): return "Fútbol", lg
    if re.search(NFL_ONLY, t): return "NFL", "NFL"
    return "Otro", "Otro / sin clasificar"

ODDS_BINS = [0, 1.5, 2, 3, 5, 10, 25, 1e9]
ODDS_LABELS = ["<1.5", "1.5-2", "2-3", "3-5", "5-10", "10-25", "25+"]


def roi(d):
    """ROI + hit rate of a set of tickets. A 'hit' is a ticket that returned MORE than it staked: voids (payout == stake) and cash-outs below stake are not wins
    (payout > 0 counted them, inflating every hit rate). An empty set returns NaNs instead of crashing the whole report (round(nan) raises)."""
    s = d.stake.sum(); n = len(d)
    return pd.Series({"n": n, "apostado": round(s, 2), "devuelto": round(d.payout.sum(), 2), "neto": round(d.payout.sum() - s, 2),
                      "ROI%": round((d.payout.sum() - s) / s * 100, 1) if s else float("nan"),
                      "aciertos%": round((d.payout > d.stake).mean() * 100) if n else float("nan")})


def add_bands(d):
    """odds band by the odds the ticket was PLACED at (cash-outs: product of leg prices, or excluded when unknown), half-open [lo, hi) like slip_linter: odds of exactly
    2.00 (the commonest price) used to land in '1.5-2' here and in '2-3' in the linter."""
    return d.assign(banda=pd.cut(ticket_odds(d), ODDS_BINS, right=False, labels=ODDS_LABELS), patas=pd.cut(d.legs, [0, 1, 2, 3, 5, 99], labels=["1", "2", "3", "4-5", "6+"]))


def table(df, by, title, minn=1):
    t = df.groupby(by).apply(roi, include_groups=False)
    t = t[t.n >= minn].sort_values("neto")
    print(f"\n── {title}\n{t.to_string()}")
    return t

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--asof", default=date.today().isoformat()); a = ap.parse_args()
    d = pd.read_csv(CSV); d["date"] = pd.to_datetime(d.date); asof = pd.Timestamp(a.asof)
    d = d[d.date <= asof].copy()                                             # "as of": bets after the reference date must not leak into any period
    cl = [classify(str(t), str(x)[:10]) for t, x in zip(d.txt, d.date)]
    d["sport2"] = [c[0] for c in cl]; d["league"] = [c[1] for c in cl]
    mon = asof - pd.Timedelta(days=asof.weekday())
    nfl_wk = asof - pd.Timedelta(days=(asof.weekday() - 1) % 7)          # semana NFL: martes -> lunes
    periods = {"Ultimos 7 dias": d[d.date > asof - pd.Timedelta(days=7)], "Semana NFL (mar-hoy)": d[d.date >= nfl_wk], "Esta semana (lun-hoy)": d[d.date >= mon], "Semana pasada": d[(d.date >= mon - pd.Timedelta(days=7)) & (d.date < mon)],
               f"Este mes ({asof:%b})": d[(d.date.dt.year == asof.year) & (d.date.dt.month == asof.month)],
               "Ultimos 2 meses": d[d.date > asof - pd.DateOffset(months=2)], "Ultimos 3 meses": d[d.date > asof - pd.DateOffset(months=3)], "Lifetime": d}
    print(f"STAKE P&L al {a.asof}  ({len(d)} apuestas cerradas, {d.date.min():%Y-%m-%d} -> {d.date.max():%Y-%m-%d})")
    print("\n── POR PERIODO\n" + pd.DataFrame({k: roi(v) for k, v in periods.items()}).T.to_string())
    out = {"asof": a.asof, "periods": {k: roi(v).to_dict() for k, v in periods.items()}}
    d3 = periods["Ultimos 3 meses"]
    for nm, by in (("sport2", "DEPORTE"), ("league", "LIGA / COMPETENCIA")):
        out[f"3m_{nm}"] = table(d3, nm, f"{by} — ultimos 3 meses").reset_index().to_dict("records")
        out[f"life_{nm}"] = table(d, nm, f"{by} — lifetime").reset_index().to_dict("records")
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for k, v in (("Ultimos 3 meses", d3), ("Lifetime", d)):
        t = v.groupby("dow").apply(roi, include_groups=False).reindex(order); print(f"\n── POR DIA DE LA SEMANA — {k}\n{t.to_string()}"); out[f"dow_{k}"] = t.reset_index().to_dict("records")
    wk = periods["Esta semana (lun-hoy)"].copy(); wk["dia"] = wk.date.dt.strftime("%a %d")
    print(f"\n── ESTA SEMANA POR DIA\n{wk.sort_values('date').groupby('dia', sort=False).apply(roi, include_groups=False).to_string()}")
    nfl3 = d3[d3.sport2 == "NFL"]; print(f"\n── NFL 3 meses por dia\n{nfl3.groupby('dow').apply(roi, include_groups=False).reindex(order).dropna().to_string()}")
    d3 = add_bands(d3)
    table(d3, "type", "TIPO — ultimos 3 meses"); table(d3, "banda", "CUOTA — ultimos 3 meses"); table(d3, "patas", "PATAS — ultimos 3 meses")
    print(f"\nsin clasificar (Otro): {(d.sport2 == 'Otro').mean():.0%} de las apuestas")
    (ROOT / "data" / "stake_pnl.json").write_text(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    main()
