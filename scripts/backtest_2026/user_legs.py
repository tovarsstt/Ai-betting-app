"""Extract the user's NFL legs (ML / handicap / total) from the Stake history and attach the walk-forward sim probability of each leg."""
import re, sys, json
sys.path.insert(0, "/tmp/wf26")
import numpy as np, pandas as pd
from pathlib import Path
import games as G
NAMES = {"Arizona Cardinals":"ARI","Atlanta Falcons":"ATL","Baltimore Ravens":"BAL","Buffalo Bills":"BUF","Carolina Panthers":"CAR","Chicago Bears":"CHI","Cincinnati Bengals":"CIN","Cleveland Browns":"CLE","Dallas Cowboys":"DAL","Denver Broncos":"DEN","Detroit Lions":"DET","Green Bay Packers":"GB","Houston Texans":"HOU","Indianapolis Colts":"IND","Jacksonville Jaguars":"JAX","Kansas City Chiefs":"KC","Las Vegas Raiders":"LV","Los Angeles Chargers":"LAC","Los Angeles Rams":"LA","Miami Dolphins":"MIA","Minnesota Vikings":"MIN","New England Patriots":"NE","New Orleans Saints":"NO","New York Giants":"NYG","New York Jets":"NYJ","Philadelphia Eagles":"PHI","Pittsburgh Steelers":"PIT","San Francisco 49ers":"SF","Seattle Seahawks":"SEA","Tampa Bay Buccaneers":"TB","Tennessee Titans":"TEN","Washington Commanders":"WAS"}
MON = {"ene":1,"feb":2,"mar":3,"abr":4,"may":5,"jun":6,"jul":7,"ago":8,"sep":9,"sept":9,"oct":10,"nov":11,"dic":12}
TEAM = "|".join(re.escape(n) for n in NAMES)
def legs_of(txt):
    out = []
    for m in re.finditer(rf"(?P<sel>(?:{TEAM})(?: \((?P<h>[-0-9.]+)\))?|Sobre (?P<ov>[0-9.]+)|Debajo (?P<un>[0-9.]+)) \| (?P<mkt>Ganador \(incl[^|]*\)|Hándicap \(incl[^|]*\)|Total \(incl[^|]*\))(?: \| (?P<odds>\d+,\d+))?(?: \| (?:Ganador|Perdida|Anulado|Retirado))? \| \w+\.?, (?P<d>\d+) (?P<mon>\w+) \| \d+:\d+ \| (?P<t1>{TEAM}) \| (?P<t2>{TEAM})", txt):
        out.append(m.groupdict())
    # SGM header carries the teams once: 'Team1 - Team2 | jue, 12 nov 20:15' then legs without teams
    sg = re.match(rf"\s*Multi apuesta del mismo partido.*?(?P<t1>{TEAM}) - (?P<t2>{TEAM}) \| \w+, (?P<d>\d+) (?P<mon>\w+)", txt)
    if sg:
        for m in re.finditer(rf"(?P<sel>(?:{TEAM})(?: \((?P<h>[-0-9.]+)\))?|Sobre (?P<ov>[0-9.]+)|Debajo (?P<un>[0-9.]+)) \| (?P<mkt>Ganador \(incl[^|]*\)|Hándicap \(incl[^|]*\)|Total \(incl[^|]*\))", txt):
            dd = m.groupdict(); dd.update({"t1": sg["t1"], "t2": sg["t2"], "d": sg["d"], "mon": sg["mon"], "odds": None}); out.append(dd)
    return out
def main():
    bets = pd.read_csv("/Users/josetovar/Documents/APP AI BETS/data/stake_history/bets.csv"); g = G.games()
    rows = []
    for b in bets.itertuples():
        if not isinstance(b.txt, str): continue
        for L in legs_of(b.txt):
            try: dt = pd.Timestamp(2026, MON[L["mon"].lower()], int(L["d"]))
            except Exception: continue
            a, h_ = NAMES[L["t1"]], NAMES[L["t2"]]
            gm = g[(pd.to_datetime(g.date) - dt).abs() <= pd.Timedelta(days=1) & (((g.home == a) & (g.away == h_)) | ((g.home == h_) & (g.away == a)))] if False else \
                 g[((pd.to_datetime(g.date) - dt).abs() <= pd.Timedelta(days=1)) & (((g.home == a) & (g.away == h_)) | ((g.home == h_) & (g.away == a)))]
            if gm.empty: continue
            r = gm.iloc[0]; f = Path(f"/tmp/wf26/sims/{r.game_id}.npy")
            if not f.exists(): continue
            X = np.load(f).astype(float); H, A = X[:, 0], X[:, 1]; M = H - A; T = H + A
            mk = L["mkt"]; sel = L["sel"]
            if mk.startswith("Total"):
                line = float(L["ov"] or L["un"]); p = float((T > line).mean() if L["ov"] else (T < line).mean()); won = (r.hs + r.as_ > line) if L["ov"] else (r.hs + r.as_ < line); kind = "total_" + ("over" if L["ov"] else "under")
            else:
                tm = NAMES[re.sub(r" \(.*", "", sel)]; mt = M if tm == r.home else -M; real = (r.hs - r.as_) if tm == r.home else (r.as_ - r.hs)
                hc = float(L["h"]) if L["h"] else 0.0
                if mk.startswith("Ganador"): p = float((mt > 0).mean() + .5 * (mt == 0).mean()); won = real > 0; kind = "ml"
                else: p = float((mt + hc > 0).mean()); won = real + hc > 0; kind = "handicap"
            odds = float(L["odds"].replace(",", ".")) if L.get("odds") else np.nan
            rows.append({"bet_type": b.type, "date": str(r.date), "game": r.game_id, "kind": kind, "sel": sel, "odds": odds, "implied": 1 / odds if odds == odds else np.nan, "sim_p": p, "won": bool(won), "bet_won": b.payout > 0, "stake": b.stake})
    df = pd.DataFrame(rows); df.to_csv("/tmp/wf26/user_legs.csv", index=False); return df
if __name__ == "__main__":
    df = main(); print(len(df), "NFL legs matched"); print(df.kind.value_counts().to_dict())
