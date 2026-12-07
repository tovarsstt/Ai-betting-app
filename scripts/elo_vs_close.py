"""elo_vs_close.py - Elo (score-only, constants from scripts/nfl_elo.py) vs NFL closing spread. One pre-stated test, run once.
H: c > 0 in  result = a + b*line + c*(elo - line)  (p<0.05)  AND  ATS of Elo side at |elo-line|>=2 > 52.4%.
nflverse convention: spread_line > 0 => home favoured by that many; result = home - away. Home covers iff result > spread_line.
Needs ~/.cache/nflverse/games.csv (nflverse/nfldata). Run: python3 scripts/elo_vs_close.py   (offline, no odds API)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nfl_elo as E
import statsmodels.api as sm

g = pd.read_csv(Path.home() / ".cache" / "nflverse" / "games.csv")
fix = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
g["home_team"] = g.home_team.replace(fix); g["away_team"] = g.away_team.replace(fix)
g = g[g.home_score.notna()].sort_values(["gameday", "game_id"]).reset_index(drop=True)

R, season, rows = {}, None, []
for r in g.itertuples():
    if r.season != season:
        season = r.season; R = {t: E.BASE + (1 - E.REV) * (v - E.BASE) for t, v in R.items()}
    rh, ra = R.get(r.home_team, E.BASE), R.get(r.away_team, E.BASE)
    neutral = str(r.location).lower() == "neutral"
    hfa = 0.0 if neutral else E.HFA
    elo_m = (rh + hfa - ra) / E.PPE                       # pregame (before this result is applied)
    rows.append((r.season, r.week, r.game_type, r.gameday, r.spread_line, r.result, elo_m))
    m = r.home_score - r.away_score; res = 1.0 if m > 0 else 0.0 if m < 0 else 0.5
    diff = rh + hfa - ra; exp = 1 / (1 + 10 ** (-diff / 400))
    mult = np.log(abs(m) + 1) * 2.2 / (abs(diff if m > 0 else -diff) * 0.001 + 2.2)
    R[r.home_team] = rh + E.K * mult * (res - exp); R[r.away_team] = ra - E.K * mult * (res - exp)

d = pd.DataFrame(rows, columns=["season", "week", "gtype", "date", "line", "result", "elo"]).dropna(subset=["line", "result"])
d = d[(d.gtype == "REG") & (d.week >= 5)].copy()
for c in ("line", "result", "elo", "season", "week"): d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=["line", "result", "elo"])

def report(x, label):
    x = x.copy(); x["dev"] = x.elo - x.line
    mae_m = (x.result - x.line).abs().mean(); mae_e = (x.result - x.elo).abs().mean()
    X = sm.add_constant(pd.DataFrame({"line": x.line, "dev": x.dev}))
    f = sm.OLS(x.result, X).fit(cov_type="HC1")
    out = [f"{label}: n={len(x)}  MAE mercado {mae_m:.2f} | Elo {mae_e:.2f}  | c={f.params['dev']:+.3f} (p={f.pvalues['dev']:.3f}, IC95 {f.conf_int().loc['dev',0]:+.2f}..{f.conf_int().loc['dev',1]:+.2f})"]
    for th in (2, 3):
        s = x[(x.dev.abs() >= th) & (x.result != x.line)]
        win = np.where(s.dev > 0, s.result > s.line, s.result < s.line)
        n = len(s); p = win.mean() if n else float("nan"); se = (p * (1 - p) / n) ** 0.5 if n else float("nan")
        out.append(f"    ATS lado Elo, |dif|>={th}: {p*100:.1f}% (n={n}, ±{1.96*se*100:.1f}; equilibrio 52.4%)")
    print("\n".join(out))

report(d[(d.season >= 2016) & (d.season <= 2025)], "2016-2025 sem>=5")
report(d[(d.season >= 2016) & (d.season <= 2020)], "2016-2020")
report(d[(d.season >= 2021) & (d.season <= 2025)], "2021-2025")
report(d[d.season == 2026], "2026 sem 5-13")
report(d[(d.season == 2026) & (d.week >= 10)], "2026 sem 10-13 (datos nuevos)")
