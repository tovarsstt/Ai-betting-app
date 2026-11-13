"""Score-only NFL Elo (538-style margin-of-victory multiplier, home field, season regression) computed walk-forward 2023-2026; prediction for each game uses
only games before it. Output: elo_margin (home expected margin) per game_id."""
import numpy as np, pandas as pd
def load():
    fr = []
    for y in (2023, 2024, 2025, 2026):
        d = pd.read_csv(f"/tmp/kg/nflverse/pbp_{y}.csv.gz", usecols=["game_id", "season", "season_type", "week", "game_date", "home_team", "away_team", "total_home_score", "total_away_score", "location"], low_memory=False, compression="gzip")
        d = d[d.season_type.isin(["REG", "POST"])]
        fr.append(d.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), date=("game_date", "first"), home=("home_team", "first"), away=("away_team", "first"),
                                           hs=("total_home_score", "max"), as_=("total_away_score", "max"), loc=("location", "first")).reset_index())
    return pd.concat(fr).sort_values(["date", "game_id"]).reset_index(drop=True)
def run(K=20.0, HFA=48.0, REV=0.33, PPE=25.0):
    g = load(); R = {}; season = None; out = []
    for r in g.itertuples():
        if r.season != season:
            season = r.season; R = {t: 1505 + (1 - REV) * (v - 1505) for t, v in R.items()}
        rh, ra = R.get(r.home, 1505.0), R.get(r.away, 1505.0); hfa = 0.0 if str(r.loc).lower() == "neutral" else HFA
        diff = rh + hfa - ra; out.append((r.game_id, diff / PPE))
        m = r.hs - r.as_; res = 1.0 if m > 0 else 0.0 if m < 0 else 0.5; exp = 1 / (1 + 10 ** (-diff / 400))
        mult = np.log(abs(m) + 1) * 2.2 / (abs(diff if m > 0 else -diff) * 0.001 + 2.2)
        R[r.home] = rh + K * mult * (res - exp); R[r.away] = ra - K * mult * (res - exp)
    return pd.DataFrame(out, columns=["game_id", "elo_margin"])
if __name__ == "__main__":
    e = run(); e.to_csv("/tmp/wf26/elo.csv", index=False); print(len(e), e.tail(3).to_string())
