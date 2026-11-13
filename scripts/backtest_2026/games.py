"""2026 REG games table from nflverse pbp (no betting info used by the sim; lines kept only for evaluation)."""
import pandas as pd, numpy as np
P = "/tmp/kg/nflverse/pbp_2026.csv.gz"
def games():
    cols = ["game_id","week","season_type","game_date","home_team","away_team","total_home_score","total_away_score","spread_line","total_line","roof","wind","weather","location","posteam","passer_player_id","passer_player_name","qb_dropback","home_coach"]
    d = pd.read_csv(P, usecols=lambda c: c in cols, low_memory=False, compression="gzip"); d = d[d.season_type == "REG"]
    g = d.groupby("game_id").agg(week=("week","first"), date=("game_date","first"), home=("home_team","first"), away=("away_team","first"), hs=("total_home_score","max"), as_=("total_away_score","max"),
                                 spread=("spread_line","first"), total=("total_line","first"), roof=("roof","first"), wind=("wind","first"), weather=("weather","first"), location=("location","first")).reset_index()
    qb = d[d.qb_dropback == 1].groupby(["game_id","posteam","passer_player_id"]).size().reset_index(name="n").sort_values("n").groupby(["game_id","posteam"]).last().reset_index()
    qbm = {(r.game_id, r.posteam): r.passer_player_id for r in qb.itertuples()}
    g["qb_home"] = [qbm.get((r.game_id, r.home), "x") for r in g.itertuples()]; g["qb_away"] = [qbm.get((r.game_id, r.away), "y") for r in g.itertuples()]
    g["neutral"] = g.location.astype(str).str.lower().eq("neutral")
    return g.sort_values(["week","date"]).reset_index(drop=True)
if __name__ == "__main__":
    g = games(); print(len(g), g.week.value_counts().sort_index().to_dict()); print(g.head(3).to_string())
