"""Walk-forward props check: for each 2026 game, props distributions built ONLY from play-by-play before that game's date, on the walk-forward sim rows.
Targets: QB pass yds, top-2 rushers rush yds, top-3 receivers rec yds per team (players who actually suited up = known pregame from inactives).
Baselines: player's 2026 mean before the game (season-to-date) and last-4 mean. No market prop lines exist for these games, so the 'line' for
over/under hit-rate is the season-to-date mean (an honest stand-in, stated as such)."""
import os, sys, json
for k in ("NUMBA_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k] = "1"
sys.path.insert(0, "/Users/josetovar/Documents/APP AI BETS/scripts"); sys.path.insert(0, "/tmp/wf26")
import numpy as np, pandas as pd
from pathlib import Path
import games as G, nfl_slate_props as sp
g = G.games(); pbp = sp.load_pbp(); calib = pd.DataFrame(columns=["team","sim_pyds","real_pyds","sim_ryds","real_ryds"])
def actual(gid):
    d = pbp[pbp.game_id == gid]; out = {}
    for tm, t in d.groupby("posteam"):
        out[(tm, "passY")] = t[t.complete_pass == 1].groupby("passer_player_name").yards_gained.sum()
        out[(tm, "rushY")] = t[t.play_type == "run"].groupby("rusher_player_name").yards_gained.sum()
        out[(tm, "recY")] = t[t.complete_pass == 1].groupby("receiver_player_name").yards_gained.sum()
    return out
rows = []
for r in g.itertuples():
    f = Path(f"/tmp/wf26/sims/{r.game_id}.npy")
    if not f.exists() or r.week < 3: continue          # need >=2 prior weeks of 2026 for player tables
    X = np.load(f).astype(float); prior = pbp[pbp.game_date < r.date]; act = actual(r.game_id); rng = np.random.default_rng(7)
    for side, tm in ((0, r.home), (1, r.away)):
        played = set(pbp[(pbp.game_id == r.game_id) & (pbp.posteam == tm)][["passer_player_name","rusher_player_name","receiver_player_name"]].stack().dropna().unique())
        qbn = pbp[(pbp.game_id == r.game_id) & (pbp.posteam == tm) & (pbp.pass_attempt == 1)].passer_player_name.value_counts()
        if qbn.empty: continue
        try:
            Pt, _ = sp.build_team(rng, X, side, tm, prior, [], calib, qbn.index[0], {sp.sig(n) for n in played}, True)
        except Exception as e:
            print('build_team failed', tm, repr(e)[:160], flush=True); continue
        for stat, top in (("passY", 1), ("rushY", 2), ("recY", 3)):
            a = act.get((tm, stat), pd.Series(dtype=float)); cand = [(k, np.asarray(v, float)) for k, v in Pt.items() if k.endswith(" " + stat) and not k.startswith("Others")]
            cand = sorted(cand, key=lambda kv: -kv[1].mean())[:top]
            for k, v in cand:
                nm = k.rsplit(" ", 1)[0]
                av = next((float(val) for full, val in a.items() if sp.sig(full) == sp.sig(nm)), 0.0)
                col = {"passY": ("passer_player_name", lambda t: t[t.complete_pass == 1]), "rushY": ("rusher_player_name", lambda t: t[t.play_type == "run"]), "recY": ("receiver_player_name", lambda t: t[t.complete_pass == 1])}[stat]
                hist = col[1](prior[(prior.posteam == tm) & (prior.week >= 1)]); hist = hist[hist[col[0]].map(lambda x: sp.sig(str(x)) == sp.sig(nm))].groupby("game_id").yards_gained.sum()
                if len(hist) < 2: continue
                rows.append({"game_id": r.game_id, "week": r.week, "team": tm, "player": nm, "stat": stat, "actual": av, "sim_med": float(np.median(v)), "sim_mean": float(v.mean()),
                             "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "base_season": float(hist.mean()), "base_last4": float(hist.tail(4).mean()),
                             "p_over_base": float((v > hist.mean()).mean()), "n_prior": int(len(hist))})
    print(r.game_id, len(rows), flush=True)
pd.DataFrame(rows).to_csv("/tmp/wf26/props_eval.csv", index=False); print("PROPS DONE", len(rows))
