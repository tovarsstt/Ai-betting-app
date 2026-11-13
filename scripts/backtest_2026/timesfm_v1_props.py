"""TimesFM 2.5 (zero-shot, google-research/timesfm) vs simple baselines for next-game player yards, walk-forward over 2026 weeks 3-9.
Series per player = every game since 2024 (pass yds for QBs, rush yds, rec yds), strictly before the target game."""
import numpy as np, pandas as pd, timesfm, time, json
cols = ["game_id","season","season_type","week","game_date","posteam","play_type","complete_pass","yards_gained","passer_player_name","rusher_player_name","receiver_player_name"]
d = pd.concat([pd.read_csv(f"/tmp/kg/nflverse/pbp_{y}.csv.gz", usecols=cols, low_memory=False, compression="gzip") for y in (2024, 2025, 2026)])
d = d[d.season_type == "REG"]
logs = []
for stat, who, filt in (("passY","passer_player_name", lambda t: t[t.complete_pass == 1]), ("rushY","rusher_player_name", lambda t: t[t.play_type == "run"]), ("recY","receiver_player_name", lambda t: t[t.complete_pass == 1])):
    s = filt(d).groupby([who, "posteam", "game_id", "game_date", "season", "week"]).yards_gained.sum().reset_index().rename(columns={who: "player"}); s["stat"] = stat; logs.append(s)
L = pd.concat(logs).sort_values("game_date")
# player identity = name + stat (team changes allowed); keep regulars: targets need >=6 prior games and a 2026 target game in weeks 3-9
tgt = L[(L.season == 2026) & (L.week >= 3)]
ctx, meta = [], []
for r in tgt.itertuples():
    h = L[(L.player == r.player) & (L.stat == r.stat) & (L.game_date < r.game_date)].yards_gained.values.astype(np.float32)
    if len(h) < 6: continue
    if r.stat == "passY" and np.mean(h) < 120: continue
    if r.stat != "passY" and np.mean(h) < 25: continue
    h26 = L[(L.player == r.player) & (L.stat == r.stat) & (L.game_date < r.game_date) & (L.season == 2026)].yards_gained.values
    ctx.append(h); meta.append({"player": r.player, "stat": r.stat, "week": int(r.week), "actual": float(r.yards_gained), "base_career": float(h.mean()), "base_last8": float(h[-8:].mean()),
                                "base_season": float(h26.mean()) if len(h26) else float(h.mean()), "base_ewm": float(pd.Series(h).ewm(halflife=4).mean().iloc[-1]), "n_ctx": len(h)})
print("targets", len(ctx), flush=True)
m = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=32, horizon_len=128, context_len=512),
                     checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
t = time.time(); pts, qs = [], []
for i in range(0, len(ctx), 64):
    p, q = m.forecast(ctx[i:i + 64], freq=[0] * len(ctx[i:i + 64])); pts += list(p[:, 0]); qs += list(q[:, 0, :])
print("forecast secs", round(time.time() - t), flush=True)
df = pd.DataFrame(meta); df["timesfm"] = pts; qs = np.array(qs)
df["tfm_q10"], df["tfm_q90"] = qs[:, 1], qs[:, 9]   # v1 experimental quantile head: index 0 = mean, 1..9 = q10..q90
df.to_csv("/tmp/wf26/timesfm_v1_props.csv", index=False)
res = {}
for stat, g in df.groupby("stat"):
    res[stat] = {"n": len(g), **{k: round(float((g[k] - g.actual).abs().mean()), 2) for k in ("timesfm", "base_career", "base_last8", "base_season", "base_ewm")},
                 "tfm_80pct_coverage": round(float(((g.actual >= g.tfm_q10) & (g.actual <= g.tfm_q90)).mean()), 3)}
print(json.dumps(res, indent=1))
