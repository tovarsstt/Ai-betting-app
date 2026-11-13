"""Walk-forward 2026: each game simulated with params fitted ONLY on 2023-25 + 2026 weeks before it. Saves raw sim rows per game."""
import os, sys, time, pickle
for k in ("NUMBA_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k] = "1"
sys.path.insert(0, "/Users/josetovar/Documents/APP AI BETS/scripts"); sys.path.insert(0, "/tmp/wf26")
import numpy as np, multiprocessing as mp
from pathlib import Path
import games as G
N_PER_BOOT = int(os.environ.get("NPB", "1000"))
_cache = {}
def par_for(w):
    if w not in _cache:
        import nfl_drive_sim as D
        _cache[w] = D.load_params(Path(f"/tmp/wf26/par_w{w:02d}.pkl"))
    return _cache[w]
def work(row):
    import nfl_drive_sim as D, nfl_slate_box as sb
    gid, w, home, away, qh, qa, neu = row
    out = Path(f"/tmp/wf26/sims/{gid}.npy")
    if out.exists(): return gid, "cached"
    par = par_for(w); K = sb.KEYS; rows = []
    for b, eff in enumerate(par["boots"]):
        g = D.GameSim(par, home, away, qh, qa, eff=eff, seed=2026 * 1000 + b, neutral=bool(neu), avail=None)
        for _ in range(N_PER_BOOT):
            o = g.play_game(); r = [o["score"][0], o["score"][1], o["ot"]]
            for s in (0, 1): r += [o["stat"][s].get(k, 0) for k in K]
            rows.append(r)
    np.save(out, np.asarray(rows, dtype=np.float32)); return gid, len(rows)
if __name__ == "__main__":
    Path("/tmp/wf26/sims").mkdir(exist_ok=True)
    g = G.games(); todo = []
    for w in sorted(g.week.unique()):
        f = Path(f"/tmp/wf26/par_w{w:02d}.pkl")
        while not f.exists(): time.sleep(20)
        sub = g[g.week == w]; todo = [(r.game_id, int(r.week), r.home, r.away, r.qb_home, r.qb_away, bool(r.neutral)) for r in sub.itertuples()]
        t = time.time()
        with mp.get_context("fork").Pool(12) as p: res = p.map(work, todo, chunksize=1)
        print(f"week {w}: {len(res)} games simulated in {time.time()-t:.0f}s", flush=True)
    print("SIM DONE", flush=True)
