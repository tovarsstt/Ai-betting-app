import sys, time, pickle
sys.path.insert(0, "/Users/josetovar/Documents/APP AI BETS/scripts")
import nfl_drive_sim as D
from pathlib import Path
for w in range(1, 11):
    out = Path(f"/tmp/wf26/par_w{w:02d}.pkl")
    if out.exists(): continue
    t = time.time()
    par = D.assemble_params(n_boot=6, max_week={2026: w - 1})
    par["kappa_td"] = 1.08
    D.save_params(par, out)
    print(f"week {w}: params from 2023-25 + 2026 weeks 1..{w-1}, {time.time()-t:.0f}s", flush=True)
print("BUILD DONE", flush=True)
