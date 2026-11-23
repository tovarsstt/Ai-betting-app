#!/usr/bin/env python3
"""wf_backtest.py: backtest WALK-FORWARD del simulador completo. Para cada bloque de semanas se REENTRENA el simulador con datos estrictamente anteriores al bloque
(2023.. + semanas previas de la temporada) y se simulan los juegos del bloque con los QB titulares reales. Guarda por juego: media/cuantiles de margen y total del simulador y P(local gana),
junto con la linea de cierre, el total y el moneyline de nflverse y el resultado real -> data/wf_<temporada>.jsonl.  Uso: python3 scripts/wf_backtest.py 2025 [n_por_juego]"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import nfl_drive_sim as nds, nfl_sim_service as ns

D = Path(__file__).resolve().parent.parent / "data"; NL = D.parent / "nfl-lesiones-modelo" / "data_cache"; NV = Path("/tmp/kg/nflverse")
BLOCKS = {2025: [(6, 9), (10, 13), (14, 18)], 2024: [(6, 9), (10, 13), (14, 18)]}


def starters(season):
    d = pd.read_csv(NV / f"pbp_{season}.csv.gz", low_memory=False, usecols=["game_id", "posteam", "passer_player_id", "play_type", "season_type"])
    d = d[(d.season_type == "REG") & (d.play_type == "pass") & d.passer_player_id.notna()]
    g = d.groupby(["game_id", "posteam", "passer_player_id"]).size().reset_index(name="n").sort_values("n", ascending=False).drop_duplicates(["game_id", "posteam"])
    return {(r.game_id, r.posteam): r.passer_player_id for r in g.itertuples()}


def main(season, n_game=4000):
    sch = pd.read_parquet(NL / "schedules.parquet"); sch = sch[(sch.season == season) & (sch.game_type == "REG") & sch.home_score.notna()].copy()
    qb = starters(season); out = D / f"wf_{season}.jsonl"; done = set()
    if out.exists(): done = {json.loads(l)["game_id"] for l in out.open()}
    f = out.open("a"); t0 = time.time()
    for (w0, w1) in BLOCKS[season]:
        games = sch[(sch.week >= w0) & (sch.week <= w1) & ~sch.game_id.isin(done)]
        if games.empty: continue
        years = tuple(range(2023, season + 1)); mw = {season: w0 - 1} if w0 > 1 else {season: 0}
        print(f"[{time.time()-t0:5.0f}s] entrenando para semanas {w0}-{w1} (datos hasta semana {w0-1} de {season})", flush=True)
        par = nds.assemble_params(n_boot=24, years=years, max_week=mw); boots = par.get("boots") or [par["eff"]]; per = max(-(-n_game // len(boots)), 1)
        for g in games.itertuples():
            h, a = ns.team_code(g.home_team) or g.home_team, ns.team_code(g.away_team) or g.away_team
            qh, qa = qb.get((g.game_id, g.home_team)), qb.get((g.game_id, g.away_team))
            if not (qh and qa): continue
            H, A, OT = [], [], 0
            for b, eff in enumerate(boots):
                gs = nds.GameSim(par, g.home_team, g.away_team, qh, qa, eff=eff, seed=1000 * season + g.week * 10 + b, neutral=(g.location == "Neutral"), avail=None)
                for _ in range(per):
                    o = gs.play_game(); H.append(o["score"][0]); A.append(o["score"][1]); OT += int(o["ot"])
            H, A = np.array(H, float), np.array(A, float); M, T = H - A, H + A
            rec = {"game_id": g.game_id, "season": season, "week": int(g.week), "home": g.home_team, "away": g.away_team, "spread": float(g.spread_line), "total": float(g.total_line),
                   "ml_home": None if pd.isna(g.home_moneyline) else float(g.home_moneyline), "ml_away": None if pd.isna(g.away_moneyline) else float(g.away_moneyline), "margin_real": float(g.home_score - g.away_score), "total_real": float(g.home_score + g.away_score),
                   "n": int(len(M)), "sim_margin": float(M.mean()), "sim_total": float(T.mean()), "sim_p_home": float((M > 0).mean() + 0.5 * (M == 0).mean()), "ot_rate": OT / len(M),
                   "margin_q": [float(x) for x in np.percentile(M, np.arange(1, 100, 2))], "total_q": [float(x) for x in np.percentile(T, np.arange(1, 100, 2))], "margin_sd": float(M.std()), "total_sd": float(T.std())}
            f.write(json.dumps(rec) + "\n"); f.flush()
        print(f"[{time.time()-t0:5.0f}s] bloque {w0}-{w1} listo", flush=True)
    print("FIN", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
