#!/usr/bin/env python3
"""feature_gate.py: ¿una capa nueva aporta algo MAS ALLA de la linea de cierre? Prueba hacia adelante (entrena en el pasado, prueba en temporadas futuras).

Capas (todas con datos reales y publicos de nflverse, calculadas SOLO con juegos anteriores a cada partido, EWMA con encogimiento a la media de la liga):
  EPA      EPA por jugada de pase y carrera (ataque y defensa), tasa de sacks
  ESTILO   tasa de pase, shotgun, no huddle, jugadas por juego (ritmo)                      <- filosofia del coach medida en la cancha
  FTN      play action, pantallas, RPO, motion, blitz, rushers, hombres en la caja (FTN charting 2022-2026)
  COACH    juegos previos del coach con ese equipo, coach nuevo
  CONTRATO QB en el ultimo año de su contrato (OverTheCap via nflverse)
  DESCANSO dias de descanso, juego de division
Objetivo: error del mercado (resultado - spread_line) y (total real - total_line). Si el modelo no baja el MSE con IC90 que excluya 0, la capa NO entra al simulador.
Uso: python3 scripts/feature_gate.py   -> imprime y escribe data/feature_gate.json"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache" / "nflverse"
EXTRA = CACHE / "extra"
YEARS = (2022, 2023, 2024, 2025, 2026)
HL, K0 = 6.0, 3.0                      # half-life (games) of the form, prior weight (games) pulling to the league mean
GROUPS = {"EPA": ["epa_pass", "epa_rush", "sack_rate"], "ESTILO": ["pass_rate", "shotgun", "no_huddle", "plays"],
          "FTN": ["pa", "screen", "rpo", "motion", "blitz", "rushers", "box"], "COACH": [], "CONTRATO": [], "DESCANSO": []}


def team_games() -> pd.DataFrame:
    cols = ["game_id", "season", "week", "season_type", "posteam", "defteam", "play_id", "pass", "rush", "epa", "sack", "shotgun", "no_huddle", "qb_dropback", "two_point_attempt"]
    p = pd.concat([pd.read_csv(CACHE / f"pbp_{y}.csv.gz", usecols=cols, low_memory=False) for y in YEARS])
    p = p[(p.season_type == "REG") & p.posteam.notna() & ((p["pass"] == 1) | (p["rush"] == 1)) & (p.two_point_attempt != 1)]
    f = pd.read_parquet(EXTRA / "ftn.parquet")[["nflverse_game_id", "nflverse_play_id", "is_play_action", "is_screen_pass", "is_rpo", "is_motion", "n_blitzers", "n_pass_rushers", "n_defense_box"]]
    p = p.merge(f, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
    p["db"] = (p.qb_dropback == 1) | (p["pass"] == 1)
    rows = []
    for side, tm in (("off", "posteam"), ("def", "defteam")):
        for (g, s, w, t), x in p.groupby(["game_id", "season", "week", tm]):
            ps, ru, db = x[x["pass"] == 1], x[x["rush"] == 1], x[x.db]
            rows.append({"game_id": g, "season": s, "week": w, "team": t, "side": side, "epa_pass": ps.epa.mean(), "epa_rush": ru.epa.mean(), "sack_rate": db.sack.mean() if len(db) else np.nan,
                         "pass_rate": len(ps) / len(x), "shotgun": x.shotgun.mean(), "no_huddle": x.no_huddle.mean(), "plays": len(x),
                         "pa": ps.is_play_action.mean(), "screen": ps.is_screen_pass.mean(), "rpo": x.is_rpo.mean(), "motion": x.is_motion.mean(),
                         "blitz": (ps.n_blitzers > 0).mean() if ps.n_blitzers.notna().any() else np.nan, "rushers": ps.n_pass_rushers.mean(), "box": ru.n_defense_box.mean()})
    return pd.DataFrame(rows)


def form(tg: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """per team+side, value BEFORE each game = EWMA of previous games shrunk to the league mean (no look-ahead)"""
    out = []
    prior = {}                       # league mean of the weeks strictly before (season, week), per side+metric: no look-ahead in the prior either
    for side in ("off", "def"):
        if not (tg.side == side).any(): continue
        g = tg[tg.side == side].groupby(["season", "week"])
        for m in metrics:
            tot, cnt = g[m].sum(min_count=1).fillna(0.0), g[m].count()
            cs, cc = tot.cumsum().shift(1), cnt.cumsum().shift(1)
            first = tot.iloc[0] / max(cnt.iloc[0], 1)            # very first week of the data: only its own mean exists
            prior[(side, m)] = (cs / cc).fillna(first).to_dict()
    for (t, side), x in tg.sort_values(["season", "week"]).groupby(["team", "side"]):
        x = x.copy()
        for m in metrics:
            v, mus = x[m].to_numpy(float), [prior[(side, m)][(a, b)] for a, b in zip(x.season, x.week)]
            res, num, den = np.empty(len(v)), 0.0, 0.0
            for i in range(len(v)):
                mu = mus[i]
                res[i] = (num + K0 * mu) / (den + K0)
                if not np.isnan(v[i]):
                    num = num * 0.5 ** (1 / HL) + v[i]; den = den * 0.5 ** (1 / HL) + 1.0
                else:
                    num *= 0.5 ** (1 / HL); den *= 0.5 ** (1 / HL)
            x[m] = res
        out.append(x)
    return pd.concat(out)


def contract_final_year(gsis: str, season: int, C: dict) -> float:
    for c in C.get(gsis, []):
        if c.get("year_signed") is not None and c.get("yrs") and int(c["year_signed"]) + int(c["yrs"]) - 1 == season:
            return 1.0
    return 0.0


def build() -> tuple[pd.DataFrame, dict]:
    metrics = sorted({m for g in GROUPS.values() for m in g})
    F = form(team_games(), metrics)
    S = pd.read_parquet(EXTRA / "schedules.parquet"); S = S[(S.game_type == "REG") & S.result.notna()].copy()
    cont = pd.read_parquet(EXTRA / "contracts.parquet")
    C = {r.gsis_id: [dict(c) for c in r.contract_history] for r in cont.itertuples() if isinstance(r.gsis_id, str) and r.contract_history is not None}
    ctx = F.set_index(["game_id", "team", "side"])
    rows = []
    for g in S.itertuples():
        try:
            ho, ao, hd, ad = (ctx.loc[(g.game_id, t, s)] for t, s in ((g.home_team, "off"), (g.away_team, "off"), (g.home_team, "def"), (g.away_team, "def")))
        except KeyError:
            continue
        r = {"game_id": g.game_id, "season": g.season, "week": g.week, "err_margin": g.result - g.spread_line, "err_total": g.total - g.total_line}
        for m in metrics:       # home edge: (home off - away off) and (home def allowed - away def allowed); sum for totals
            r[f"d_off_{m}"] = ho[m] - ao[m]; r[f"d_def_{m}"] = hd[m] - ad[m]; r[f"s_{m}"] = ho[m] + ao[m] + hd[m] + ad[m]
        r["d_rest"] = (g.home_rest or 7) - (g.away_rest or 7); r["div"] = float(bool(g.div_game))
        r["d_qb_final_yr"] = contract_final_year(g.home_qb_id, g.season, C) - contract_final_year(g.away_qb_id, g.season, C)
        rows.append(r)
    D = pd.DataFrame(rows)
    for side in ("home", "away"):                 # games coached before with this coach (within 2022-26), capped
        pass
    cg = pd.concat([S[["season", "week", "home_team", "home_coach"]].rename(columns={"home_team": "team", "home_coach": "coach"}),
                    S[["season", "week", "away_team", "away_coach"]].rename(columns={"away_team": "team", "away_coach": "coach"})]).sort_values(["season", "week"])
    cg["coach_games"] = cg.groupby(["team", "coach"]).cumcount().clip(upper=40)
    key = cg.set_index(["season", "week", "team"]).coach_games
    S2 = S.set_index("game_id")
    D["d_coach_games"] = [key.get((r.season, r.week, S2.loc[r.game_id, "home_team"]), 0) - key.get((r.season, r.week, S2.loc[r.game_id, "away_team"]), 0) for r in D.itertuples()]
    return D, GROUPS


def cols_for(D: pd.DataFrame, groups: list[str], target: str) -> list[str]:
    c = []
    for g in groups:
        if g in ("EPA", "ESTILO", "FTN"):
            c += [f"d_off_{m}" for m in GROUPS[g]] + [f"d_def_{m}" for m in GROUPS[g]] if target == "err_margin" else [f"s_{m}" for m in GROUPS[g]]
        elif g == "COACH" and target == "err_margin": c += ["d_coach_games"]
        elif g == "CONTRATO" and target == "err_margin": c += ["d_qb_final_yr"]
        elif g == "DESCANSO": c += ["d_rest", "div"] if target == "err_margin" else ["div"]
    return c


def _fit(model: str, X: pd.DataFrame, y: pd.Series):
    """ridge = lineal; hgb = no lineal (arboles poco profundos, muy regularizados: 1281 juegos no dan para mas)."""
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_depth=2, max_iter=80, learning_rate=0.03, min_samples_leaf=40, l2_regularization=5.0, random_state=7).fit(X, y)
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=np.logspace(0, 4, 17)).fit(X, y)


def evaluate(D: pd.DataFrame, groups: list[str], target: str, folds=((2023, (2024,)), (2024, (2025, 2026))), model: str = "ridge") -> list[dict]:
    cols, out, rng = cols_for(D, groups, target), [], np.random.default_rng(7)
    for last_train, test_years in folds:
        tr, te = D[D.season <= last_train], D[D.season.isin(test_years)]
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        m = _fit(model, (tr[cols] - mu) / sd, tr[target] - tr[target].mean())
        pred = m.predict((te[cols] - mu) / sd) + tr[target].mean()
        e0, e1 = te[target].to_numpy() ** 2, (te[target].to_numpy() - pred) ** 2
        d = e1 - e0; bs = [rng.choice(d, len(d)).mean() for _ in range(3000)]
        hit = float((np.sign(pred) == np.sign(te[target])).mean())
        out.append({"grupos": groups, "objetivo": target, "train_hasta": last_train, "test": list(test_years), "n_test": len(te), "mse_mercado": round(float(e0.mean()), 2), "mse_con_capa": round(float(e1.mean()), 2),
                    "delta_mse": round(float(d.mean()), 2), "IC90": [round(float(np.percentile(bs, 5)), 2), round(float(np.percentile(bs, 95)), 2)], "acierto_signo": round(hit, 3), "modelo": model})
    return out


if __name__ == "__main__":
    D, _ = build(); print(f"{len(D)} juegos con caracteristicas (2022-2026)")
    res = []
    for tgt in ("err_margin", "err_total"):
        for gr in (["EPA"], ["ESTILO"], ["FTN"], ["COACH"], ["CONTRATO"], ["DESCANSO"], ["EPA", "ESTILO", "FTN", "COACH", "CONTRATO", "DESCANSO"]):
            if not cols_for(D, gr, tgt): continue
            for r in [x for mdl in ("ridge", "hgb") for x in evaluate(D, gr, tgt, model=mdl)]:
                res.append(r); print(f"{r['modelo']:5s} {tgt:10s} {'+'.join(gr):42s} train<={r['train_hasta']} test {r['test']} n={r['n_test']:3d} MSE mercado {r['mse_mercado']:7.2f} con capa {r['mse_con_capa']:7.2f} delta {r['delta_mse']:+6.2f} IC90 {r['IC90']} signo {r['acierto_signo']}")
    (ROOT / "data" / "feature_gate.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
