#!/usr/bin/env python3
"""nfl_trend_tests.py — do the trends a bettor notices (hot home team, declined defence, turnover-prone QB, backup panic...) predict what the
closing line missed? Pre-registered in docs/prereg_nfl_20261129.md. Every feature uses only earlier games.

  python3 scripts/nfl_trend_tests.py --games games.csv --pbp-dir DIR [--pbp-dir DIR2]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from nfl_epa_lab import CACHE, OLD_TEAMS, ols

DISCOVERY, CONFIRM = (2016, 2023), (2024, 2026)
EXCLUDE = {"2026_12_DEN_PIT"}                      # the game that suggested the trends cannot also test them


def pbp_tables(dirs: list[Path], seasons) -> tuple[dict, dict]:
    """(game, defence team) -> EPA/play allowed; (game, QB id) -> (EPA sum, dropbacks, giveaways)."""
    deff, qb = {}, {}
    for y in seasons:
        f = next(d / f"pbp_{y}.csv.gz" for d in dirs if (d / f"pbp_{y}.csv.gz").exists())
        p = pd.read_csv(f, usecols=["game_id", "defteam", "play_type", "epa", "qb_dropback", "id", "interception", "fumble_lost"], low_memory=False)
        p = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()]
        for (g, t), v in p.groupby(["game_id", "defteam"]).epa.mean().items():
            deff[(g, OLD_TEAMS.get(t, t))] = v
        q = p[(p.qb_dropback == 1) & p.id.notna()].assign(give=lambda x: x.interception.fillna(0) + x.fumble_lost.fillna(0))
        for k, r in q.groupby(["game_id", "id"]).agg(epa=("epa", "sum"), n=("epa", "size"), give=("give", "sum")).iterrows():
            qb[k] = (r.epa, r.n, r.give)
    return deff, qb


def build(games: pd.DataFrame, deff: dict, qb: dict) -> pd.DataFrame:
    """One row per game with home-minus-away trend features, computed in date order from the past only."""
    home_cov, ats, last_margin = defaultdict(list), defaultdict(list), {}
    def_now, def_prev, starters = defaultdict(list), {}, defaultdict(list)
    qb_games = defaultdict(list)                     # QB id -> [(epa/dropback, dropbacks, giveaways)] of his starts
    season, rows = None, []
    for _, day in games.sort_values(["gameday", "game_id"]).groupby("gameday", sort=True):
        if day.season.iloc[0] != season:
            season = day.season.iloc[0]
            def_prev = {t: np.mean(v) for t, v in def_now.items() if v}
            home_cov, ats, def_now, starters, last_margin = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), {}
        for g in day.itertuples():
            h, a = g.home_team, g.away_team
            neutral = g.location == "Neutral"

            def side(t, qid):
                hist = qb_games[qid][-16:]
                started = starters[t]
                modal = max(set(started), key=started.count) if len(started) >= 3 else None
                return {"def_decline": (np.mean(def_now[t]) - def_prev[t]) if len(def_now[t]) >= 4 and t in def_prev else np.nan,
                        "qb_vol": np.std([x[0] for x in hist]) if len(hist) >= 8 else np.nan,
                        "qb_give": sum(x[2] for x in hist) / sum(x[1] for x in hist) if len(hist) >= 8 else np.nan,
                        "backup": float(modal is not None and qid != modal),
                        "bounce": float(last_margin.get(t, 0) <= -14),
                        "streak": np.mean(ats[t][-3:]) if len(ats[t]) >= 3 else np.nan}

            hs, as_ = side(h, g.home_qb_id), side(a, g.away_qb_id)
            hot = np.mean(home_cov[h]) if len(home_cov[h]) >= 3 and not neutral else np.nan
            line = g.spread_line                     # home expected margin
            rows.append({"game_id": g.game_id, "season": g.season, "resid": g.result - line, "line": line,
                         "T1_home_hot": hot, **{f"d_{k}": hs[k] - as_[k] for k in hs}, **{f"h_{k}": v for k, v in hs.items()}, **{f"a_{k}": v for k, v in as_.items()},
                         "T6_home_dog": float(line < 0 and not neutral),
                         "T7_road_fav_short": -float(line < 0 and g.away_rest <= 5),   # signed toward home, as the claim goes: fade the tired road favourite
                         "vol_sum": hs["qb_vol"] + as_["qb_vol"], "give_sum": hs["qb_give"] + as_["qb_give"]})
        for g in day.itertuples():                   # results become history only after the whole day is featured
            if pd.isna(g.result):                    # an unplayed game gets features (nfl_context) but is not history
                continue
            h, a, res, cov = g.home_team, g.away_team, g.result, g.result - g.spread_line
            if g.location != "Neutral":
                home_cov[h].append(cov)
            ats[h].append(cov)
            ats[a].append(-cov)
            last_margin[h], last_margin[a] = res, -res
            for t, opp_qb, own_qb in ((h, g.away_qb_id, g.home_qb_id), (a, g.home_qb_id, g.away_qb_id)):
                if (g.game_id, t) in deff:
                    def_now[t].append(deff[(g.game_id, t)])
                starters[t].append(own_qb)
                if (g.game_id, own_qb) in qb:
                    e, n, give = qb[(g.game_id, own_qb)]
                    qb_games[own_qb].append((e / n, n, give))
    return pd.DataFrame(rows)


TESTS = [("T1 localía caliente", "T1_home_hot", +1), ("T2 defensa que decayó", "d_def_decline", -1), ("T3 QB volátil", "d_qb_vol", -1),
         ("T4 QB pierde balones", "d_qb_give", -1), ("T5 pánico por suplente", "d_backup", +1), ("T6 underdog en casa", "T6_home_dog", +1),
         ("T7 visitante favorito cansado", "T7_road_fav_short", +1), ("T8 rebote tras paliza", "d_bounce", +1), ("T9 racha contra la línea", "d_streak", +1)]


def evaluate(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, col, claimed in TESTS:
        row = {"tendencia": name, "dice": "+" if claimed > 0 else "-"}
        for lab, (lo, hi) in (("2016-23", DISCOVERY), ("2024-26", CONFIRM), ("todo", (DISCOVERY[0], CONFIRM[1]))):
            s = d[d.season.between(lo, hi)].dropna(subset=[col, "resid"])
            x = s[col].values * claimed                              # positive x = "the trend says the home side beats the line"
            b, se = ols(s.resid.values, x)
            row[f"efecto {lab}"] = round(b[1], 2)
            if lab == "todo":
                row["p"] = round(2 * (1 - stats.norm.cdf(abs(b[1] / se[1]))), 4)
            thr = np.nanquantile(np.abs(x[x != 0]), 0.5) if (x != 0).any() else np.inf       # >= so yes/no trends count as active
            active, inactive_side = x >= thr, x <= -thr
            res = np.r_[s.resid.values[active], -s.resid.values[inactive_side]]
            w, l = int((res > 0).sum()), int((res < 0).sum())
            row[f"ATS {lab}"] = f"{w}-{l} {w / (w + l):.1%}" if w + l else "-"
        same = row["efecto 2016-23"] > 0 and row["efecto 2024-26"] > 0
        row["PASA"] = "SI" if same and row["p"] < 0.05 / len(TESTS) else "no"
        out.append(row)
    return pd.DataFrame(out)


def spread_shape(d: pd.DataFrame) -> None:
    print("\nForma: ¿ensancha el resultado? |margen - cierre| por tercio (todo 2016-2026)")
    for col, lab in (("vol_sum", "volatilidad de los dos QB"), ("give_sum", "balones perdidos de los dos QB")):
        s = d[d.season >= DISCOVERY[0]].dropna(subset=[col])
        terc = pd.qcut(s[col], 3, labels=["bajo", "medio", "alto"])
        g = s.resid.abs().groupby(terc, observed=True)
        slope = stats.linregress(s[col], s.resid.abs())
        print(f"  {lab:32s} " + " | ".join(f"{k}: {v:.2f} (sd {s.resid[terc == k].std():.2f})" for k, v in g.mean().items()) + f" | p pendiente={slope.pvalue:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=str(CACHE / "games.csv"))
    ap.add_argument("--pbp-dir", action="append")
    a = ap.parse_args()
    a.pbp_dir = a.pbp_dir or [str(CACHE)]
    g = pd.read_csv(a.games)
    g = g[(g.season >= 2015) & g.result.notna() & g.spread_line.notna()].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD_TEAMS)
    deff, qb = pbp_tables([Path(p) for p in a.pbp_dir], range(2015, int(g.season.max()) + 1))
    d = build(g, deff, qb)
    d = d[~d.game_id.isin(EXCLUDE)]
    print(f"{(d.season >= 2016).sum()} juegos 2016-2026 (DEN@PIT excluido). efecto = puntos sobre la línea por unidad de la tendencia, en la dirección que dice la creencia")
    pd.set_option("display.width", 250)
    print(evaluate(d).to_string(index=False))
    spread_shape(d)


if __name__ == "__main__":
    main()
