#!/usr/bin/env python3
"""
nfl_drive_sim.py — drive-by-drive, play-by-play NFL game simulator trained on nflverse play-by-play (2023-2026).

NOTHING here looks at a betting line. Every probability is learned from plays:
  * situational baselines   HistGradientBoosting on (down, distance, field position, score, clock, timeouts)
        pass-vs-run call, sack, scramble, interception, completion, 4th-down go/FG/punt
  * team + QB effects       ridge logistic / linear on top of the baselines (offense, defense, individual QB, "low-sample QB"),
        recency-weighted (2026 > 2025 > 2024 > 2023), shrunk toward the league, refit on game-bootstrap resamples so the
        simulation carries PARAMETER uncertainty (a 33-dropback rookie QB is not a point estimate)
  * yardage                 empirical pools by down/distance/field zone (+ additive team shift), capped at the goal line
  * clock                   empirical seconds between snaps by play kind and game state; team tempo offset
  * specials                FG make by distance, punt/kickoff/turnover field position pools, XP, safeties, defensive TDs, penalties
The loop below plays a real game: kickoff, drives, 4th-down decisions, two-minute behaviour, halftime, victory formation, overtime.
"""
from __future__ import annotations

import pickle
import sys
import warnings
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
NFLV = Path("/tmp/kg/nflverse")
PARAMS_PATH = ROOT / "data" / "nfl_drive_sim_params.pkl"
SEASON_W = {2023: 0.35, 2024: 0.6, 2025: 1.0, 2026: 1.6}      # recency weights: rosters/scheme churn every year

# ── state binning ───────────────────────────────────────────────────────────────────────────────
YTG_EDGES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 15])          # lower edges -> 11 bins
YTG_REP = np.array([1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 17])
SD_EDGES = np.array([-16, -8, -3, 0, 1, 4, 9, 17])                  # score diff (posteam) -> 9 bins
SD_REP = np.array([-20, -12, -6, -2, 0, 2, 6, 12, 20])
# time bins: 0 Q1, 1 Q2>2:00, 2 Q2<=2:00, 3 Q3, 4 Q4>5:00, 5 Q4 2-5:00, 6 Q4<2:00, 7 OT
TB_REP = [(1, 3150, 1350), (2, 2250, 450), (2, 1860, 60), (3, 1350, 1350), (4, 600, 600), (4, 210, 210), (4, 60, 60), (5, 300, 300)]
NY, NS, NT, NL, ND = 11, 9, 8, 28, 4          # NL: 10 one-yard bins (goal zone) + 18 five-yard bins


_YTG_EDGES_L = YTG_EDGES.tolist()
_SD_EDGES_L = SD_EDGES.tolist()


def ytg_bin(y: int) -> int:
    return bisect_right(_YTG_EDGES_L, min(max(y, 1), 99)) - 1          # == np.searchsorted(..., side="right") - 1, without the per-play numpy call


def sd_bin(s: int) -> int:
    return bisect_right(_SD_EDGES_L, s)


def yl_bin(yl: float) -> int:
    yl = min(max(float(yl), 1.0), 100.0)
    return int(yl - 1) if yl <= 10 else int(min(10 + (yl - 11) // 5, NL - 1))


def yl_rep(b: int) -> int:
    return b + 1 if b < 10 else int(11 + 5 * (b - 10) + 2)


def time_bin(qtr: int, gsec: float) -> int:
    if qtr >= 5:
        return 7
    if qtr == 1:
        return 0
    if qtr == 2:
        return 2 if gsec <= 1920 else 1
    if qtr == 3:
        return 3
    return 6 if gsec <= 120 else (5 if gsec <= 300 else 4)


HB_EDGES = (300, 180, 120, 90, 60, 30)
HB_REP = (None, 240, 150, 105, 75, 45, 15)
N_PH = 13


def ph_index(qtr: int, hsec: float) -> int:
    """end-of-half phase for the timeout model: 0 = not near the end of a half; 1-6 Q2 windows; 7-12 Q4 windows."""
    if qtr not in (2, 4) or hsec > 300:
        return 0
    b = sum(hsec <= e for e in HB_EDGES)
    return b if qtr == 2 else 6 + b


def state_index(down: int, ytg: int, yl: float, sd: int, qtr: int, gsec: float) -> int:
    return (((down - 1) * NY + ytg_bin(ytg)) * NL + yl_bin(yl)) * NS * NT + sd_bin(sd) * NT + time_bin(qtr, gsec)


N_STATES = ND * NY * NL * NS * NT


def grid_features() -> np.ndarray:
    """Raw feature rows for every binned state (representative values), in state_index order."""
    rows = []
    for d in range(1, ND + 1):
        for yb in range(NY):
            for lb in range(NL):
                for sb in range(NS):
                    for tb in range(NT):
                        q, g, h = TB_REP[tb]
                        yl = yl_rep(lb)
                        rows.append((d, min(YTG_REP[yb], yl), yl, SD_REP[sb], g, h, q, 2, 2))
    return np.array(rows, float)


FEATS = ["down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr", "posteam_timeouts_remaining", "defteam_timeouts_remaining"]


def load_plays(years=(2023, 2024, 2025, 2026), max_week: dict | None = None) -> pd.DataFrame:
    """max_week={2025: 4} keeps only weeks 1-4 of 2025 (used to test how much weight an in-progress season deserves)."""
    frames = []
    nxt = max(years) + 1
    if (NFLV / f"pbp_{nxt}.csv.gz").exists() and nxt not in SEASON_W:
        warnings.warn(f"pbp_{nxt}.csv.gz exists but {nxt} is not in SEASON_W/SEASONS/years: that season is being IGNORED (add it to the recency weights and season dummies)", RuntimeWarning)
    for y in years:
        f = NFLV / f"pbp_{y}.csv.gz"
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False)
        d = d[d.season_type == "REG"].copy()
        if max_week and y in max_week:
            d = d[d.week <= max_week[y]]
        d["season"] = y
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ═══ training: snaps, baselines, pools ═══════════════════════════════════════════════════════════
def vec_state_index(df: pd.DataFrame) -> np.ndarray:
    down = df.down.to_numpy(int)
    ytg = np.minimum(df.ydstogo.to_numpy(float), 99)
    ytb = np.searchsorted(YTG_EDGES, ytg, side="right") - 1
    y_ = np.clip(df.yardline_100.to_numpy(float), 1.0, 100.0)
    ylb = np.where(y_ <= 10, y_ - 1, np.minimum(10 + (y_ - 11) // 5, NL - 1)).astype(int)
    sdb = np.searchsorted(SD_EDGES, df.score_differential.to_numpy(float), side="right")
    q, g = df.qtr.to_numpy(int), df.game_seconds_remaining.to_numpy(float)
    tb = np.where(q >= 5, 7, np.where(q == 1, 0, np.where(q == 2, np.where(g <= 1920, 2, 1), np.where(q == 3, 3, np.where(g <= 120, 6, np.where(g <= 300, 5, 4))))))
    return ((((down - 1) * NY + ytb) * NL + ylb) * NS * NT + sdb * NT + tb).astype(int)


def zone(yl) -> int:
    # fine near the goal line, where each play's yardage is capped by its own distance to the end zone
    return (0 if yl <= 10 else 1 if yl <= 15 else 2 if yl <= 20 else 3 if yl <= 25 else 4 if yl <= 30 else 5 if yl <= 40 else
            6 if yl <= 50 else 7 if yl <= 65 else 8 if yl <= 80 else 9)


def ygroup(ytg) -> int:
    return 0 if ytg <= 3 else 1 if ytg <= 7 else 2 if ytg <= 10 else 3


def prep_snaps(plays: pd.DataFrame) -> pd.DataFrame:
    p = plays[plays.posteam.notna() & plays.down.notna() & plays.play_type.isin(["pass", "run", "no_play"]) & (plays.qb_kneel == 0) & (plays.qb_spike == 0)].copy()
    p = p[p.yardline_100.notna() & p.score_differential.notna() & p.game_seconds_remaining.notna()]
    p["posteam_timeouts_remaining"] = p.posteam_timeouts_remaining.fillna(2)
    p["defteam_timeouts_remaining"] = p.defteam_timeouts_remaining.fillna(2)
    p["w"] = p.season.map(SEASON_W)
    p["dropback"] = (p.qb_dropback == 1).astype(int)
    p["home_off"] = ((p.posteam == p.home_team) & (p.get("location", "Home") != "Neutral")).astype(float) - ((p.posteam == p.away_team) & (p.get("location", "Home") != "Neutral")).astype(float)   # +1 home offence, -1 away, 0 neutral site
    p["qb_id"] = np.where(p.dropback == 1, p.passer_player_id.fillna(p.rusher_player_id), np.nan)   # scrambles carry the QB as "rusher"
    p["kind"] = np.select(
        [p.play_type == "no_play", (p.sack == 1), (p.qb_scramble == 1), (p.dropback == 1) & (p.interception == 1), (p.dropback == 1) & (p.complete_pass == 1), (p.dropback == 1), (p.play_type == "run")],
        ["nplay", "sack", "scramble", "int", "comp", "inc", "run"], default="other")
    p["s"] = vec_state_index(p)
    return p.reset_index(drop=True)


def _hgb(X, y, w):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=250, l2_regularization=2.0, random_state=0)
    m.fit(X, y, sample_weight=w)
    return m


def fit_baselines(snaps: pd.DataFrame) -> dict:
    G = grid_features()
    Gdf = pd.DataFrame(G, columns=FEATS)
    out = {}
    X = snaps[FEATS].to_numpy(float)
    w = snaps.w.to_numpy(float)
    reg = snaps[snaps.kind != "nplay"]
    # pass call (all non-penalty snaps)
    m = _hgb(reg[FEATS].to_numpy(float), reg.dropback.to_numpy(int), reg.w.to_numpy(float))
    out["p_pass"] = m.predict_proba(Gdf)[:, 1]
    db = reg[reg.dropback == 1]
    out["p_sack"] = _hgb(db[FEATS].to_numpy(float), (db.kind == "sack").to_numpy(int), db.w.to_numpy(float)).predict_proba(Gdf)[:, 1]
    nb = db[db.kind != "sack"]
    out["p_scr"] = _hgb(nb[FEATS].to_numpy(float), (nb.kind == "scramble").to_numpy(int), nb.w.to_numpy(float)).predict_proba(Gdf)[:, 1]
    at = nb[nb.kind != "scramble"]
    out["p_int"] = _hgb(at[FEATS].to_numpy(float), (at.kind == "int").to_numpy(int), at.w.to_numpy(float)).predict_proba(Gdf)[:, 1]
    nc = at[at.kind != "int"]
    out["p_comp"] = _hgb(nc[FEATS].to_numpy(float), (nc.kind == "comp").to_numpy(int), nc.w.to_numpy(float)).predict_proba(Gdf)[:, 1]
    ru = reg[reg.kind == "run"]
    out["p_fum_run"] = _hgb(ru[FEATS].to_numpy(float), ru.fumble_lost.fillna(0).to_numpy(int), ru.w.to_numpy(float)).predict_proba(Gdf)[:, 1]
    # penalties: share of snaps that become a nullified no-play (offence / defence)
    pen_o = (snaps.kind == "nplay") & (snaps.penalty_team == snaps.posteam)
    pen_d = (snaps.kind == "nplay") & (snaps.penalty_team == snaps.defteam)
    out["p_pen_off"] = _hgb(X, pen_o.to_numpy(int), w).predict_proba(Gdf)[:, 1]
    out["p_pen_def"] = _hgb(X, pen_d.to_numpy(int), w).predict_proba(Gdf)[:, 1]
    return out


def _pool_dict(df, keyfun, col):
    pools = {}
    for k, g in df.groupby(keyfun):
        pools[k] = g[col].to_numpy(float)
    return pools



def build_event_models(plays: pd.DataFrame) -> dict:
    """Timeouts (who calls them, how much clock they save), 2-point tries, onside kicks — all from play-by-play."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    E = {}
    plays = plays.copy()
    plays["w"] = plays.season.map(SEASON_W)
    # ---- 2-point tries: decision by (score diff after the TD, clock)
    tries = plays[((plays.extra_point_attempt == 1) | (plays.two_point_attempt == 1)) & plays.score_differential.notna() & plays.game_seconds_remaining.notna()].copy()
    tries["go2"] = (tries.two_point_attempt == 1).astype(int)
    X = tries[["score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr"]].to_numpy(float)
    m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=10, min_samples_leaf=25, l2_regularization=3.0, random_state=0).fit(X, tries.go2.to_numpy(int), sample_weight=tries.w.to_numpy(float))
    sds = np.arange(-30, 31)
    grid = np.array([[sd, g, h, q] for sd in sds for (q, g, h) in TB_REP], float)
    E["go2_tab"] = m.predict_proba(grid)[:, 1].reshape(len(sds), len(TB_REP))
    E["p2"] = float((tries[tries.go2 == 1].two_point_conv_result == "success").mean())
    E["go2_rate"] = float(tries.go2.mean())
    # ---- onside kicks (kicking team = the team WITHOUT possession on the row)
    ko = plays[(plays.play_type == "kickoff") & plays.posteam_score.notna() & plays.game_seconds_remaining.notna()].copy()
    ko["onside"] = ko.desc.str.contains("onside", case=False, na=False).astype(int)
    ko["kdiff"] = ko.defteam_score - ko.posteam_score
    X = ko[["kdiff", "game_seconds_remaining", "half_seconds_remaining", "qtr"]].to_numpy(float)
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.06, max_leaf_nodes=8, min_samples_leaf=30, l2_regularization=3.0, random_state=0).fit(X, ko.onside.to_numpy(int), sample_weight=ko.w.to_numpy(float))
    grid = np.array([[sd, g, h, q] for sd in sds for (q, g, h) in TB_REP], float)
    E["onside_tab"] = m.predict_proba(grid)[:, 1].reshape(len(sds), len(TB_REP))
    # outcome of an onside attempt: did the kicking team keep the ball, and where did the next drive start?
    allp = plays.sort_values(["game_id", "play_id"])
    scr = allp[allp.posteam.notna() & allp.down.notna() & allp.play_type.isin(["pass", "run", "no_play", "qb_kneel", "qb_spike"])]
    nxt = scr[["game_id", "play_id", "posteam", "yardline_100"]].rename(columns={"play_id": "npid", "posteam": "npos", "yardline_100": "nyl"})
    k2 = ko[ko.onside == 1].sort_values("play_id")
    mm = pd.merge_asof(k2, nxt.sort_values("npid"), left_on="play_id", right_on="npid", by="game_id", direction="forward")
    mm = mm.dropna(subset=["npos"])
    kept = (mm.npos == mm.defteam)
    E["onside_rec"] = float(kept.mean())
    E["onside_kept_start"] = mm[kept].nyl.to_numpy(float)
    E["onside_lost_start"] = mm[~kept].nyl.to_numpy(float)
    E["onside_n"] = int(len(mm))
    # ---- timeouts: attach each timeout row to the scrimmage snap it follows
    scr = scr.copy()
    to_rows = allp[allp.timeout == 1][["game_id", "play_id", "timeout_team"]].sort_values("play_id")
    keys = scr[["game_id", "play_id"]].assign(prev_pid=scr.play_id).sort_values("play_id")
    t2 = pd.merge_asof(to_rows, keys, on="play_id", by="game_id", direction="backward").dropna(subset=["prev_pid"])
    agg = t2.groupby(["game_id", "prev_pid"]).agg(n_to=("timeout_team", "size"), to_team=("timeout_team", "first")).reset_index().rename(columns={"prev_pid": "play_id"})
    scr = scr.merge(agg, on=["game_id", "play_id"], how="left")
    scr["n_to"] = scr.n_to.fillna(0)
    scr = scr.sort_values(["game_id", "play_id"])
    scr["nxt"] = scr.groupby("game_id").game_seconds_remaining.shift(-1)
    scr["nq"] = scr.groupby("game_id").qtr.shift(-1)
    scr["dt"] = scr.game_seconds_remaining - scr.nxt
    ok = (scr.nq == scr.qtr) & scr.dt.between(0, 60)
    kind = np.select([scr.play_type == "no_play", scr.sack == 1, scr.qb_scramble == 1, (scr.qb_dropback == 1) & (scr.complete_pass == 1), scr.qb_dropback == 1, scr.play_type == "run"],
                     ["nplay", "sack", "scramble", "comp", "inc", "run"], default="other")
    oob = scr.out_of_bounds.fillna(0).to_numpy() == 1
    scr["ck"] = kind
    scr["oob"] = oob
    E["oob_rate"] = {k: float(oob[(kind == k)].mean()) for k in ("comp", "run", "scramble")}
    # timeout models: after ANY scrimmage snap (kc: 0 run, 1 completion, 2 sack/scramble in bounds; 3 incomplete; 4 out of bounds; 5 penalty snap)
    allk = scr.ck.isin(["comp", "run", "scramble", "sack", "inc", "nplay"]) & ok
    r = scr[allk].copy()
    r["lab"] = np.where(r.n_to > 0, np.where(r.to_team == r.posteam, 1, 2), 0)
    kcmap = {"run": 0, "comp": 1, "scramble": 2, "sack": 2, "inc": 3, "nplay": 5}
    r["kc"] = np.where((r.oob) & r.ck.isin(["comp", "run", "scramble"]), 4, r.ck.map(kcmap))
    # nflverse's timeouts-remaining column on the play row is already net of a timeout called right after it: add it back (no leakage)
    r["tpos"] = (r.posteam_timeouts_remaining.fillna(2) + (r.lab == 1)).clip(upper=3)
    r["tdef"] = (r.defteam_timeouts_remaining.fillna(2) + (r.lab == 2)).clip(upper=3)
    Xt = r[["score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr", "tpos", "tdef", "kc"]].to_numpy(float)
    mt = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.06, max_leaf_nodes=14, min_samples_leaf=40, l2_regularization=3.0, random_state=0).fit(Xt, r.lab.to_numpy(int), sample_weight=r.season.map(SEASON_W).to_numpy(float))
    def ph_rep(ph):
        if ph == 0:
            return (1, 3000.0, 1200.0)
        q = 2 if ph <= 6 else 4
        h = HB_REP[ph if ph <= 6 else ph - 6]
        return (q, float(h + (1800 if q == 2 else 0)), float(h))
    rows = [[sd, ph_rep(ph)[1], ph_rep(ph)[2], ph_rep(ph)[0], tp, td, kc] for kc in range(6) for ph in range(N_PH) for sd in SD_REP for tp in range(4) for td in range(4)]
    pr = mt.predict_proba(np.array(rows, float))
    E["to_tab"] = pr.reshape(6, N_PH, len(SD_REP), 4, 4, 3)      # [kind][phase][sd][to_pos][to_def] -> P(none, off TO, def TO)
    E["to_rate_overall"] = float((r.lab > 0).mean())
    tg = plays.groupby("game_id")[["home_team", "away_team"]].first().reset_index()
    tg = pd.concat([tg[["game_id", "home_team"]].rename(columns={"home_team": "team"}), tg[["game_id", "away_team"]].rename(columns={"away_team": "team"})])
    tor = allp[(allp.timeout == 1) & allp.timeout_team.notna()]
    for nm, cond in (("h1", (tor.qtr <= 2) & (tor.game_seconds_remaining > 1920)), ("h2", (tor.qtr >= 3) & (tor.qtr <= 4) & (tor.game_seconds_remaining > 300))):
        c = tor[cond].groupby(["game_id", "timeout_team"]).size().rename("n").reset_index().rename(columns={"timeout_team": "team"})
        m_ = tg.merge(c, on=["game_id", "team"], how="left").fillna({"n": 0})
        E["to_pre_" + nm] = np.bincount(np.minimum(m_.n.astype(int), 3), minlength=4) / len(m_)      # P(team has already used 0,1,2,3+ timeouts)
    # dt pools WITHOUT timeouts (the old pools mixed them in) and WITH a timeout
    sd_ = scr.score_differential.fillna(0).to_numpy(float)
    tb = np.where(scr.qtr >= 5, 7, np.where(scr.qtr == 1, 0, np.where(scr.qtr == 2, np.where(scr.game_seconds_remaining <= 1920, 2, 1), np.where(scr.qtr == 3, 3, np.where(scr.game_seconds_remaining <= 120, 6, np.where(scr.game_seconds_remaining <= 300, 5, 4))))))
    # two-minute drill of the FIRST half hurries everyone; in Q4 only the trailing team hurries and the leader burns clock
    mode = np.where((tb == 2) | (((tb >= 5) & (tb != 7)) & (sd_ < 0)), 1, np.where((tb >= 5) & (tb != 7) & (sd_ > 0), 2, np.where((tb == 4) & (sd_ < -8), 1, 0)))
    scr["cm"] = mode
    clean = scr[ok & (scr.n_to == 0)]
    E["dt"] = {(k, int(m_)): g.dt.to_numpy(float) for (k, m_), g in clean.groupby(["ck", "cm"]) if len(g) >= 40}
    E["dt_kind"] = {k: g.dt.to_numpy(float) for k, g in clean[clean.cm == 0].groupby("ck")}
    E["dt_to"] = {k: g.dt.to_numpy(float) for k, g in scr[ok & (scr.n_to > 0)].groupby("ck") if len(g) >= 30}
    E["clock_rows"] = clean[["posteam", "season", "game_id", "dt", "ck", "cm"]]
    return E


def build_pools(plays: pd.DataFrame, snaps: pd.DataFrame) -> dict:
    P = {}
    snaps = snaps.copy()
    snaps["zn"] = snaps.yardline_100.map(zone)
    snaps["yg"] = np.minimum(snaps.ydstogo, snaps.yardline_100).map(ygroup)
    snaps["td_off"] = ((snaps.touchdown == 1) & (snaps.td_team == snaps.posteam)).astype(int)
    for kind, name in (("comp", "comp_yds"), ("run", "run_yds")):
        d = snaps[(snaps.kind == kind) & (snaps.td_off == 0)]            # yardage of plays that did NOT end in a TD (TD plays are censored at the goal line)
        P[name] = {"fine": {}, "coarse": {}, "gl": {}}
        for (dn, yg, zn), g in d.groupby(["down", "yg", "zn"]):
            if len(g) >= 150:
                P[name]["fine"][(int(dn), int(yg), int(zn))] = g.yards_gained.to_numpy(float)
        for (yg, zn), g in d.groupby(["yg", "zn"]):
            P[name]["coarse"][(int(yg), int(zn))] = g.yards_gained.to_numpy(float)
        dg = d[d.yardline_100 <= 10]
        P[name]["gl"] = {int(y): g.yards_gained.to_numpy(float) for y, g in dg.groupby(dg.yardline_100.astype(int)) if len(g) >= 25}
    d = snaps[(snaps.kind == "scramble") & (snaps.td_off == 0) & (snaps.yardline_100 <= 10)]
    P["scr_gl"] = {int(y): g.yards_gained.to_numpy(float) for y, g in d.groupby(d.yardline_100.astype(int)) if len(g) >= 25}
    # TD probability per play kind: HGB on (yardline, distance, down) -> table[down-1][ytg_idx][yl]
    from sklearn.ensemble import HistGradientBoostingClassifier
    YT = [1, 2, 3, 5, 7, 10, 15, 20]
    P["td_ytg"] = YT
    for kind, name in (("comp", "p_td_comp"), ("run", "p_td_run"), ("scramble", "p_td_scr")):
        d = snaps[(snaps.kind == kind) & (snaps.yardline_100 <= 99)]
        m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=80, l2_regularization=3.0, random_state=0)
        m.fit(d[["yardline_100", "ydstogo", "down"]].to_numpy(float), d.td_off.to_numpy(int), sample_weight=d.w.to_numpy(float))
        tab = np.zeros((4, len(YT), 101))
        for di in range(4):
            for ti, yt in enumerate(YT):
                X = np.array([[yl, min(yt, yl), di + 1] for yl in range(1, 101)], float)
                tab[di, ti, 1:] = m.predict_proba(X)[:, 1]
        P[name] = tab
    P["sack_yds"] = {int(z): g.yards_gained.to_numpy(float) for z, g in snaps[snaps.kind == "sack"].groupby("zn")}
    P["scr_yds"] = {(int(a), int(b)): g.yards_gained.to_numpy(float) for (a, b), g in snaps[snaps.kind == "scramble"].groupby(["yg", "zn"])}
    npl = snaps[snaps.kind == "nplay"]
    P["pen_off_yds"] = np.abs(npl[npl.penalty_team == npl.posteam].penalty_yards.dropna().to_numpy(float))
    d_ = npl[npl.penalty_team == npl.defteam]
    P["pen_def_yds"] = np.abs(d_.penalty_yards.fillna(5).to_numpy(float))
    P["pen_def_auto1"] = d_.first_down_penalty.fillna(0).to_numpy(float)
    # turnovers: fumble lost on completions/runs/sacks, return TDs
    to = snaps[(snaps.kind == "int")]
    P["int_pick6"] = float(to.return_touchdown.fillna(0).mean())
    fl = snaps[(snaps.fumble_lost == 1)]
    P["fum_def_td"] = float(fl.return_touchdown.fillna(0).mean())
    P["p_fum_comp"] = float((snaps[snaps.kind == "comp"].fumble_lost.fillna(0)).mean())
    P["p_fum_sack"] = float((snaps[snaps.kind == "sack"].fumble_lost.fillna(0)).mean())
    P["p_fum_scr"] = float((snaps[snaps.kind == "scramble"].fumble_lost.fillna(0)).mean())
    # clock: seconds between consecutive scrimmage snaps in the same game/quarter
    sc = plays[plays.posteam.notna() & plays.down.notna() & plays.play_type.isin(["pass", "run", "no_play", "qb_kneel", "qb_spike"])].copy()
    sc = sc.sort_values(["game_id", "play_id"])
    sc["nxt"] = sc.groupby("game_id").game_seconds_remaining.shift(-1)
    sc["nq"] = sc.groupby("game_id").qtr.shift(-1)
    sc["dt"] = sc.game_seconds_remaining - sc.nxt
    sc = sc[(sc.nq == sc.qtr) & sc.dt.between(0, 60)]
    kind = np.select([sc.play_type == "no_play", sc.sack == 1, sc.qb_scramble == 1, (sc.qb_dropback == 1) & (sc.complete_pass == 1), (sc.qb_dropback == 1), sc.play_type == "run"],
                     ["nplay", "sack", "scramble", "comp", "inc", "run"], default="other")
    oob = sc.out_of_bounds.fillna(0).to_numpy() == 1
    kind = np.where((kind == "comp") & oob, "comp_oob", np.where((kind == "run") & oob, "run_oob", np.where((kind == "scramble") & oob, "scramble_oob", kind)))
    sd = sc.score_differential.fillna(0).to_numpy(float)
    tb = np.where(sc.qtr >= 5, 7, np.where(sc.qtr == 1, 0, np.where(sc.qtr == 2, np.where(sc.game_seconds_remaining <= 120 + 1800, 2, 1), np.where(sc.qtr == 3, 3, np.where(sc.game_seconds_remaining <= 120, 6, np.where(sc.game_seconds_remaining <= 300, 5, 4))))))
    mode = np.where(((tb == 2) | (tb >= 5) & (tb != 7)) & (sd < 0), 1, np.where((tb >= 5) & (tb != 7) & (sd > 0), 2, np.where((tb == 4) & (sd < -8), 1, 0)))
    sc["ck"], sc["cm"] = kind, mode
    P["dt"] = {(k, int(m)): g.dt.to_numpy(float) for (k, m), g in sc.groupby(["ck", "cm"]) if len(g) >= 40}
    P["dt_kind"] = {k: g.dt.to_numpy(float) for k, g in sc[sc.cm == 0].groupby("ck")}
    sc["kind_row"] = kind
    P["_clock_rows"] = sc[["posteam", "season", "game_id", "dt", "ck", "cm"]]
    # field goals
    fg = plays[(plays.field_goal_attempt == 1) & plays.kick_distance.notna()]
    from sklearn.linear_model import LogisticRegression
    dist = fg.kick_distance.to_numpy(float)
    X = np.c_[dist, dist ** 2 / 100]
    lr = LogisticRegression(C=50, max_iter=1000).fit(X, (fg.field_goal_result == "made").astype(int), sample_weight=fg.season.map(SEASON_W).to_numpy(float))
    P["fg_make"] = {int(d): float(lr.predict_proba(np.array([[d, d ** 2 / 100]]))[0, 1]) for d in range(18, 76)}
    xp = plays[plays.extra_point_attempt == 1]
    P["xp"] = float((xp.extra_point_result == "good").mean())
    # drives: start positions by transition
    s2 = plays[plays.posteam.notna() & plays.down.notna() & plays.play_type.isin(["pass", "run", "no_play", "qb_kneel", "qb_spike"])].sort_values(["game_id", "play_id"])
    gb = s2.groupby(["game_id", "fixed_drive"])
    dr = pd.DataFrame({"first_yl": gb.yardline_100.first(), "last_yl": gb.yardline_100.last(), "trans": gb.drive_start_transition.first(), "res": gb.fixed_drive_result.first(), "season": gb.season.first(), "team": gb.posteam.first()}).reset_index()
    dr["next_first"] = dr.groupby("game_id").first_yl.shift(-1)
    dr["next_trans"] = dr.groupby("game_id").trans.shift(-1)
    ko = dr[(dr.trans == "KICKOFF") & (dr.season >= dr.season.max() - 1)]      # current kickoff rules = last two seasons available
    P["ko_start"] = ko.first_yl.dropna().to_numpy(float)
    pu = dr[(dr.next_trans == "PUNT")].dropna(subset=["next_first"])
    pu = pu.assign(pband=np.digitize(pu.last_yl, [46, 61, 76, 90]))
    P["punt_start"] = {int(b): g.next_first.to_numpy(float) for b, g in pu.groupby("pband")}
    for tr, name in (("INTERCEPTION", "int_start"), ("FUMBLE", "fum_start")):
        t_ = dr[(dr.next_trans == tr)].dropna(subset=["next_first"])
        t_ = t_.assign(band=np.minimum((t_.last_yl // 10).astype(int), 9))
        P[name] = {int(b): g.next_first.to_numpy(float) for b, g in t_.groupby("band")}
    # punt / kickoff returns TD rates
    P["punt_ret_td"] = float(plays[plays.play_type == "punt"].return_touchdown.fillna(0).mean())
    P["ko_ret_td"] = float(plays[(plays.play_type == "kickoff") & (plays.season >= plays.season.max() - 1)].return_touchdown.fillna(0).mean())
    # 4th down decision
    f4 = plays[(plays.down == 4) & plays.posteam.notna() & plays.yardline_100.notna() & plays.score_differential.notna() & (plays.qb_kneel == 0) & (plays.qb_spike == 0)].copy()
    f4["choice"] = np.select([f4.play_type == "punt", f4.play_type == "field_goal", f4.play_type.isin(["pass", "run"])], [0, 1, 2], default=-1)
    f4 = f4[f4.choice >= 0]
    f4["posteam_timeouts_remaining"] = f4.posteam_timeouts_remaining.fillna(2)
    f4["defteam_timeouts_remaining"] = f4.defteam_timeouts_remaining.fillna(2)
    from sklearn.ensemble import HistGradientBoostingClassifier
    m4 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=16, min_samples_leaf=60, l2_regularization=2.0, random_state=0)
    m4.fit(f4[FEATS].to_numpy(float), f4.choice.to_numpy(int), sample_weight=f4.season.map(SEASON_W).to_numpy(float))
    G = pd.DataFrame(grid_features(), columns=FEATS)
    P["fourth"] = m4.predict_proba(G[G.down == 4]) if False else None
    g4 = G[G.down == 4].index.to_numpy()
    probs = m4.predict_proba(G[FEATS])
    P["fourth"] = probs                       # (N_STATES, 3): punt, fg, go
    P["fourth_n"] = len(f4)
    E = build_event_models(plays)
    for k in ("go2_tab", "p2", "go2_rate", "onside_tab", "onside_rec", "onside_kept_start", "onside_lost_start", "onside_n", "oob_rate", "to_tab", "to_rate_overall", "dt_to", "to_pre_h1", "to_pre_h2"):
        P[k] = E[k]
    P["dt"], P["dt_kind"], P["_clock_rows"] = E["dt"], E["dt_kind"], E["clock_rows"]      # clock pools now exclude intervals that contain a timeout
    return P


# ═══ team / QB effects (ridge, recency-weighted, game-bootstrappable) ═════════════════════════════
import scipy.sparse as sp

TEAMS = sorted("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split())
STAGES = ("pass", "sack", "scr", "int", "comp", "pen_off", "pen_def", "pass_rz", "td_rz", "td_open")      # logistic stages (rest are linear)
SEASONS = (2023, 2024, 2025, 2026)
AV_COLS = ("a_ol", "a_wr", "a_te", "a_rb", "d_dl", "d_lb", "d_cb", "d_s")      # last game's starters now missing: own offence (a_*) / opposing defence (d_*)
AV_SRC = {"a_ol": "ol_lost", "a_wr": "wr_lost", "a_te": "te_lost", "a_rb": "rb_lost", "d_dl": "dl_lost", "d_lb": "lb_lost", "d_cb": "cb_lost", "d_s": "s_lost"}
LINEUP_PATH = ROOT / "data" / "nfl_lineup_lost.pkl"


def _logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def design(df: pd.DataFrame, qb_index: dict, use_qb: bool, team_index=None) -> sp.csr_matrix:
    team_index = team_index or {t: i for i, t in enumerate(TEAMS)}
    n = len(df)
    rows = np.arange(n)
    off = sp.csr_matrix((np.ones(n), (rows, df.posteam.map(team_index).to_numpy())), shape=(n, len(TEAMS)))
    de = sp.csr_matrix((np.ones(n), (rows, df.defteam.map(team_index).to_numpy())), shape=(n, len(TEAMS)))
    parts = [off, de]
    if use_qb:
        qi = df.qb_id.map(qb_index)
        ok = qi.notna().to_numpy()
        qm = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], qi[ok].astype(int).to_numpy())), shape=(n, len(qb_index)))
        low = sp.csr_matrix(df.qb_low.to_numpy(float).reshape(-1, 1))
        parts += [qm, low]
    parts.append(sp.csr_matrix(df.home_off.to_numpy(float).reshape(-1, 1)))
    sea = df.season.to_numpy(int)
    parts.append(sp.csr_matrix(np.stack([(sea == y).astype(float) for y in SEASONS], axis=1)))      # league environment of each season
    parts.append(sp.csr_matrix(df[list(AV_COLS)].to_numpy(float)))                                     # missing starters (lineup availability)
    return sp.hstack(parts).tocsr()


def alpha_vec(n_qb: int, use_qb: bool, a_team: float, a_qb: float, a_low: float):
    a = [a_team] * len(TEAMS) * 2
    if use_qb:
        a += [a_qb] * n_qb + [a_low]
    a += [5.0]                                   # home-field term, lightly regularised
    a += [60.0] * len(SEASONS)                   # season (league-environment) terms: the "present of the league", shrunk by sample size
    a += [150.0] * len(AV_COLS)                  # missing-starter terms (counts, mean ~0.3): mild ridge
    return np.array(a, float)


def ridge_logit(y, offset, X, w, alpha, iters=12):
    th = np.zeros(X.shape[1])
    for _ in range(iters):
        p = _sigmoid(offset + X @ th)
        g = X.T @ (w * (y - p)) - alpha * th
        Wd = w * p * (1 - p)
        H = (X.T @ sp.diags(Wd) @ X).toarray() + np.diag(alpha)
        step = np.linalg.solve(H, g)
        th += step
        if np.abs(step).max() < 1e-6:
            break
    return th


def ridge_lin(y, offset, X, w, alpha):
    r = y - offset
    H = (X.T @ sp.diags(w) @ X).toarray() + np.diag(alpha)
    return np.linalg.solve(H, X.T @ (w * r))


def td_table_lookup(P: dict, kinds, down, ytg, yl) -> np.ndarray:
    """P(TD) for each play from the HGB tables (p_td_comp / p_td_run / p_td_scr), nearest distance bucket."""
    grid = np.array(P["td_ytg"], float)
    ti = np.abs(np.minimum(ytg, yl)[:, None] - grid[None, :]).argmin(axis=1)
    di = np.clip(down.astype(int) - 1, 0, 3)
    yi = np.clip(np.round(yl).astype(int), 1, 100)
    out = np.zeros(len(kinds))
    for kind, nm in (("comp", "p_td_comp"), ("run", "p_td_run"), ("scramble", "p_td_scr")):
        m = kinds == kind
        out[m] = np.asarray(P[nm])[di[m], ti[m], yi[m]]
    return np.clip(out, 1e-4, 0.995)


def attach_lineup(s: pd.DataFrame) -> pd.DataFrame:
    """Add the 8 missing-starter counts to every snap (0 where the depth-chart history is unknown)."""
    if LINEUP_PATH.exists():
        L = pd.read_pickle(LINEUP_PATH)
    else:
        sys.path.insert(0, str(Path(__file__).parent))
        import nfl_availability as av
        L = av.lineup_changes()
        L.to_pickle(LINEUP_PATH)
    own = L[["game_id", "team"] + [AV_SRC[c] for c in AV_COLS[:4]]].rename(columns={"team": "posteam", **{AV_SRC[c]: c for c in AV_COLS[:4]}})
    dfn = L[["game_id", "team"] + [AV_SRC[c] for c in AV_COLS[4:]]].rename(columns={"team": "defteam", **{AV_SRC[c]: c for c in AV_COLS[4:]}})
    s = s.drop(columns=[c for c in AV_COLS if c in s.columns]).merge(own, on=["game_id", "posteam"], how="left").merge(dfn, on=["game_id", "defteam"], how="left")
    miss = float(s[list(AV_COLS)].isna().any(axis=1).mean()) if len(s) else 0.0
    if miss > 0.02:                                     # a stale data/nfl_lineup_lost.pkl silently zero-filled every newer game: say so
        warnings.warn(f"attach_lineup: {miss:.1%} of snaps have no lineup history (stale {LINEUP_PATH.name}?) -> missing-starter terms are 0 there", RuntimeWarning)
    s[list(AV_COLS)] = s[list(AV_COLS)].fillna(0.0)
    return s


def prepare_effect_frames(snaps: pd.DataFrame, B: dict, P: dict) -> dict:
    s = attach_lineup(snaps.copy())
    tot = s[s.dropback == 1].groupby("qb_id").size()
    s["qb_low"] = ((s.qb_id.map(tot).fillna(0) < 200) & s.qb_id.notna()).astype(float)
    s["zn"] = s.yardline_100.map(zone)
    s["yg"] = np.minimum(s.ydstogo, s.yardline_100).map(ygroup)
    reg = s[s.kind != "nplay"]
    db = reg[reg.dropback == 1]
    nb = db[db.kind != "sack"]
    at = nb[nb.kind != "scramble"]
    nc = at[at.kind != "int"]
    td_off = ((reg.touchdown == 1) & (reg.td_team == reg.posteam))
    comp = reg[(reg.kind == "comp") & ~td_off]
    run = reg[(reg.kind == "run") & ~td_off]
    fr = {
        "pass": (reg, reg.dropback.to_numpy(float), _logit(B["p_pass"][reg.s.to_numpy()]), False),
        "sack": (db, (db.kind == "sack").to_numpy(float), _logit(B["p_sack"][db.s.to_numpy()]), True),
        "scr": (nb, (nb.kind == "scramble").to_numpy(float), _logit(B["p_scr"][nb.s.to_numpy()]), True),
        "int": (at, (at.kind == "int").to_numpy(float), _logit(B["p_int"][at.s.to_numpy()]), True),
        "comp": (nc, (nc.kind == "comp").to_numpy(float), _logit(B["p_comp"][nc.s.to_numpy()]), True),
    }
    def pool_mean(df, name):
        fine, coarse, gl = P[name]["fine"], P[name]["coarse"], P[name].get("gl", {})
        out = np.empty(len(df))
        for i, (dn, yg, zn, yl_) in enumerate(zip(df.down.to_numpy(int), df.yg.to_numpy(int), df.zn.to_numpy(int), df.yardline_100.to_numpy(float))):
            a = gl.get(int(yl_)) if yl_ <= 10 else None
            if a is None:
                a = fine.get((dn, yg, zn))
            out[i] = (a if a is not None else coarse[(yg, zn)]).mean()
        return out
    fr["comp_yds"] = (comp, comp.yards_gained.to_numpy(float), pool_mean(comp, "comp_yds"), True)
    fr["run_yds"] = (run, run.yards_gained.to_numpy(float), pool_mean(run, "run_yds"), False)
    # penalties (nullified snaps), red-zone play-calling, touchdown probability by zone
    fr["pen_off"] = (s, ((s.kind == "nplay") & (s.penalty_team == s.posteam)).to_numpy(float), _logit(np.minimum(B["p_pen_off"][s.s.to_numpy()], 0.12)), False)
    fr["pen_def"] = (s, ((s.kind == "nplay") & (s.penalty_team == s.defteam)).to_numpy(float), _logit(np.minimum(B["p_pen_def"][s.s.to_numpy()], 0.08)), False)
    rz = reg[reg.yardline_100 <= 20]
    fr["pass_rz"] = (rz, rz.dropback.to_numpy(float), _logit(B["p_pass"][rz.s.to_numpy()]), False)
    sc = s[s.kind.isin(["comp", "run", "scramble"])].copy()
    sc["td_flag"] = ((sc.touchdown == 1) & (sc.td_team == sc.posteam)).astype(float)
    sc["p0"] = td_table_lookup(P, sc.kind.to_numpy(), sc.down.to_numpy(int), sc.ydstogo.to_numpy(float), sc.yardline_100.to_numpy(float))
    for nm, m in (("td_rz", sc.yardline_100 <= 20), ("td_open", sc.yardline_100 > 20)):
        x = sc[m.to_numpy()]
        fr[nm] = (x, x.td_flag.to_numpy(float), _logit(x.p0.to_numpy(float)), False)
    return fr, s


def fit_effects(fr: dict, qb_ids: list, alphas: dict, game_mask=None, season_mult: dict | None = None) -> dict:
    qb_index = {q: i for i, q in enumerate(qb_ids)}
    eff = {}
    for stage, (df, y, off, use_qb) in fr.items():
        d = df
        yy, oo = y, off
        mult = None
        if game_mask is not None:
            m = d.game_id.isin(game_mask).to_numpy()
            d, yy, oo = d[m], y[m], off[m]
            if isinstance(game_mask, dict):                         # {game_id: times drawn}: a true bootstrap resample (duplicates carry weight)
                mult = d.game_id.map(game_mask).to_numpy(float)
        X = design(d, qb_index, use_qb)
        a = alphas[stage]
        al = alpha_vec(len(qb_index), use_qb, a[0], a[1], a[2])
        w = d.w.to_numpy(float)
        if mult is not None:
            w = w * mult
        if season_mult:
            w = w * d.season.map(lambda y: season_mult.get(y, 1.0)).to_numpy(float)
        th = (ridge_logit if stage in STAGES else ridge_lin)(yy, oo, X, w, al)
        nT = len(TEAMS)
        eff[stage] = {"off": dict(zip(TEAMS, th[:nT])), "def": dict(zip(TEAMS, th[nT:2 * nT]))}
        nS, nA = len(SEASONS), len(AV_COLS)
        eff[stage]["av"] = {c: float(v) for c, v in zip(AV_COLS, th[-nA:])}
        th = th[:-nA]
        eff[stage]["home"] = float(th[-nS - 1])          # per +1 of (home=+1 / away=-1); offence at home gets +home, away -home
        eff[stage]["env"] = {y: float(v) for y, v in zip(SEASONS, th[-nS:])}
        if use_qb:
            eff[stage]["qb"] = dict(zip(qb_ids, th[2 * nT:2 * nT + len(qb_ids)]))
            eff[stage]["qblow"] = float(th[-nS - 2])
    return eff


# ═══ event clock pools, tempo, parameter assembly ═══════════════════════════════════════════════
ALPHAS = {"pass": (500, 500, 5), "sack": (80, 120, 5), "scr": (80, 120, 5), "int": (500, 500, 5), "comp": (500, 500, 5),
          "comp_yds": (200, 250, 5), "run_yds": (200, 250, 5),                     # chosen on the 2026 holdout (train 2023-25)
          "pen_off": (300, 0, 0), "pen_def": (3000, 0, 0), "pass_rz": (50, 0, 0), "td_rz": (300, 0, 0), "td_open": (200, 0, 0)}


def build_event_dt(plays: pd.DataFrame) -> dict:
    sc = plays[plays.game_seconds_remaining.notna() & plays.posteam.notna() & plays.play_type.isin(["pass", "run", "no_play", "qb_kneel", "qb_spike", "punt", "field_goal"])].sort_values(["game_id", "play_id"]).copy()
    sc["nxt"] = sc.groupby("game_id").game_seconds_remaining.shift(-1)
    sc["nq"] = sc.groupby("game_id").qtr.shift(-1)
    sc["dt"] = sc.game_seconds_remaining - sc.nxt
    sc = sc[(sc.nq == sc.qtr) & sc.dt.between(0, 150)]
    td_off = (sc.touchdown == 1) & (sc.td_team == sc.posteam)
    td_def = (sc.touchdown == 1) & (sc.td_team == sc.defteam)
    ev = np.select([td_off | td_def, (sc.play_type == "field_goal") & (sc.field_goal_result == "made"), (sc.play_type == "field_goal"), sc.play_type == "punt",
                    (sc.interception == 1) | (sc.fumble_lost == 1), sc.fourth_down_failed == 1], ["td", "fg_made", "fg_miss", "punt", "turnover", "downs"], default="")
    return {k: sc[ev == k].dt.to_numpy(float) for k in ("td", "fg_made", "fg_miss", "punt", "turnover", "downs")}


def tempo_offsets(P: dict, k: float = 900.0) -> dict:
    r = P["_clock_rows"]
    r = r[(r.cm == 0) & r.ck.isin(["inc", "comp", "comp_oob", "run", "run_oob", "sack", "scramble"])].copy()
    r["w"] = r.season.map(SEASON_W)
    means = {kk: v.mean() for kk, v in P["dt_kind"].items()}
    r["res"] = r.dt - r.ck.map(means)
    g = r.groupby("posteam").apply(lambda d: pd.Series({"s": (d.res * d.w).sum(), "w": d.w.sum()}), include_groups=False)
    return {t: float(g.loc[t, "s"] / (g.loc[t, "w"] + k)) if t in g.index else 0.0 for t in TEAMS}


def assemble_params(n_boot: int = 24, seed: int = 7, years=(2023, 2024, 2025, 2026), max_week: dict | None = None, season_mult: dict | None = None) -> dict:
    plays = load_plays(years, max_week)
    snaps = prep_snaps(plays)
    B = fit_baselines(snaps)
    P = build_pools(plays, snaps)
    P["event_dt"] = build_event_dt(plays)
    fr, s = prepare_effect_frames(snaps, B, P)
    qb_ids = sorted(s.qb_id.dropna().unique().tolist())
    eff = fit_effects(fr, qb_ids, ALPHAS, season_mult=season_mult)
    rng = np.random.default_rng(seed)
    games = s.game_id.unique()
    boots = []
    for _ in range(n_boot):                                    # game bootstrap: parameter uncertainty for the simulation
        pick = dict(Counter(rng.choice(games, len(games), replace=True).tolist()))      # multiplicities kept: set() collapsed the draw to a ~63% subsample
        boots.append(fit_effects(fr, qb_ids, ALPHAS, game_mask=pick, season_mult=season_mult))
    qb_tot = s[s.dropback == 1].groupby("qb_id").size().to_dict()
    qb_names = s[s.dropback == 1].dropna(subset=["passer_player_name"]).groupby("qb_id").passer_player_name.last().to_dict()
    qb_team = s[(s.dropback == 1) & (s.season == max(years))].groupby("qb_id").posteam.last().to_dict()      # current roster = latest loaded season (was hard-coded 2026)
    par = {"cur_season": int(max(years)), "B": {k: v for k, v in B.items()}, "P": {k: v for k, v in P.items() if not k.startswith("_")}, "eff": eff, "boots": boots,
           "tempo": tempo_offsets(P), "qb_ids": qb_ids, "qb_tot": qb_tot, "qb_names": qb_names, "qb_team": qb_team, "built": pd.Timestamp.now().isoformat()}
    return par


def save_params(par: dict, path: Path = PARAMS_PATH):
    path.parent.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(par, f)


def load_params(path: Path = PARAMS_PATH) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ═══ the game engine ═══════════════════════════════════════════════════════════════════════════════
import math
import random


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


_SHARED: dict = {}


def _shared_lists(P: dict, B: dict) -> dict:
    """Python-list views of the (read-only) params tables, cached per (P, B) object pair: .tolist() of the 90k-row 4th-down table etc. was 70% of GameSim construction."""
    key = (id(P), id(B))
    hit = _SHARED.get(key)
    if hit is not None and hit[0] is P and hit[1] is B:
        return hit[2]
    d = {"L": {k: _logit(B[k]).tolist() for k in ("p_pass", "p_sack", "p_scr", "p_int", "p_comp")},
         "fum_run": B["p_fum_run"].tolist(),
         "pen_off": _logit(np.minimum(B["p_pen_off"], 0.12)).tolist(),
         "pen_def": _logit(np.minimum(B["p_pen_def"], 0.08)).tolist(),
         "fourth": P["fourth"].tolist(), "go2": P["go2_tab"].tolist(), "on_tab": P["onside_tab"].tolist(),
         "on_kept": P["onside_kept_start"].tolist(), "on_lost": P["onside_lost_start"].tolist(), "to_tab": P["to_tab"].tolist(),
         "dt_to": {k: v.tolist() for k, v in P["dt_to"].items()}, "to_pre": (P["to_pre_h1"].tolist(), P["to_pre_h2"].tolist()),
         "comp_f": {k: v.tolist() for k, v in P["comp_yds"]["fine"].items()}, "comp_c": {k: v.tolist() for k, v in P["comp_yds"]["coarse"].items()},
         "comp_gl": {k: v.tolist() for k, v in P["comp_yds"]["gl"].items()}, "run_gl": {k: v.tolist() for k, v in P["run_yds"]["gl"].items()},
         "scr_gl": {k: v.tolist() for k, v in P["scr_gl"].items()}, "run_f": {k: v.tolist() for k, v in P["run_yds"]["fine"].items()},
         "run_c": {k: v.tolist() for k, v in P["run_yds"]["coarse"].items()}, "sack_p": {k: v.tolist() for k, v in P["sack_yds"].items()},
         "scr_p": {k: v.tolist() for k, v in P["scr_yds"].items()}, "scr_any": np.concatenate(list(P["scr_yds"].values())).tolist(),
         "pen_o": P["pen_off_yds"].tolist(), "pen_d": P["pen_def_yds"].tolist(), "pen_a1": P["pen_def_auto1"].tolist()}
    dt, dk = P["dt"], P["dt_kind"]
    d["dt"] = {}
    for kind in ("inc", "comp", "run", "sack", "scramble", "nplay"):
        for m in (0, 1, 2):
            base = [kk for kk in dt if kk[1] == m and kk[0].split("_")[0] == kind]
            arr = np.concatenate([dt[kk] for kk in base]) if base else np.concatenate([v for kk, v in dk.items() if kk.split("_")[0] == kind])
            d["dt"][(kind, m)] = arr.tolist()
    d["ev_dt"] = {k: v.tolist() for k, v in P["event_dt"].items()}
    d["ko_start"] = P["ko_start"].tolist()
    d["punt_start"] = {k: v.tolist() for k, v in P["punt_start"].items()}
    d["int_start"] = {k: v.tolist() for k, v in P["int_start"].items()}
    d["fum_start"] = {k: v.tolist() for k, v in P["fum_start"].items()}
    _SHARED[key] = (P, B, d)
    return d


class GameSim:
    """One matchup, many games. side 0 = home, side 1 = away."""

    def __init__(self, par: dict, home: str, away: str, qb_home: str, qb_away: str, eff: dict | None = None, seed: int = 0, neutral: bool = False, avail: dict | None = None):
        P = par["P"]
        B = par["B"]
        eff = eff or par["eff"]
        self.par, self.P = par, P
        self.teams = (home, away)
        self.rnd = random.Random(seed)
        sh = _shared_lists(P, B)                                       # list-ified pools: built once per params object, shared by all GameSim of the same params (24 bootstraps x every request)
        self.L, self.fum_run, self.pen_off, self.pen_def = sh["L"], sh["fum_run"], sh["pen_off"], sh["pen_def"]
        self.cur = par.get("cur_season", 2026)
        self.fourth, self.go2, self.p2 = sh["fourth"], sh["go2"], P["p2"]
        self.on_tab, self.on_rec, self.on_kept, self.on_lost = sh["on_tab"], P["onside_rec"], sh["on_kept"], sh["on_lost"]
        self.to_tab, self.dt_to, self.oob, self.to_pre = sh["to_tab"], sh["dt_to"], P["oob_rate"], sh["to_pre"]
        self.ytg_grid = P["td_ytg"]
        kt = par.get("kappa_td", 1.0)
        self.p_td = {k: np.minimum(np.asarray(P[k]) * kt, 0.995).tolist() for k in ("p_td_comp", "p_td_run", "p_td_scr")}
        self.neutral = neutral
        av_h, av_a = (avail or {}).get("home", {}), (avail or {}).get("away", {})        # {'ol_lost': n, 'cb_lost': n, ...} missing starters per team
        self.z = [self._offsets(eff, home, away, qb_home, par, 0.0 if neutral else 1.0, self.cur, av_h, av_a), self._offsets(eff, away, home, qb_away, par, 0.0 if neutral else -1.0, self.cur, av_a, av_h)]
        self.tempo = [par["tempo"][home], par["tempo"][away]]
        self.qb = (qb_home, qb_away)
        for k in ("comp_f", "comp_c", "comp_gl", "run_gl", "scr_gl", "run_f", "run_c", "sack_p", "scr_p", "scr_any", "pen_o", "pen_d", "pen_a1", "dt", "ev_dt",
                  "ko_start", "punt_start", "int_start", "fum_start"):
            setattr(self, k, sh[k])
        self._td_idx: dict = {}                                        # nearest TD-table distance bucket by min(ytg, yl) (pure function of it)

    @staticmethod
    def _offsets(eff, off_team, def_team, qb, par, home_sign=0.0, cur=2026, av_off=None, av_def=None):
        low = 1.0 if par["qb_tot"].get(qb, 0) < 200 else 0.0
        z = {}
        for st, e in eff.items():
            v = e["off"][off_team] + e["def"][def_team]
            if "qb" in e:
                v += e["qb"].get(qb, 0.0) + e["qblow"] * low
            v += e.get("home", 0.0) * home_sign
            v += e.get("env", {}).get(cur, 0.0)                         # league environment of the current season (shrunk)
            for c, coef in e.get("av", {}).items():                     # missing starters: own offence (a_*), opposing defence (d_*)
                src = av_off if c.startswith("a_") else av_def
                v += coef * float((src or {}).get(AV_SRC[c], 0.0))
            z[st] = v
        return z

    # ---- sampling helpers
    def _pick(self, arr):
        return arr[int(self.rnd.random() * len(arr))]

    def _ptd(self, name, down, ytg, yl, shift=0.0):
        d_ = min(ytg, yl)
        t = self._td_idx.get(d_)
        if t is None:
            g = self.ytg_grid
            t = self._td_idx[d_] = min(range(len(g)), key=lambda i: abs(g[i] - d_))
        p = self.p_td[name][down - 1][t][int(min(max(yl, 1), 100))]
        if shift:
            p = _sig(_logit(p) + shift) if False else 1.0 / (1.0 + math.exp(-(math.log(p / (1.0 - p)) + shift)))
        return p

    def _nontd(self, arr, yl):
        for _ in range(6):
            v = self._pick(arr)
            if v < yl:
                return v
        return max(min(arr), 0.0) if min(arr) < yl else yl - 1.0

    def _dt(self, kind, mode, tempo):
        v = self._pick(self.dt[(kind, mode)])
        return max(0.0, v + (tempo if mode == 0 else 0.0))

    def play_game(self, trace: bool = False, start: dict | None = None) -> dict:
        rnd = self.rnd.random
        P, T = self.P, self.teams
        score = [0, 0]
        stat = [dict(plays=0, att=0, comp=0, pyds=0.0, rush=0, ryds=0.0, sacks=0, syds=0.0, ints=0, fum=0, pen=0, pen_yds=0, fd=0, td=0, fga=0, fgm=0, punts=0, top=0.0,
                     drives=0, rz_trips=0, rz_td=0, t3a=0, t3c=0, ptd=0, g4a=0, g4c=0, expl=0, tp_att=0, tp_made=0, onside=0, tos=0) for _ in range(2)]
        log = [] if trace else None
        drives = []
        first_recv = 0 if rnd() < 0.5 else 1
        recv2 = 1 - first_recv
        gsec, half, ot, ot_drives = 3600.0, 1, False, 0

        def cur_qtr():
            return 5 if ot else (1 if gsec > 2700 else 2 if gsec > 1800 else 3 if gsec > 900 else 4)

        def xp_after(side):
            sd_ = int(score[side] - score[1 - side])                     # score gap after the TD, before the try
            i = min(max(sd_, -30), 30) + 30
            q_ = cur_qtr()
            if rnd() < self.go2[i][7 if ot else time_bin(q_, gsec)]:      # data-driven decision to go for two
                stat[side]["tp_att"] += 1
                if rnd() < self.p2:
                    score[side] += 2
                    stat[side]["tp_made"] += 1
            elif rnd() < P["xp"]:
                score[side] += 1

        def kickoff(kicker):
            k = kicker
            while True:
                rec = 1 - k
                kd = int(score[k] - score[rec])
                if rnd() < self.on_tab[min(max(kd, -30), 30) + 30][7 if ot else time_bin(cur_qtr(), gsec)]:      # onside attempt
                    stat[k]["onside"] += 1
                    if rnd() < self.on_rec:
                        return k, float(self._pick(self.on_kept))
                    return rec, float(self._pick(self.on_lost))
                if rnd() < P["ko_ret_td"]:
                    score[rec] += 6
                    xp_after(rec)
                    stat[rec]["td"] += 1
                    k = rec
                    continue
                return rec, float(self._pick(self.ko_start))

        tos = [3, 3]                                                    # timeouts left per half, by side
        pre_done = [False, False]                                       # has the "timeouts already spent before the final phase" draw been applied this half?

        def spend_pre(h):
            for sd_ in (0, 1):
                u = rnd()
                used = 0
                acc = 0.0
                for k_, p_ in enumerate(self.to_pre[h]):
                    acc += p_
                    if u < acc:
                        used = k_
                        break
                tos[sd_] = max(3 - used, 0)
                stat[sd_]["tos"] += used
        first_sit = None
        if start:                                                       # juego EN VIVO: arranca con el marcador, el reloj, la posesion, la yarda, el down y los timeouts reales
            score[0], score[1] = int(start["score"][0]), int(start["score"][1])
            gsec = float(start["gsec"])
            half = 2 if gsec <= 1800.0 else 1
            if start.get("poss") is not None and start.get("yl") is not None:
                poss, yl = int(start["poss"]), float(start["yl"])        # yl = yardas hasta la zona de anotacion rival, desde el ataque
                if start.get("down") in (1, 2, 3, 4) and (start.get("ytg") or 0) > 0:
                    first_sit = (int(start["down"]), float(min(start["ytg"], yl)))
            else:                                                       # sin posesion conocida (medio tiempo / entre series): quien recibe es desconocido, 50/50
                poss, yl = kickoff(0 if rnd() < 0.5 else 1)
            if start.get("timeouts"):
                tos[0], tos[1] = int(start["timeouts"][0]), int(start["timeouts"][1])
                pre_done[half - 1] = True                               # los timeouts reales ya descuentan los gastados: no re-sortear "gastados antes de la fase final" (pisaba los reales)
            if start.get("ot") and start.get("poss") is not None:       # TIEMPO EXTRA en curso: la serie actual es la 1a del OT (el equipo con la bola es quien recibio primero)
                ot, half, ot_drives, ot_first = True, 2, int(start.get("ot_drives", 0)), int(start.get("ot_first", start["poss"]))
        else:
            poss, yl = kickoff(1 - first_recv)
        n_drive = 0
        while True:
            n_drive += 1
            if n_drive > 60:                      # safety valve: a real game has ~22 drives
                break
            down, ytg = 1, min(10.0, yl)
            if first_sit is not None:
                down, ytg = first_sit; first_sit = None
            dstart_gsec, dplays, dyds, dres, rz = gsec, 0, 0.0, None, False
            start_yl = yl
            stat[poss]["drives"] += 1
            stop_game = False
            nxt_poss, nxt_yl = None, None
            while True:
                end_p = 1800.0 if (half == 1 and not ot) else 0.0
                if (not ot) and half == 1 and not pre_done[0] and gsec <= 1920:
                    pre_done[0] = True
                    spend_pre(0)
                if (not ot) and half == 2 and not pre_done[1] and gsec <= 300:
                    pre_done[1] = True
                    spend_pre(1)
                if gsec <= end_p:
                    dres = "HALF" if (half == 1 and not ot) else "END"
                    break
                qtr = 5 if ot else (1 if gsec > 2700 else 2 if gsec > 1800 else 3 if gsec > 900 else 4)
                off, de = poss, 1 - poss
                sd = int(score[off] - score[de])
                s = state_index(down, ytg, yl, sd, qtr, gsec)
                tb = 7 if ot else time_bin(qtr, gsec)
                mode = 1 if (tb == 2) or ((tb in (5, 6)) and sd < 0) or (tb == 4 and sd < -8) else (2 if (tb in (5, 6) and sd > 0) else 0)
                tempo = self.tempo[off]
                # last seconds of a half (or a tied / one-score-down game): kick the field goal instead of letting the clock die
                if (not ot) and (gsec - end_p) <= 12.0 and yl <= 55 and (half == 1 or -3 <= sd <= 0) and down <= 3:
                    dist = int(yl + 17)
                    stat[off]["fga"] += 1
                    made = rnd() < P["fg_make"][min(max(dist, 18), 75)]
                    if made:
                        score[off] += 3
                        stat[off]["fgm"] += 1
                        nxt_poss, nxt_yl = kickoff(off)
                        dres = "FG"
                    else:
                        nxt_poss, nxt_yl = de, float(min(80.0, 100.0 - (yl + 7)))
                        dres = "MFG"
                    gsec = end_p
                    if trace:
                        log.append((n_drive, qtr, gsec, T[off], down, ytg, yl, "FG" + ("+" if made else "-"), dist, f"{dist}-yd FG (clock) {'GOOD' if made else 'NO GOOD'}"))
                    break
                # victory formation
                if (not ot) and qtr == 4 and sd > 0 and gsec <= 70 and down <= 3:
                    gsec -= 40.0
                    stat[off]["top"] += 40.0
                    down += 1
                    stat[off]["plays"] += 1
                    dplays += 1
                    if trace:
                        log.append((n_drive, qtr, gsec, T[off], down - 1, ytg, yl, "KNEEL", 0, "kneel"))
                    if gsec <= 0:
                        dres = "END"
                        break
                    continue
                # fourth down
                if down == 4:
                    pr = self.fourth[s]
                    u = rnd()
                    ch = 0 if u < pr[0] else 1 if u < pr[0] + pr[1] else 2
                    if ch == 1 and yl > 52:
                        ch = 0
                    if ch == 0 and yl <= 33 and pr[2] > 0.5:
                        ch = 2
                    if ch == 0:
                        stat[off]["punts"] += 1
                        stat[off]["plays"] += 1
                        dt = self._pick(self.ev_dt["punt"])
                        gsec -= dt
                        stat[off]["top"] += dt
                        pb = int(np.digitize(yl, [46, 61, 76, 90]))
                        if trace:
                            log.append((n_drive, qtr, gsec, T[off], 4, ytg, yl, "PUNT", 0, "punt"))
                        if rnd() < P["punt_ret_td"]:
                            score[de] += 6
                            xp_after(de)
                            stat[de]["td"] += 1
                            nxt_poss, nxt_yl = kickoff(de)
                            dres = "PUNT_TD"
                        else:
                            nxt_poss, nxt_yl = de, float(self._pick(self.punt_start[pb]))
                            dres = "PUNT"
                        break
                    if ch == 1:
                        dist = int(yl + 17)
                        stat[off]["fga"] += 1
                        stat[off]["plays"] += 1
                        made = rnd() < P["fg_make"][min(max(dist, 18), 75)]
                        if made:
                            score[off] += 3
                            stat[off]["fgm"] += 1
                            dt = self._pick(self.ev_dt["fg_made"])
                            nxt_poss, nxt_yl = kickoff(off)
                            dres = "FG"
                        else:
                            dt = self._pick(self.ev_dt["fg_miss"])
                            nxt_poss, nxt_yl = de, float(min(80.0, 100.0 - (yl + 7)))
                            dres = "MFG"
                        gsec -= dt
                        stat[off]["top"] += dt
                        if trace:
                            log.append((n_drive, qtr, gsec, T[off], 4, ytg, yl, "FG" + ("+" if made else "-"), dist, f"{dist}-yd FG {'GOOD' if made else 'NO GOOD'}"))
                        break
                # penalties (snap nullified)
                r = rnd()
                zz = self.z[off]
                po, pd_ = _sig(self.pen_off[s] + zz["pen_off"]), _sig(self.pen_def[s] + zz["pen_def"])
                if r < po + pd_:
                    dt = self._dt("nplay", mode, tempo)
                    pstate = (down, ytg, yl)
                    if r < po:
                        y = float(int(min(self._pick(self.pen_o), max((100.0 - yl) / 2.0, 1.0))))
                        y = max(y, 1.0)
                        yl += y
                        ytg += y
                        stat[off]["pen"] += 1
                        stat[off]["pen_yds"] += y
                        txt = f"offensive penalty -{int(y)}"
                    else:
                        y = float(int(min(self._pick(self.pen_d), max(yl / 2.0, 1.0))))
                        y = max(y, 1.0)
                        a1 = self._pick(self.pen_a1)
                        stat[de]["pen"] += 1
                        stat[de]["pen_yds"] += y
                        yl = max(yl - y, 1.0)
                        if a1 or y >= ytg:
                            down, ytg = 1, min(10.0, yl)
                            stat[off]["fd"] += 1
                        else:
                            ytg -= y
                        txt = f"defensive penalty +{int(y)}"
                    gsec -= dt
                    stat[off]["top"] += dt
                    if trace:
                        log.append((n_drive, qtr, gsec, T[off], pstate[0], pstate[1], pstate[2], "PEN", 0, txt))
                    continue
                # a real snap
                z = self.z[off]
                stat[off]["plays"] += 1
                dplays += 1
                is_pass = rnd() < _sig(self.L["p_pass"][s] + (z["pass_rz"] if yl <= 20 else z["pass"]))
                yards, kind, to, to_kind, td_def = 0.0, "run", False, None, False
                yg_, zn_ = ygroup(min(ytg, yl)), zone(yl)
                if is_pass:
                    if rnd() < _sig(self.L["p_sack"][s] + z["sack"]):
                        kind = "sack"
                        yards = float(self._pick(self.sack_p.get(zn_) or self.sack_p[max(self.sack_p)]))
                        stat[off]["sacks"] += 1
                        stat[de]["sacks"] += 0
                        stat[off]["syds"] += yards
                        if rnd() < P["p_fum_sack"]:
                            to, to_kind = True, "fum"
                    elif rnd() < _sig(self.L["p_scr"][s] + z["scr"]):
                        kind = "scramble"
                        arr = (self.scr_gl.get(int(yl)) if yl <= 10 else None) or self.scr_p.get((yg_, zn_), self.scr_any)
                        yards = float(yl) if rnd() < self._ptd("p_td_scr", down, ytg, yl, z["td_rz"] if yl <= 20 else z["td_open"]) else min(float(self._nontd(arr, yl)), yl - 1.0)
                        stat[off]["rush"] += 1
                        stat[off]["ryds"] += yards
                        if rnd() < P["p_fum_scr"]:
                            to, to_kind = True, "fum"
                    else:
                        stat[off]["att"] += 1
                        if rnd() < _sig(self.L["p_int"][s] + z["int"]):
                            kind = "int"
                            to, to_kind = True, "int"
                            stat[off]["ints"] += 1
                        elif rnd() < _sig(self.L["p_comp"][s] + z["comp"]):
                            kind = "comp"
                            arr = (self.comp_gl.get(int(yl)) if yl <= 10 else None) or self.comp_f.get((down, yg_, zn_)) or self.comp_c[(yg_, zn_)]
                            if rnd() < self._ptd("p_td_comp", down, ytg, yl, z["td_rz"] if yl <= 20 else z["td_open"]):
                                yards = float(yl)                       # touchdown pass
                            else:
                                yards = float(math.floor(max(self._nontd(arr, yl) + z["comp_yds"], -6.0) + rnd()))      # stochastic rounding: keeps sub-yard team effects
                                yards = min(yards, yl - 1.0)
                            stat[off]["comp"] += 1
                            stat[off]["pyds"] += yards
                            if yards >= 20:
                                stat[off]["expl"] += 1
                            if rnd() < P["p_fum_comp"]:
                                to, to_kind = True, "fum"
                        else:
                            kind = "inc"
                else:
                    kind = "run"
                    arr = (self.run_gl.get(int(yl)) if yl <= 10 else None) or self.run_f.get((down, yg_, zn_)) or self.run_c[(yg_, zn_)]
                    if rnd() < self._ptd("p_td_run", down, ytg, yl, z["td_rz"] if yl <= 20 else z["td_open"]):
                        yards = float(yl)                               # rushing touchdown
                    else:
                        yards = float(math.floor(self._nontd(arr, yl) + z["run_yds"] + rnd()))
                        yards = max(min(yards, yl - 1.0), -8.0)
                    stat[off]["rush"] += 1
                    stat[off]["ryds"] += yards
                    if rnd() < self.fum_run[s]:
                        to, to_kind = True, "fum"
                new_yl = yl - yards
                scored = None
                if kind in ("comp", "run", "scramble") and yards >= yl:
                    scored = "TD"
                elif new_yl >= 100.0 and not to:
                    scored = "SAFETY"
                # clock for this snap
                ck = {"comp": "comp", "inc": "inc", "int": "inc", "run": "run", "sack": "sack", "scramble": "scramble"}[kind]
                if scored == "TD":
                    dt = self._pick(self.ev_dt["td"])
                elif to:
                    dt = self._pick(self.ev_dt["turnover"])
                else:
                    dt = self._dt(ck, mode, tempo)
                    if ck == "inc":
                        kc_ = 3
                    elif ck == "sack":
                        kc_ = 2
                    else:
                        kc_ = 4 if rnd() < self.oob.get(ck, 0.0) else (0 if ck == "run" else (1 if ck == "comp" else 2))
                    pr_ = self.to_tab[kc_][0 if ot else ph_index(qtr, gsec - (1800.0 if half == 1 else 0.0))][sd_bin(sd)][min(tos[off], 3)][min(tos[de], 3)]
                    u_ = rnd()
                    who_ = off if (u_ < pr_[1] and tos[off] > 0) else (de if (pr_[1] <= u_ < pr_[1] + pr_[2] and tos[de] > 0) else None)
                    if who_ is not None:
                        tos[who_] -= 1
                        stat[who_]["tos"] += 1
                        if kc_ <= 2:                                     # only a running clock is saved by a timeout
                            dt = float(self._pick(self.dt_to[ck]))
                        if trace:
                            log.append((n_drive, qtr, gsec - dt, T[who_], down, ytg, yl, "TIMEOUT", 0, f"timeout {T[who_]} ({tos[who_]} left)"))
                stat[off]["top"] += dt
                gsec -= dt
                if trace:
                    desc = {"comp": f"pass complete for {int(yards)}", "inc": "pass incomplete", "int": "INTERCEPTED", "run": f"run for {int(yards)}", "sack": f"sack {int(yards)}", "scramble": f"QB scramble {int(yards)}"}[kind]
                    if to_kind == "fum":
                        desc += " FUMBLE LOST"
                    log.append((n_drive, qtr, gsec, T[off], down, ytg, yl, kind.upper(), int(yards), desc))
                if down == 3:
                    stat[off]["t3a"] += 1
                    if (not to) and kind in ("comp", "run", "scramble") and yards >= ytg:
                        stat[off]["t3c"] += 1
                if down == 4:
                    stat[off]["g4a"] += 1
                    if (not to) and kind in ("comp", "run", "scramble") and yards >= ytg:
                        stat[off]["g4c"] += 1
                dyds += max(yards, 0)
                if yl <= 20:
                    rz = True
                # outcomes
                if scored == "TD":
                    score[off] += 6
                    stat[off]["td"] += 1
                    if kind == "comp":
                        stat[off]["ptd"] += 1
                    xp_after(off)
                    nxt_poss, nxt_yl = kickoff(off)
                    dres = "TD"
                    break
                if scored == "SAFETY":
                    score[de] += 2
                    nxt_poss, nxt_yl = de, float(self._pick(self.ko_start))
                    dres = "SAFETY"
                    break
                if to:
                    if to_kind == "int":
                        td_def = rnd() < P["int_pick6"]
                        pool = self.int_start
                    else:
                        td_def = rnd() < P["fum_def_td"]
                        pool = self.fum_start
                    stat[off]["fum"] += 1 if to_kind == "fum" else 0
                    if td_def:
                        score[de] += 6
                        xp_after(de)
                        stat[de]["td"] += 1
                        nxt_poss, nxt_yl = kickoff(de)
                        dres = "DEF_TD"
                    else:
                        if to_kind == "int":
                            nxt_yl = float(self._pick(pool[min(int(yl // 10), 9)]))
                        else:      # fumble: recovered at the spot (data: opp start = 100 - spot - 2.3, sd 8, corr .95)
                            nxt_yl = float(min(max(round(100.0 - new_yl + self.rnd.gauss(-2.0, 7.5)), 1.0), 99.0))
                        nxt_poss = de
                        dres = "TURNOVER"
                    break
                # normal progression
                yl = new_yl
                if yards >= ytg:
                    stat[off]["fd"] += 1
                    down, ytg = 1, min(10.0, yl)
                else:
                    ytg -= yards
                    down += 1
                    if down > 4:
                        nxt_poss, nxt_yl = de, max(1.0, 100.0 - yl)
                        dres = "DOWNS"
                        gsec += dt
                        gsec -= self._pick(self.ev_dt["downs"])
                        break
            # --- drive over: bookkeeping ---
            if rz:
                stat[poss]["rz_trips"] += 1
                if dres == "TD":
                    stat[poss]["rz_td"] += 1
            drives.append({"n": n_drive, "team": T[poss], "start_yl": start_yl, "plays": dplays, "yds": dyds, "secs": dstart_gsec - gsec, "result": dres,
                           "score": (score[0], score[1]), "q_end": 5 if ot else (1 if gsec > 2700 else 2 if gsec > 1800 else 3 if gsec > 900 else 4)})
            if dres == "END":
                if not ot and score[0] == score[1]:
                    ot, gsec, ot_drives = True, 600.0, 0
                    tos[0] = tos[1] = 2
                    first = 0 if rnd() < 0.5 else 1
                    poss, yl = kickoff(1 - first)
                    ot_first = first
                    continue
                break
            if dres == "HALF":
                half, gsec = 2, 1800.0
                tos[0] = tos[1] = 3
                poss, yl = kickoff(1 - recv2)
                continue
            if ot:
                ot_drives += 1
                diff = score[ot_first] - score[1 - ot_first]
                # Regla vigente (2025+, confirmada en el juego BAL @ ATL: un TD en la 1a posesion NO termino el OT): cada equipo tiene al menos una posesion; solo termina antes si el 2o equipo queda
                # ATRAS por un punto de la defensa del 1o (diff < 0). Despues de las dos posesiones, muerte subita.
                if (ot_drives == 1 and diff < 0) or (ot_drives == 2 and diff != 0) or (ot_drives >= 3 and diff != 0):
                    break
            poss, yl = nxt_poss, nxt_yl
            # a drive that ends exactly as the clock expires in the first half / game is handled at the top of the next loop
            if (not ot) and half == 1 and gsec <= 1800:
                half, gsec = 2, 1800.0
                tos[0] = tos[1] = 3
                poss, yl = kickoff(1 - recv2)
            elif (not ot) and gsec <= 0:
                if score[0] == score[1]:
                    ot, gsec, ot_drives = True, 600.0, 0
                    tos[0] = tos[1] = 2
                    first = 0 if rnd() < 0.5 else 1
                    poss, yl = kickoff(1 - first)
                    ot_first = first
                    continue
                break
            elif ot and gsec <= 0:
                break
        return {"score": tuple(score), "stat": stat, "drives": drives, "log": log, "ot": ot}


# ═══ CLI ══════════════════════════════════════════════════════════════════════════════════════════
def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="drive-by-drive NFL simulator (no betting lines are ever read)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download-free: fit baselines/pools/effects from /tmp/kg/nflverse/pbp_*.csv.gz and save data/nfl_drive_sim_params.pkl")
    b.add_argument("--boot", type=int, default=24)
    g = sub.add_parser("game", help="simulate HOME vs AWAY")
    g.add_argument("home")
    g.add_argument("away")
    g.add_argument("--qb-home", default="x", help="nflverse gsis id of the home starting QB (unknown id = low-sample QB prior)")
    g.add_argument("--qb-away", default="y")
    g.add_argument("--n", type=int, default=10000)
    g.add_argument("--neutral", action="store_true")
    g.add_argument("--form", action="store_true", help="use the recent-form-weighted effects (2026 x3) instead of the standard ones")
    a = ap.parse_args()
    if a.cmd == "build":
        par = assemble_params(n_boot=a.boot)
        par["kappa_td"] = 1.08           # league-level TD-probability calibration (neutral sim vs 2025-26 actual: 22.7 vs 22.8 pts/team)
        # the raw per-stage ridge-fit "av" (lineup-availability) coefficients are noisy enough to come out wrong-signed for some
        # columns (seen 2026-12-20: losing 2 OL RAISED the offence's simulated points). structural_avail replaces them with the
        # one-mechanism model calibrated directly to the game-level, sign-guarded target (avail_game_level_targets), so the direction
        # is right by construction. This was already implemented but never called from build.
        res = structural_avail(par)
        par["avail_calibration"] = res
        save_params(par)
        print("saved", PARAMS_PATH, "| avail coef_units:", res["coef_units"])
        return
    par = load_params()
    effs = par.get("boots_form" if a.form else "boots") or [par["eff"]]
    per = max(a.n // len(effs), 1)
    H, A = [], []
    for b_, eff in enumerate(effs):
        g_ = GameSim(par, a.home, a.away, a.qb_home, a.qb_away, eff=eff, seed=b_, neutral=a.neutral)
        for _ in range(per):
            o = g_.play_game()
            H.append(o["score"][0])
            A.append(o["score"][1])
    H, A = np.array(H), np.array(A)
    print(f"{a.home} {H.mean():.1f} - {a.away} {A.mean():.1f} | P({a.home} wins) {np.mean((H > A) + 0.5 * (H == A)):.3f} | margin sd {np.std(H - A):.1f} | total {np.mean(H + A):.1f} | n={len(H)}")


# ═══ availability calibration: make the play-level lineup terms reproduce the game-level measured effect ═════════════
AV_PRIOR_SD = 0.03          # prior sd of the pass-EPA effect of ONE missing starter (EPA per dropback)
AV_SIGN = {"a_ol": -1, "a_wr": -1, "a_te": -1, "a_rb": -1, "d_dl": 1, "d_lb": 1, "d_cb": 1, "d_s": 1}     # expected sign on the offence's pass EPA
DROPBACKS_PG = 37.0


def avail_game_level_targets(years=(2023, 2024, 2025, 2026)) -> dict:
    """OLS with team-season fixed effects on 1,600+ team-games: pass EPA/dropback ~ lineup terms. Empirical-Bayes shrink; wrong-sign terms -> 0."""
    import statsmodels.api as sm
    sys.path.insert(0, str(Path(__file__).parent))
    L = pd.read_pickle(LINEUP_PATH) if LINEUP_PATH.exists() else None
    L = L[L.known == 1]
    rows = []
    for y in years:
        f = NFLV / f"pbp_{y}.csv.gz"
        d = pd.read_csv(f, low_memory=False)
        d = d[(d.season_type == "REG") & d.posteam.notna() & (d.qb_dropback == 1) & (d.qb_kneel == 0) & (d.qb_spike == 0)]
        a = d.groupby(["game_id", "posteam", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index()
        a["season"] = y
        rows.append(a)
    O = pd.concat(rows).rename(columns={"posteam": "team", "defteam": "opp"})
    M = O.merge(L, on=["game_id", "team", "opp", "season"], how="inner")
    Ld = L[["game_id", "team", "dl_lost", "lb_lost", "cb_lost", "s_lost"]].rename(columns={"team": "opp", "dl_lost": "o_dl", "lb_lost": "o_lb", "cb_lost": "o_cb", "s_lost": "o_s"})
    M = M.merge(Ld, on=["game_id", "opp"], how="inner")
    M = M.rename(columns={"ol_lost": "a_ol", "wr_lost": "a_wr", "te_lost": "a_te", "rb_lost": "a_rb", "o_dl": "d_dl", "o_lb": "d_lb", "o_cb": "d_cb", "o_s": "d_s"})
    FE = pd.get_dummies(M.assign(off_fe=M.team + M.season.astype(str), def_fe=M.opp + M.season.astype(str))[["off_fe", "def_fe"]]).astype(float)
    X = pd.concat([M[list(AV_COLS)].reset_index(drop=True), FE.reset_index(drop=True)], axis=1).astype(float)
    r = sm.WLS(M.epa.reset_index(drop=True), X, weights=M.n.reset_index(drop=True)).fit(cov_type="HC1")
    out = {}
    for c in AV_COLS:
        b, se = float(r.params[c]), float(r.bse[c])
        post = b * AV_PRIOR_SD ** 2 / (AV_PRIOR_SD ** 2 + se ** 2)
        if np.sign(post) != AV_SIGN[c]:
            post = 0.0                                   # wrong sign vs football logic and not significant enough to trust
        out[c] = {"beta_epa": b, "se": se, "t": b / se, "posterior_epa": post, "points_per_starter": post * DROPBACKS_PG}
    return out


def calibrate_avail(par: dict, n: int = 14000, seed: int = 3) -> dict:
    """scale[c] so that the simulator's offence points move by `points_per_starter` for one missing starter."""
    import copy
    tg = avail_game_level_targets()
    def neutral(eff):
        e0 = copy.deepcopy(eff)
        for st, e in e0.items():
            for k in ("off", "def"):
                e[k] = {t: 0.0 for t in e[k]}
            if "qb" in e:
                e["qb"] = {q: 0.0 for q in e["qb"]}
                e["qblow"] = 0.0
            e["home"] = 0.0
            e["env"] = {y: 0.0 for y in e["env"]}
        return e0
    base_eff = neutral(par["eff"])
    def home_pts(avail):
        p = dict(par)
        p["tempo"] = {t: 0.0 for t in par["tempo"]}
        g = GameSim(p, "DAL", "TB", "x", "y", eff=base_eff, seed=seed, neutral=True, avail=avail)
        return float(np.mean([g.play_game()["score"][0] for _ in range(n)]))
    b0 = home_pts(None)
    scale = {}
    for c in AV_COLS:
        side = {"home": {AV_SRC[c]: 1}} if c.startswith("a_") else {"away": {AV_SRC[c]: 1}}
        sim_eff = home_pts(side) - b0
        tgt = tg[c]["points_per_starter"]
        scale[c] = 0.0 if (abs(tgt) < 1e-9) else float(np.clip(tgt / sim_eff, 0.0, 4.0)) if sim_eff * tgt > 0 and abs(sim_eff) > 0.08 else 0.0
        tg[c]["sim_points_before"] = sim_eff
    return {"scale": scale, "targets": tg}


def apply_avail_scale(par: dict, scale: dict) -> None:
    for eff in [par["eff"]] + list(par.get("boots") or []):
        for e in eff.values():
            if "av" in e:
                e["av"] = {c: v * scale.get(c, 1.0) for c, v in e["av"].items()}


# ═══ structural lineup effect (replaces the noisy per-stage lineup coefficients) ═══════════════════════════════════
AV_DIR = {"comp": 0.04, "comp_yds": 0.30}       # one unit of "pass efficiency": +0.04 logit completion probability and +0.30 yd per completion


def structural_avail(par: dict, n: int = 24000, seed: int = 3, targets: dict | None = None) -> dict:
    """Every lineup term acts through ONE mechanism (the offence's completion probability and yards per completion), in the sign football logic and the
    game-level regression agree on; its size is set so the simulator moves the offence's points by the measured, shrunk amount (OL -0.7, opposing CB +1.6 ...)."""
    import copy
    tg = targets or avail_game_level_targets()

    def neutral(eff):
        e0 = copy.deepcopy(eff)
        for st, e in e0.items():
            for k in ("off", "def"):
                e[k] = {t: 0.0 for t in e[k]}
            if "qb" in e:
                e["qb"] = {q: 0.0 for q in e["qb"]}
                e["qblow"] = 0.0
            e["home"] = 0.0
            e["env"] = {y: 0.0 for y in e["env"]}
            e["av"] = {c: 0.0 for c in e["av"]}
        return e0
    base = neutral(par["eff"])
    unit = copy.deepcopy(base)
    for st, v in AV_DIR.items():
        unit[st]["av"]["a_ol"] = v                                   # one unit of direction on the home offence
    p = dict(par)
    p["tempo"] = {t: 0.0 for t in par["tempo"]}

    def pts(eff, avail):
        g = GameSim(p, "DAL", "TB", "x", "y", eff=eff, seed=seed, neutral=True, avail=avail)
        return float(np.mean([g.play_game()["score"][0] for _ in range(n)]))
    b0 = pts(base, None)
    per_unit = pts(unit, {"home": {"ol_lost": 1.0}}) - b0           # points gained by the offence per unit of "pass efficiency"
    coef = {}
    for c in AV_COLS:
        k = tg[c]["points_per_starter"] / per_unit if abs(per_unit) > 1e-6 else 0.0
        coef[c] = float(np.clip(k, -3.0, 3.0))
    for eff in [par["eff"]] + list(par.get("boots") or []):
        for st, e in eff.items():
            e["av"] = {c: 0.0 for c in AV_COLS}
        for st, v in AV_DIR.items():
            eff[st]["av"] = {c: coef[c] * v for c in AV_COLS}
    return {"per_unit_points": per_unit, "coef_units": coef, "targets": {c: tg[c]["points_per_starter"] for c in AV_COLS}}


if __name__ == "__main__":      # at the END of the module: everything above (avail calibration, structural_avail) exists before the CLI runs
    _cli()
