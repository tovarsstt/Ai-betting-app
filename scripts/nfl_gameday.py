#!/usr/bin/env python3
"""nfl_gameday.py — one entry point for NFL game day (replaces the pile of scratch scripts used on 2026-11-08).

  python3 scripts/nfl_gameday.py health                                   data/model freshness + what to restore
  python3 scripts/nfl_gameday.py inactives [YYYYMMDD]                     write data/inactives_YYYYMMDD.json from ESPN (Out/Doubtful/IR per game)
  python3 scripts/nfl_gameday.py live AWAY@HOME[,AWAY@HOME] [-n 40000]    re-sim the REST of a game from the real ESPN state: lineup layer + in-game injuries
  python3 scripts/nfl_gameday.py board AWAY@HOME --sim FILE.npy --stake data/stake_lines_*.json   price every Stake market: sim / market / 30-70 anchored, EV at the Stake price

The sim engine (nfl_sim_service, nfl_slate_box, nfl_live, lineup_espn) lives in this same scripts/ directory.
What is new vs the pregame slate run: the sim sees OL/DL/CB/RB/TE starters that are out (ESPN depth chart, lineup_espn.py) and anyone hurt DURING the game (drive plays
'X was injured during the play'). The measured effect of each lost starter is small (lineup_espn.py docstring) - the layer closes a blind spot, it is not an edge.
388-game walk-forward (wf_2024|2025.jsonl): the market is the better center (sim adds ~0 once the close is in), so `board` always shows the anchored column next to
the pure sim and ranks by anchored EV.
"""
import os, sys, re, json, time, argparse, zlib
from pathlib import Path
for _k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "data"
BASE = ROOT                                                  # engine + data live in the same repo/branch now
sys.path.insert(0, str(BASE / "scripts"))
import numpy as np

SB = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
W_SIM = 0.0                                                  # walk-forward 2024-26 (388 + 967 games, scripts/predictor_audit.py): ANY weight on the sim center hurts vs the close (Brier alt-lines 1.668 market vs 1.705 at 30%); p_anch = market-calibrated P. p_sim is still printed first
ABBR = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX"}
PLAYTEXT = {"ARZ": "ARI", "HST": "HOU", "BLT": "BAL", "CLV": "CLE", "JAC": "JAX", "LAR": "LA", "WSH": "WAS"}   # abbreviations ESPN uses inside play text


def dpath(name):
    p = OUT / name
    return p if p.exists() else BASE / "data" / name


def _g(u):
    import urllib.request
    return json.load(urllib.request.urlopen(urllib.request.Request(u), timeout=25))


def _sg(x): return 1 / (1 + np.exp(-x))
def _lg(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def scoreboard(date=None):
    d = _g(f"{SB}/scoreboard" + (f"?dates={date}" if date else ""))
    out = {}
    for e in d["events"]:
        c = e["competitions"][0]
        a = next(x for x in c["competitors"] if x["homeAway"] == "away"); h = next(x for x in c["competitors"] if x["homeAway"] == "home")
        ab = lambda x: ABBR.get(x["team"]["abbreviation"], x["team"]["abbreviation"])
        out[f"{ab(a)}@{ab(h)}"] = {"id": e["id"], "state": e["status"]["type"]["state"], "detail": e["status"]["type"]["shortDetail"], "home": ab(h), "away": ab(a),
                                   "hs": int(h["score"] or 0), "as": int(a["score"] or 0), "home_id": h["team"]["id"], "away_id": a["team"]["id"], "date": e["date"],
                                   "neutral": bool(c.get("neutralSite"))}
    return out


# ─────────────────────────────── health
def health():
    import pandas as pd
    print("== data / model health", time.strftime("%Y-%m-%d %H:%M"))
    pbp = Path("/tmp/kg/nflverse/pbp_2026.csv.gz")
    if pbp.exists():
        d = pd.read_csv(pbp, usecols=["game_date", "week"], low_memory=False)
        print(f"pbp_2026: through {d.game_date.max()} (week {int(d.week.max())})")
        try:
            fin = [k for k, v in scoreboard().items() if v["state"] == "post"]
            print(f"  ESPN board has {len(fin)} finals today; nflverse publishes the next morning, so props/params built from pbp are ~1 week old on game day")
        except Exception as e:
            print("  ESPN board unreachable:", repr(e)[:60])
    else:
        print("pbp_2026: MISSING (/tmp is volatile) -> restore from the nflverse-data 'pbp' release (needs the user's OK to download)")
    print("nflverse depth/injury files:", "present" if Path("/tmp/kg/nflverse/avail").exists() else "MISSING -> lineup_for falls back to the ESPN depth-chart layer (lineup_espn.py)")
    for f in ("data/nfl_drive_sim_params.pkl", "data/sim_calibration.json", "data/nfl_box_calib_2026_team.csv"):
        p = BASE / f
        print(f"{f}:", f"{(time.time() - p.stat().st_mtime) / 86400:.1f} days old" if p.exists() else "MISSING")
    wf = dpath("wf_2026_live.jsonl")
    print("2026 sim-vs-market ledger:", f"{sum(1 for _ in open(wf))} games" if wf.exists() else "empty")


# ─────────────────────────────── inactives
def inactives(date):
    OUT.mkdir(exist_ok=True); path = OUT / f"inactives_{date}.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    for k, v in scoreboard(date).items():
        d = _g(f"{SB}/summary?event={v['id']}")
        names = [i["athlete"]["displayName"] for t in d.get("injuries", []) for i in t["injuries"] if i["status"] in ("Out", "Doubtful", "Injured Reserve")]
        if names: cur[k] = sorted(set(cur.get(k, [])) | set(names))
    path.write_text(json.dumps(cur, indent=1)); print("wrote", path, {k: len(v) for k, v in cur.items()})


# ─────────────────────────────── in-game injuries
_INJ = re.compile(r"\b([A-Z]{2,3})-([A-Z]\.[A-Za-z'\-]+(?: (?:Jr|Sr|II|III|IV)\.?)?) was injured")
_RET = re.compile(r"Injury Update: ([A-Z]{2,3})-([A-Z]\.[A-Za-z'\-]+(?: (?:Jr|Sr|II|III|IV)\.?)?) has returned to the game")
_OUT = re.compile(r"Injury Update: ([A-Z]{2,3})-([A-Z]\.[A-Za-z'\-]+(?: (?:Jr|Sr|II|III|IV)\.?)?) (?:is|has been) (?:ruled out|out for the (?:rest|remainder) of the game)|([A-Z]{2,3})-([A-Z]\.[A-Za-z'\-]+) will not return")


def ingame_players_out(plays):
    """Players currently out of THIS game, from the play texts in order. ESPN writes '... was injured during the play' and later
    '** Injury Update: X has returned to the game' (7 of 15 injuries in games 401873071/72/76 came back): only those still out count, a second injury re-opens it."""
    out = {}
    for t in plays:
        for m in _RET.finditer(t): out.pop((m.group(1), m.group(2)), None)
        for m in _INJ.finditer(t): out[(m.group(1), m.group(2))] = True
        for m in _OUT.finditer(t):
            k = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4)); out[k] = True
    return sorted(out)


def ingame_injuries(event_id):
    """[(team_abbr_in_play_text, 'R.Lopez')] for players hurt during THIS game and not back yet (ESPN drive play text)."""
    d = _g(f"{SB}/summary?event={event_id}"); texts = []
    for key in ("previous", "current"):
        dr = d.get("drives", {}).get(key)
        for x in ([dr] if isinstance(dr, dict) else dr or []):
            texts += [p.get("text", "") for p in x.get("plays", [])]
    return ingame_players_out(texts)


def _resolve(short, names):
    """'R.Lopez' -> full name from a roster list (first initial + last name); None if ambiguous."""
    fi, last = short.split(".", 1)
    last = re.sub(r"\s+(Jr|Sr|II|III|IV)\.?$", "", last).lower()
    hits = [n for n in names if n.split()[0][:1].upper() == fi and last in n.lower()]
    return hits[0] if len(hits) == 1 else None


# ─────────────────────────────── live
def _seed(game, b):
    """per-game, per-bootstrap seed: the old fixed 8881000+b gave every game the SAME random stream (common random numbers across games). Stable across refreshes of the same game."""
    return 8881000 + (zlib.crc32(game.encode()) % 100000) * 100 + b


def _work(a):
    import nfl_slate_box as sb
    home, away, qh, qa, avail, start, b, per, neutral = a[:9]
    seed = a[9] if len(a) > 9 else 8881 * 1000 + b
    g = sb._nds.GameSim(sb._par, home, away, qh, qa, eff=sb._par["boots"][b], seed=seed, neutral=neutral, avail=avail)
    out = np.zeros((per, 3 + 2 * len(sb.KEYS)), dtype=np.float32)
    for i in range(per):
        o = g.play_game(start=start); row = [o["score"][0], o["score"][1], o["ot"]]
        for s in (0, 1): row += [o["stat"][s].get(k, 0) for k in sb.KEYS]
        out[i] = row
    return b, out


def p_home_win(res):
    """P(home wins) with a tie (regular-season OT can end level) counted half, as everywhere else in the pipeline."""
    d = res[:, 0] - res[:, 1]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def ot_context(event_id, home_id, away_id, poss):
    """Overtime bookkeeping the scoreboard does not carry: who opened the OT and how many OT drives are already complete (from the ESPN drive list)."""
    d = _g(f"{SB}/summary?event={event_id}"); prev = d.get("drives", {}).get("previous") or []
    ot_dr = [x for x in prev if x.get("plays") and (x["plays"][0].get("period") or {}).get("number", 0) >= 5]
    if not ot_dr: return {"ot_first": poss, "ot_drives": 0}
    tid = str((ot_dr[0].get("team") or {}).get("id"))
    return {"ot_first": 0 if tid == str(home_id) else 1 if tid == str(away_id) else poss, "ot_drives": len(ot_dr)}


def _dayfile(prefix, ext="json"):
    """today's data file, else yesterday's (a late game that crosses midnight must still find its inactives)."""
    for days in (0, 1):
        f = dpath(f"{prefix}_{time.strftime('%Y%m%d', time.localtime(time.time() - 86400 * days))}.{ext}")
        if f.exists(): return f
    return None


def live(games, n=40000, elo=False, procs=None, outdir=None):
    import multiprocessing as mp
    import nfl_slate_box as sb, nfl_live as NL, nfl_sim_service as ns, lineup_espn as le
    S = NL.states(); board_ = scoreboard(); nb = len(sb._par["boots"]); per = -(-n // nb)
    ip = _dayfile("inactives"); INACT = json.loads(ip.read_text()) if ip else {}
    SIM = Path(outdir) if outdir else OUT / "sim_runs"; SIM.mkdir(parents=True, exist_ok=True); SHOW = str(SIM) if outdir else "data/sim_runs"
    for gm in games:
        if gm not in board_:
            print(gm, "is not on today's ESPN scoreboard; keys are", ", ".join(board_)); continue
        away, home = gm.split("@"); b = board_[gm]
        if b["state"] != "in":
            print(gm, "not in progress:", b["detail"], f"(score {b['as']}-{b['hs']})"); continue
        if (home, away) not in S:
            print(gm, "missing from nfl_live.states() (team-code mismatch):", sorted(S)); continue
        st = S[(home, away)]; start = NL.sim_start(st)
        if st.get("ot") and st["poss"] is not None:
            start.update(ot_context(b["id"], b["home_id"], b["away_id"], st["poss"]))
        ctx = ns.espn_context(home, away); inj = list(ctx.get("injuries") or [])
        for nm in INACT.get(gm, []):
            inj.append({"team": None, "player": nm, "status": "Out"})
        rosters = {t: [a["fullName"] for grp in _g(f"{SB}/teams/{tid}/roster")["athletes"] for a in grp["items"]] for t, tid in ((home, b["home_id"]), (away, b["away_id"]))}
        for it in inj:                                                  # attach the team to inactives that only have a name
            if it["team"] is None: it["team"] = next((t for t in (home, away) if it["player"] in rosters[t]), None)
        extra = {}
        for ab, short in ingame_injuries(b["id"]):
            tm = PLAYTEXT.get(ab, ab); tm = tm if tm in (home, away) else None
            full = _resolve(short, rosters[tm]) if tm else None
            if full: extra.setdefault(tm, []).append(full)
        av, detail = le.avail_from_espn(home, away, inj, extra)
        dq = ctx.get("depth_qbs") or {}
        for tm, names in extra.items():                                 # a QB hurt in this game: the backup finishes it
            qbs = {d.get("name") for d in dq.get(tm) or []}
            inj += [{"team": tm, "player": nm, "pos": "QB", "status": "Out"} for nm in names if nm in qbs]
        qh = ns.choose_qb(sb._par, home, None, (ctx.get("depth_qbs") or {}).get(home), inj); qa = ns.choose_qb(sb._par, away, None, (ctx.get("depth_qbs") or {}).get(away), inj)
        print(gm, "QBs", qa.get("name"), "@", qh.get("name"), "| neutral" if b.get("neutral") else "")
        print(gm, "STATE", st["score"], st["detail"], "| lineup", {k: {a: v for a, v in d_.items() if v} for k, d_ in av.items()}, "| hurt in game:", extra or "none")
        jobs = [(home, away, qh["id"], qa["id"], av, start, k, per, b.get("neutral", False), _seed(gm, k)) for k in range(nb)]
        npre = -(-4000 // nb) if elo else 0                               # pregame margin of THIS sim (same lineup/QBs) = what the Elo blend must correct, kept free of the situation
        jobs_pre = [(home, away, qh["id"], qa["id"], av, None, k, npre, b.get("neutral", False), _seed(gm + "|pre", k)) for k in range(nb)] if elo else []
        with mp.get_context("fork").Pool(procs or min(12, os.cpu_count() or 4)) as p:
            r = sorted(p.map(_work, jobs), key=lambda x: x[0])
            rp = sorted(p.map(_work, jobs_pre), key=lambda x: x[0]) if elo else []
        res = np.concatenate([x[1] for x in r]).astype(np.float64); np.save(SIM / f"live_{away}@{home}.npy", res)
        print(f"  {home} win {p_home_win(res)*100:.1f}%  mean {home} {res[:,0].mean():.1f} / {away} {res[:,1].mean():.1f}  (n={len(res)}; saved {SHOW}/live_{away}@{home}.npy)")
        if elo:
            import live_elo as LE
            pre = np.concatenate([x[1] for x in rp]).astype(np.float64)
            sim_pre = float((pre[:, 0] - pre[:, 1]).mean())
            Y, info = LE.live_tilt(res, home, away, st["score"][0] - st["score"][1], st["gsec"], neutral=b.get("neutral", False), sim_pre=sim_pre)
            print("  Elo layer:", info)
            if info.get("active"):
                np.save(SIM / f"live_{away}@{home}_elo.npy", Y)
                print(f"  {home} win {p_home_win(Y)*100:.1f}% WITH the Elo layer (bare sim above; saved {SHOW}/live_{away}@{home}_elo.npy)  mean {home} {Y[:,0].mean():.1f} / {away} {Y[:,1].mean():.1f}")


# ─────────────────────────────── board (price the Stake markets)
def _dv(a, b): pa, pb = 1 / a, 1 / b; return pa / (pa + pb)


def cond(win, lose):
    """P(bet wins | no push): a bet whose line equals the final number (spread 3, total 47, team total 20) is refunded, so its win probability is conditioned on not pushing.
    Before, EV_sim = P(win)*price - 1 booked every push as a loss and understated integer lines (3 and 7 are ~9% / ~6% of NFL margins). No push -> plain P(win)."""
    pw, pl = float(np.mean(win)), float(np.mean(lose))
    return pw / (pw + pl) if pw + pl > 0 else 0.5


def canon_spread(st):
    """{away_handicap: (home_price, away_price)} with the AWAY handicap signed (away +h covers when away_margin + h > 0). The two stake-json conventions in data/ disagree:
      nfl_gameday docstring / BUF@MIN file: key l = away gives l  (away -l)           -> handicap -l
      nfl_game_report / WAS@NYG file:       key = away handicap, signed (format note)  -> handicap +key
    Resolved by (1) st['spread_convention'] in ('away_minus','away_handicap'), (2) a 'format' note naming the AWAY handicap, (3) a negative key (only the signed form has them),
    (4) the prices themselves: at the largest |key| the de-vigged P(away covers) is BELOW the de-vigged ML P(away wins) when the away side GIVES points and above it when it GETS them.
    If nothing decides, the gameday docstring convention (away -l) is used and a warning printed."""
    sp = st.get("spread") or {}
    if not sp: return {}
    conv = st.get("spread_convention")
    if conv is None and "away handicap" in str(st.get("format", "")).lower(): conv = "away_handicap"
    if conv is None and any(float(k) < 0 for k in sp): conv = "away_handicap"
    if conv is None and st.get("ml"):
        k = max(sp, key=lambda x: abs(float(x))); hp, ap = sp[k]; pc, pml = _dv(hp, ap), _dv(st["ml"]["home"], st["ml"]["away"])
        pcov_away, pml_away = 1 - pc, 1 - pml
        if abs(pcov_away - pml_away) > 0.03: conv = "away_minus" if pcov_away < pml_away else "away_handicap"
    if conv is None:
        print("WARNING: spread sign convention undecidable from the file; assuming key = points the AWAY team gives (away -key). Add \"spread_convention\" to the json.")
        conv = "away_minus"
    return {(-float(k) if conv == "away_minus" else float(k)): (v[0], v[1]) for k, v in sp.items()}


def board(sim_path, stake_path):
    """stake json: {"home":"MIN","away":"BUF","ml":{"home":2.41,"away":1.54},"spread":{"3.5":[home_plus_price, away_minus_price],...},
                   "total":{"44.5":[over,under],...},"team_total":{"home":{"20.5":[over,under]},"away":{"23.5":[over,under]}}}
    (the spread key may instead be the signed AWAY handicap: see canon_spread)"""
    X = np.load(sim_path); st = json.loads(Path(stake_path).read_text())
    hp, ap = X[:, 0], X[:, 1]; m = ap - hp; T = ap + hp
    rows = []
    def add(name, price, p_sim, pair):
        pm = _dv(price, pair); pa = float(_sg(W_SIM * _lg(p_sim) + (1 - W_SIM) * _lg(pm)))
        rows.append((name, price, float(p_sim), pm, pa, pa * price - 1, p_sim * price - 1))
    if "ml" in st:
        pw = float(((m > 0) + .5 * (m == 0)).mean())
        add(f"{st['away']} ML", st["ml"]["away"], pw, st["ml"]["home"]); add(f"{st['home']} ML", st["ml"]["home"], 1 - pw, st["ml"]["away"])
    for h, (hpl, apl) in canon_spread(st).items():                   # h = away handicap; m = away - home margin
        add(f"{st['away']} {h:+g}", apl, cond(m + h > 0, m + h < 0), hpl); add(f"{st['home']} {-h:+g}", hpl, cond(m + h < 0, m + h > 0), apl)
    for ln, (ov, un) in st.get("total", {}).items():
        l = float(ln); add(f"Over {l}", ov, cond(T > l, T < l), un); add(f"Under {l}", un, cond(T < l, T > l), ov)
    for side, key, arr in (("home", st["home"], hp), ("away", st["away"], ap)):
        for ln, (ov, un) in st.get("team_total", {}).get(side, {}).items():
            l = float(ln); add(f"{key} over {l}", ov, cond(arr > l, arr < l), un); add(f"{key} under {l}", un, cond(arr < l, arr > l), ov)
    rows.sort(key=lambda r: -r[5])
    print(f"{st['away']} @ {st['home']} | sim n={len(X)}  total mean {T.mean():.1f}  margin({st['away']}) {m.mean():+.1f} | sim weight in the anchor {W_SIM}")
    print(f"{'bet':14s} price | p_sim  p_mkt  p_anch | EV_anch  EV_sim")
    for r in rows: print(f"{r[0]:14s} {r[1]:.2f} | {r[2]*100:5.1f}  {r[3]*100:5.1f}  {r[4]*100:5.1f} | {r[5]*100:+6.1f}%  {r[6]*100:+6.1f}%")
    best = rows[0]
    print(f"\nbest anchored EV: {best[0]} @ {best[1]:.2f} = {best[5]*100:+.1f}%" + ("  -> no value after the vig: pass, or a tiny conviction stake" if best[5] < 0.02 else ""))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    p = sub.add_parser("inactives"); p.add_argument("date", nargs="?", default=time.strftime("%Y%m%d"))
    p = sub.add_parser("live"); p.add_argument("games"); p.add_argument("-n", type=int, default=40000)
    p.add_argument("--procs", type=int, default=None, help="worker processes (default min(12, cpus))"); p.add_argument("--outdir", default=None, help="where to save the .npy (default data/sim_runs)")
    p.add_argument("--elo", action="store_true", help="also apply the pregame Elo/sim margin blend to the live sim (live_elo.py), saved next to the bare sim")
    p = sub.add_parser("board"); p.add_argument("game"); p.add_argument("--sim", required=True); p.add_argument("--stake", required=True)
    a = ap.parse_args()
    if a.cmd == "health": health()
    elif a.cmd == "inactives": inactives(a.date)
    elif a.cmd == "live": live(a.games.split(","), a.n, a.elo, a.procs, a.outdir)
    elif a.cmd == "board": board(a.sim, a.stake)


if __name__ == "__main__":
    main()
