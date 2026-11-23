#!/usr/bin/env python3
"""
refresh_all.py — keeps every sport's data fresh on its own ("que nunca este atrasado").

Runs on a launchd schedule (com.cavemanlocks.refresh: every 6 h, and launchd catches up a missed run after the Mac wakes).
Each run asks data_freshness.py which sports are STALE / SEASON_BOUNDARY and refreshes ONLY those, so a run with fresh data costs seconds.
The NFL drive-sim inputs are checked separately because data_freshness does not see them:
  - nflverse play-by-play: re-downloaded when ESPN shows a newer finished week than the local file (also restores /tmp/kg/nflverse, which macOS wipes)
  - drive-sim params (data/nfl_drive_sim_params.pkl): rebuilt when the pbp has a week the params have not seen (backup kept as .bak_<date>)
Every step has a timeout; a failing step is logged and the run moves on. Report: data/refresh_report.json. Never places bets, never touches credentials.

  python3 scripts/refresh_all.py            # refresh what is stale
  python3 scripts/refresh_all.py --all      # force every in-season sport
  python3 scripts/refresh_all.py --dry      # print the plan only
"""
from __future__ import annotations
import argparse, datetime as dt, gzip, json, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "scripts"
PY = sys.executable
REPORT = ROOT / "data" / "refresh_report.json"
CACHE = Path.home() / ".cache" / "nflverse"
TMPNFL = Path("/tmp/kg/nflverse")
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz"
TODAY = dt.date.today()
SEASON_START = dt.date(TODAY.year if TODAY.month >= 8 else TODAY.year - 1, 8, 1)

# sport (as named by data_freshness) -> steps [(label, argv, timeout_s)]
STEPS = {
    "nfl": [("NFL historial ESPN", [PY, S / "fetch_cfb_history.py", "nfl", str(SEASON_START.year)], 1800),
            ("ratings NBA/NFL/WNBA (all_ratings)", [PY, S / "train_all_sports.py"], 3600)],
    "nba": [("NBA historial ESPN", [PY, S / "fetch_cfb_history.py", "nba", str(SEASON_START.year)], 1800),
            ("ratings NBA/NFL/WNBA (all_ratings)", [PY, S / "train_all_sports.py"], 3600)],
    "nfl_rosters": [("NFL rosters", [PY, S / "fetch_nfl_rosters.py"], 900)],
    "cfb": [("CFB board", [PY, S / "fetch_cfb_data.py"], 600), ("CFB ratings", [PY, S / "fetch_cfb_ratings.py"], 1200)],
    "soccer_club": [("clubes resultados ESPN", [PY, S / "fetch_club_results_espn.py", "--since", SEASON_START.isoformat()], 1800),
                    ("clubes refit", [PY, S / "fit_club_ratings.py"], 1200)],
    "soccer_intl": [("selecciones resultados", [PY, S / "fetch_international_results.py"], 900),
                    ("selecciones refit", [PY, S / "fit_soccer_ratings.py"], 900)],
    "tennis": [("tenis ratings", [PY, S / "fetch_tennis_ratings.py"], 900), ("tenis ranking historico", [PY, S / "fetch_tennis_rank_history.py"], 900),
               ("tenis superficie", [PY, S / "fetch_tennis_surface.py"], 900), ("tenis forma", [PY, S / "fetch_tennis_form.py"], 900),
               ("tenis saque", [PY, S / "fetch_tennis_serve_stats.py"], 900), ("tenis modelo v4", [PY, S / "tennis_model.py", "refresh"], 1800)],
    "mlb": [("MLB datos", [PY, S / "fetch_mlb_data.py"], 900)],
    "cricket": [("cricket rankings", [PY, S / "fetch_cricket_rankings.py"], 600)],
    "volleyball": [("voleibol rankings", [PY, S / "fetch_volleyball_rankings.py"], 600)],
    "lmb": [("LMB standings", [PY, S / "fetch_lmb_standings.py"], 600)],
}
ALIASES = {"tennis_form": "tennis", "tennis_serve": "tennis", "tennis_v4": "tennis", "wnba": "nba"}


def run(label, argv, timeout):
    t = time.time()
    try:
        r = subprocess.run([str(a) for a in argv], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        ok = r.returncode == 0
        tail = (r.stdout + r.stderr).strip()[-240:]
    except Exception as e:
        ok, tail = False, repr(e)[:240]
    out = {"paso": label, "ok": ok, "seg": round(time.time() - t, 1), "cola": tail}
    print(f"[{'OK' if ok else 'FALLO'}] {label} ({out['seg']}s)", flush=True)
    return out


def freshness():
    r = subprocess.run([PY, S / "data_freshness.py"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    return json.loads(r.stdout)["sports"]


def safe_freshness():
    """(sports, error). The audit failing (bad JSON in a data file, timeout) used to abort the whole run BEFORE the report was written: the job then looked 'alive' and
    stuck. Now it returns ({}, reason) and the run still does the NFL sim-input step and writes the report."""
    try:
        return freshness(), None
    except Exception as e:  # noqa: BLE001
        return {}, f"data_freshness fallo: {e!r}"[:300]


def should_refresh(info: dict, force: bool = False) -> bool:
    """Which sports to refresh. MISSING data (file not found) counts: it used to be ignored, so a deleted ratings file was never rebuilt without --all.
    A SEASON_BOUNDARY flagged in the pre-season window can never clear before the season starts (the data always predates a future start), so it is refreshed at most
    once every ~2 days there instead of every 6 h (train_all_sports alone is up to an hour)."""
    st = info.get("status")
    if st == "SEASON_BOUNDARY" and info.get("pre_season") and (info.get("age_days") or 0) < 2:
        return False
    return st in ("STALE", "SEASON_BOUNDARY", "MISSING") or (force and st != "OFFSEASON")


def _download(url: str, dest: Path, timeout: int = 180):
    """Stream url -> dest with a socket timeout. urllib.request.urlretrieve has NO timeout: one stalled connection froze the job forever holding the flock, so every later
    6-hourly run printed 'otra corrida en curso' and exited."""
    with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


# ───────────── NFL drive-sim inputs (nflverse) ─────────────
def _pbp_max_week(path: Path):
    import pandas as pd
    d = pd.read_csv(path, usecols=["week", "game_date"], low_memory=False, compression="gzip")
    return int(d.week.max()), str(d.game_date.max())


def _espn_last_final_week():
    """Highest NFL regular-season week with at least one final game this season (ESPN, free)."""
    try:
        d = json.load(urllib.request.urlopen("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard", timeout=20))
        wk = int(d.get("week", {}).get("number", 0)); done = any(e["status"]["type"]["state"] == "post" for e in d.get("events", []))
        return wk if done else wk - 1
    except Exception:
        return None


def nfl_sim_inputs(force: bool, dry: bool):
    steps = []
    TMPNFL.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    for f in CACHE.glob("pbp_*.csv.gz"):                         # /tmp is volatile on macOS: restore every run
        if not (TMPNFL / f.name).exists():
            shutil.copy2(f, TMPNFL / f.name)
    y = SEASON_START.year
    cur = CACHE / f"pbp_{y}.csv.gz"
    corrupt = False
    try:
        have = _pbp_max_week(cur)[0] if cur.exists() else 0
    except Exception as e:  # noqa: BLE001 — a truncated/corrupt local file must trigger a re-download, not crash every run
        have, corrupt = 0, True
        print(f"pbp local ilegible ({e!r:.80}): se vuelve a descargar", flush=True)
    espn = _espn_last_final_week()
    stale_pbp = force or corrupt or not cur.exists() or (espn is not None and espn > have)
    if stale_pbp and not dry:
        t = time.time(); tmp = CACHE / f"pbp_{y}.new.csv.gz"
        try:
            _download(PBP_URL.format(y=y), tmp)
            with gzip.open(tmp) as g: g.read(1000)                 # sanity: real gzip
            new_wk, new_date = _pbp_max_week(tmp)                  # reads the WHOLE file: a truncated download raises here and never replaces the good copy
            if new_wk >= have or corrupt:
                tmp.replace(cur); shutil.copy2(cur, TMPNFL / cur.name)
            steps.append({"paso": f"nflverse pbp {y}", "ok": True, "seg": round(time.time() - t, 1), "cola": f"semana {have} -> {new_wk} (hasta {new_date}); ESPN final {espn}"})
            have = max(have, new_wk)
        except Exception as e:
            steps.append({"paso": f"nflverse pbp {y}", "ok": False, "seg": round(time.time() - t, 1), "cola": repr(e)[:200]})
        print(f"[{'OK' if steps[-1]['ok'] else 'FALLO'}] {steps[-1]['paso']}: {steps[-1]['cola']}", flush=True)
    elif dry:
        print(f"plan: nflverse pbp {y} local semana {have}, ESPN final {espn} -> {'descargar' if stale_pbp else 'al dia'}")
    # params: rebuild when the pbp holds a week the params were not built with
    stamp = ROOT / "data" / "nfl_drive_sim_params.week.json"
    try:
        built = json.loads(stamp.read_text()).get("week", 0) if stamp.exists() else 0
    except (OSError, ValueError):
        built = 0                                                   # unreadable stamp -> rebuild
    if (force or have > built) and have:
        if dry:
            print(f"plan: params NFL construidos con semana {built}, pbp tiene {have} -> reconstruir"); return steps
        live = ROOT / "data" / "nfl_drive_sim_params.pkl"
        if live.exists():
            shutil.copy2(live, live.with_name(f"{live.name}.bak_{TODAY:%Y%m%d}"))
        r = run(f"params simulador NFL (semana {have})", [PY, S / "nfl_drive_sim.py", "build"], 2400)
        steps.append(r)
        if r["ok"]:
            stamp.write_text(json.dumps({"week": have, "season": y, "built": dt.datetime.now().isoformat(timespec="seconds")}))
    return steps


def main():
    import fcntl
    lock = open(ROOT / "data" / ".refresh_all.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)          # one run at a time (launchd can fire while a long run is still going)
    except OSError:
        print("otra corrida en curso: salgo", flush=True); return
    ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    t0 = time.time(); print(f"== refresh_all {dt.datetime.now():%Y-%m-%d %H:%M}", flush=True)
    before, ferr = safe_freshness()
    if ferr: print(ferr, flush=True)
    todo = []
    for sp, info in before.items():
        if should_refresh(info, a.all):
            key = ALIASES.get(sp, sp)
            if key in STEPS and key not in todo: todo.append(key)
    print("a refrescar:", todo or "nada (todo al dia)", flush=True)
    steps, done_labels = [], set()
    if "nfl" in todo or "nfl_rosters" in todo or True:            # NFL sim inputs have their own staleness test (cheap when fresh)
        steps += nfl_sim_inputs(a.all, a.dry)
    for sp in todo:
        for label, argv, to in STEPS[sp]:
            if label in done_labels: continue                     # e.g. all_ratings shared by NFL and NBA
            done_labels.add(label)
            if a.dry: print("plan:", label); continue
            steps.append(run(label, argv, to))
    after, aerr = (safe_freshness() if not a.dry else (before, None))
    rep = {"ran_at": dt.datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t0), "refreshed": todo, "steps": steps,
           "still_stale": sorted(k for k, v in after.items() if v["status"] in ("STALE", "SEASON_BOUNDARY", "MISSING")),
           "status_after": {k: v["status"] for k, v in after.items()}}
    if ferr or aerr: rep["freshness_error"] = ferr or aerr
    if not a.dry:
        REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print("sigue atrasado:", rep["still_stale"] or "nada", f"| {rep['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
