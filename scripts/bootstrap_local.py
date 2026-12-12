#!/usr/bin/env python3
"""bootstrap_local.py - leaves a fresh machine ready to run the engine (docs/RECUPERACION.md, docs/MAQUINA.md).

  python3 scripts/bootstrap_local.py check            # what is present / missing, machine specs, no changes
  python3 scripts/bootstrap_local.py run              # install deps + rebuild every missing generated file (idempotent)
  python3 scripts/bootstrap_local.py run --tests      # ... and then the full test suite

Everything it rebuilds is public or derived (nflverse, ESPN, own models). Never calls Odds API / BallDontLie, never needs keys.
Run it after every fresh clone; commit nothing it produces (the files are gitignored) - the code stays backed up through the PR.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "scripts"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz"
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
PLAYERS_URL = "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"
FIRST_PBP_YEAR = 2015


def nfl_season(today: dt.date) -> int:
    return today.year if today.month >= 8 else today.year - 1


def expected_files(home: Path, repo: Path, today: dt.date) -> dict[str, Path]:
    cache = home / ".cache" / "nflverse"
    files = {"nflverse/games.csv": cache / "games.csv", "nflverse/players.csv": cache / "players.csv"}
    for y in range(FIRST_PBP_YEAR, nfl_season(today) + 1):
        files[f"nflverse/pbp_{y}.csv.gz"] = cache / f"pbp_{y}.csv.gz"
    for rel in ("nfl_drive_sim_params.pkl", "nfl_player_logs.parquet", "nba_live_history.jsonl",
                "soccer/goal_events.jsonl", "soccer/club_results.csv", "soccer/domestic_odds.csv"):
        files[f"data/{rel}"] = repo / "data" / rel
    return files


def missing_files(expected: dict[str, Path]) -> list[str]:
    return [k for k, p in expected.items() if not p.exists() or p.stat().st_size == 0]


def _download(url: str, dest: Path, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return
        except Exception as e:  # network errors: back off and retry, then fail loudly
            if i == tries - 1:
                raise RuntimeError(f"download failed {url}: {e}") from e
            time.sleep(2 ** i)


def _sh(argv: list, timeout: int) -> int:
    print("  $", " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], cwd=ROOT, timeout=timeout).returncode


def specs() -> str:
    cpu = os.cpu_count()
    mem = next((int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal")), 0) if Path("/proc/meminfo").exists() else 0
    free = shutil.disk_usage(ROOT).free // 2**30
    return f"python {sys.version.split()[0]} | {cpu} cpu | {mem} MB ram | {free} GB disk free | gpu: {'yes' if shutil.which('nvidia-smi') else 'no'}"


def run_all(today: dt.date, tests: bool) -> int:
    home = Path.home()
    exp = expected_files(home, ROOT, today)
    print("machine:", specs())
    _sh([sys.executable, "-m", "pip", "install", "-q", "-r", ROOT / "requirements.txt"], 1800)
    for k in missing_files(exp):
        if k == "nflverse/games.csv":
            _download(GAMES_URL, exp[k])
        elif k == "nflverse/players.csv":
            _download(PLAYERS_URL, exp[k])
        elif k.startswith("nflverse/pbp_"):
            _download(PBP_URL.format(y=k.split("_")[1].split(".")[0]), exp[k])
    kg = Path("/tmp/kg/nflverse")   # nfl_drive_sim.py build still reads this path
    if not kg.exists():
        kg.parent.mkdir(parents=True, exist_ok=True)
        kg.symlink_to(home / ".cache" / "nflverse")
    miss = missing_files(exp)
    if "data/nfl_drive_sim_params.pkl" in miss:
        _sh([sys.executable, S / "nfl_drive_sim.py", "build"], 3600)
    if "data/nfl_player_logs.parquet" in miss:
        _sh([sys.executable, S / "build_nfl_player_logs.py"], 3600)
    if "data/nba_live_history.jsonl" in miss:
        _sh([sys.executable, S / "fetch_nba_live_history.py"], 3600)
    if "data/soccer/goal_events.jsonl" in miss:
        _sh([sys.executable, S / "fetch_goal_events.py"], 3600)
    miss = missing_files(exp)
    print("still missing:", miss or "nothing")
    if tests:
        return _sh([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], 1800)
    return 1 if miss else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "run"))
    ap.add_argument("--tests", action="store_true")
    a = ap.parse_args()
    today = dt.date.today()
    if a.cmd == "check":
        print("machine:", specs())
        miss = missing_files(expected_files(Path.home(), ROOT, today))
        print("missing:", miss or "nothing")
        return 1 if miss else 0
    return run_all(today, a.tests)


if __name__ == "__main__":
    sys.exit(main())
