"""Regression tests for the 2026-11-22 audit of nfl_drive_sim / nfl_sim_service / nfl_availability / lineup_espn / nfl_roster / nfl_weather.
Offline: no network, no paid API. Tests that need the fitted params pickle skip when it is absent."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_drive_sim as nds  # noqa: E402
import nfl_sim_service as ns  # noqa: E402
import nfl_availability as av  # noqa: E402
import nfl_roster as rost  # noqa: E402
import nfl_weather as wx  # noqa: E402

needs_params = pytest.mark.skipif(not nds.PARAMS_PATH.exists(), reason="nfl_drive_sim_params.pkl not built")


# ── live start: the real timeouts must survive (they were overwritten by the "spent before the final phase" draw) ──────────
@needs_params
def test_live_start_keeps_real_timeouts_second_half():
    par = nds.load_params()
    g = nds.GameSim(par, "SF", "MIN", "x", "y", eff=par["boots"][0], seed=3)
    used = [0, 0]
    for _ in range(80):                                  # Q4 < 5:00, both teams really have 0 timeouts
        o = g.play_game(start={"score": (10, 7), "gsec": 200.0, "poss": 0, "yl": 50.0, "down": 1, "ytg": 10, "timeouts": (0, 0)})
        for s in (0, 1):
            used[s] += 0 if o["ot"] else o["stat"][s]["tos"]          # (OT grants 2 each: legitimate)
    assert used == [0, 0]


@needs_params
def test_live_start_keeps_real_timeouts_first_half_window():
    par = nds.load_params()
    g = nds.GameSim(par, "SF", "MIN", "x", "y", eff=par["boots"][0], seed=4)
    n_to = 0
    for _ in range(250):                                 # Q2, game clock 1850 (< 1920 window of the pre-draw), real timeouts 0/0 -> no timeout before the half ends
        o = g.play_game(trace=True, start={"score": (10, 7), "gsec": 1850.0, "poss": 0, "yl": 50.0, "down": 1, "ytg": 10, "timeouts": (0, 0)})
        n_to += sum(1 for r in o["log"] if r[7] == "TIMEOUT" and r[2] > 1800.0)
    assert n_to == 0


# ── per-play bins: bisect == np.searchsorted(side="right") ───────────────────────────────────────────────────────────────
def test_scalar_bins_match_numpy():
    for y in list(range(-3, 130)) + [0.5, 7.5, 10.999]:
        assert nds.ytg_bin(y) == int(np.searchsorted(nds.YTG_EDGES, min(max(y, 1), 99), side="right") - 1)
    for s in list(range(-60, 61)) + [-0.5, 0.5]:
        assert nds.sd_bin(s) == int(np.searchsorted(nds.SD_EDGES, s, side="right"))


@needs_params
def test_shared_lists_are_shared_and_deterministic():
    par = nds.load_params()
    a = nds.GameSim(par, "SF", "MIN", "x", "y", eff=par["boots"][0], seed=5)
    b = nds.GameSim(par, "SF", "MIN", "x", "y", eff=par["boots"][1], seed=5)
    assert a.fourth is b.fourth and a.to_tab is b.to_tab            # built once per params object
    c = nds.GameSim(par, "SF", "MIN", "x", "y", eff=par["boots"][0], seed=5)
    assert [a.play_game()["score"] for _ in range(5)] == [c.play_game()["score"] for _ in range(5)]


# ── bootstrap keeps multiplicities (a set() of the draw is a 63% subsample) ───────────────────────────────────────────────
def _toy_frame(n_games=40, seed=0):
    rng = np.random.default_rng(seed)
    teams = ["DAL", "TB", "SF", "MIN"]
    rows = []
    for gi in range(n_games):
        h, a = rng.choice(teams, 2, replace=False)
        for _ in range(12):
            rows.append({"game_id": f"g{gi}", "posteam": h if rng.random() < 0.5 else a, "defteam": a, "qb_id": np.nan, "qb_low": 0.0,
                         "home_off": float(rng.choice([-1, 1])), "season": 2026, "w": 1.0, "y": float(rng.random() < 0.55), **{c: 0.0 for c in nds.AV_COLS}})
    df = pd.DataFrame(rows)
    df["defteam"] = np.where(df.defteam == df.posteam, "SF", df.defteam)
    return df


def test_bootstrap_multiplicity_equals_duplicated_rows():
    df = _toy_frame()
    games = df.game_id.unique()
    mult = {g: (0 if i % 5 == 0 else 1 + (i % 3)) for i, g in enumerate(games)}
    alphas = {"pass": (20, 20, 5)}
    fr = {"pass": (df, df.y.to_numpy(float), np.zeros(len(df)), False)}
    weighted = nds.fit_effects(fr, [], alphas, game_mask=mult)
    dup = pd.concat([df[df.game_id == g] for g, k in mult.items() for _ in range(k)], ignore_index=True)
    fr2 = {"pass": (dup, dup.y.to_numpy(float), np.zeros(len(dup)), False)}
    explicit = nds.fit_effects(fr2, [], alphas)
    for side in ("off", "def"):
        for t in nds.TEAMS:
            assert weighted["pass"][side][t] == pytest.approx(explicit["pass"][side][t], abs=1e-6)


def test_stale_lineup_cache_warns(tmp_path, monkeypatch):
    L = pd.DataFrame({"game_id": ["a"], "team": ["DAL"], **{src: [1.0] for src in nds.AV_SRC.values()}})
    p = tmp_path / "L.pkl"
    L.to_pickle(p)
    monkeypatch.setattr(nds, "LINEUP_PATH", p)
    s = pd.DataFrame({"game_id": ["a", "b", "b"], "posteam": ["DAL", "DAL", "TB"], "defteam": ["TB", "TB", "DAL"]})
    with pytest.warns(RuntimeWarning, match="no lineup history"):
        out = nds.attach_lineup(s)
    assert (out.loc[out.game_id == "b", list(nds.AV_COLS)] == 0).all().all()


# ── roster wire moves: "Jr." must not split the sentence ────────────────────────────────────────────────────────────────
def test_tx_state_junior_placed_on_ir(monkeypatch):
    tx = {"transactions": [
        {"team": {"abbreviation": "ARI"}, "date": "2026-11-10T00:00Z", "description": "Placed WR Marvin Harrison Jr. on injured reserve."},
        {"team": {"abbreviation": "ARI"}, "date": "2026-11-12T00:00Z", "description": "Released TE Elijah Higgins Sr. Signed TE Trey McBride to the active roster."},
        {"team": {"abbreviation": "ARI"}, "date": "2026-11-13T00:00Z", "description": "Reinstated TEs Grant Calcaterra and Eli Stowers from injured reserve."}]}
    monkeypatch.setattr(rost, "_get", lambda url, tries=4: tx)
    st = rost.tx_state("ARI")
    assert st["marvinharrison"] == "out" and st["elijahhiggins"] == "out" and st["treymcbride"] == "in"
    assert st["grantcalcaterra"] == "in" and st["elistowers"] == "in"


# ── availability name matching / statuses ───────────────────────────────────────────────────────────────────────────────
def test_norm_name_suffix_without_period_and_status_set():
    assert av._norm_name("Marvin Harrison Jr") == av._norm_name("Marvin Harrison Jr.") == av._norm_name("Marvin Harrison")
    assert av._norm_name("Walter Nolen III") == av._norm_name("Walter Nolen")
    assert av._norm_name("Ricky Pearsall") == "rickypearsall"
    assert {"out", "doubtful", "ir", "injured reserve", "suspension", "pup"} <= set(av.OUT_STATUS)


# ── weather: a missing roof value is unknown, not "indoor" ──────────────────────────────────────────────────────────────
def test_weather_indoor_requires_explicit_roof(tmp_path, monkeypatch):
    cols = ["game_id", "season", "season_type", "home_team", "away_team", "total_home_score", "total_away_score", "total_line", "wind", "roof", "weather"]
    rows = []
    for gid, roof, wind in (("g1", "outdoors", 10), ("g2", "dome", np.nan), ("g3", np.nan, np.nan), ("g4", "closed", np.nan)):
        for _ in range(2):
            rows.append([gid, 2026, "REG", "DAL", "TB", 24, 20, 44.5, wind, roof, "Sunny"])
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "pbp_2026.csv.gz", index=False, compression="gzip")
    monkeypatch.setattr(wx, "NFLV", tmp_path)
    G = wx._games(years=(2026,))
    assert set(G[G.indoor].game_id) == {"g2", "g4"}
    assert set(G[G.outdoor].game_id) == {"g1"}
    assert "g3" not in set(G[G.indoor].game_id) | set(G[G.outdoor].game_id)


# ── service: depth-chart QB lookup failure must not promote QB2 silently; params reload; box turnovers ─────────────────────
def _depth_fetch(fail_rank1):
    def fetch(url, timeout=8.0):
        if "/depthcharts" in url:
            return {"items": [{"positions": {"qb": {"athletes": [{"rank": 1, "athlete": {"$ref": "http://x/ath/Dak_Prescott"}},
                                                                 {"rank": 2, "athlete": {"$ref": "http://x/ath/Cooper_Rush"}}]}}}]}
        if "Dak_Prescott" in url and fail_rank1:
            raise OSError("timeout")
        return {"displayName": url.rsplit("/", 1)[1].replace("_", " ")}
    return fetch


def test_depth_qbs_does_not_cache_a_failed_starter_lookup(monkeypatch):
    ns._CACHE.clear()
    monkeypatch.setattr(ns, "_fetch", _depth_fetch(True))
    with pytest.raises(RuntimeError):
        ns._depth_qbs(2026, "6")
    assert not any(k.startswith("depth:") for k in ns._CACHE)        # nothing cached -> next call retries
    monkeypatch.setattr(ns, "_fetch", _depth_fetch(False))
    res = ns._depth_qbs(2026, "6")
    assert [r["name"] for r in res] == ["Dak Prescott", "Cooper Rush"]
    ns._CACHE.clear()


def test_load_reloads_when_params_file_changes(monkeypatch, tmp_path):
    calls = []
    fake_mod = type("M", (), {"load_params": staticmethod(lambda p: calls.append(1) or {"v": len(calls)})})
    monkeypatch.setitem(sys.modules, "nfl_drive_sim", fake_mod)
    f = tmp_path / "p.pkl"
    f.write_bytes(b"1")
    monkeypatch.setattr(ns, "PARAMS_PATH", f)
    monkeypatch.setattr(ns, "_SIM", {"mod": None, "par": None, "loaded_at": None, "mtime": None})
    assert ns._load()[1] == {"v": 1}
    assert ns._load()[1] == {"v": 1} and len(calls) == 1             # unchanged file: no reload
    import os
    os.utime(f, (f.stat().st_atime, f.stat().st_mtime + 10))
    assert ns._load()[1] == {"v": 2}                                 # rebuilt file: picked up without a restart


@needs_params
def test_box_turnovers_are_interceptions_plus_fumbles_not_timeouts():
    ns._CACHE.clear()
    ns._RES.clear()
    r = ns.simulate_matchup("DAL", "TB", n=240, use_espn=False, use_lineup=False)
    for side in ("home", "away"):
        b = r["box_stats"][side]
        assert b["turnovers"] == pytest.approx(b["interceptions"] + b["fumbles_lost"], abs=0.011)
        assert "timeouts_used" in b
    ns._RES.clear()


@needs_params
def test_points_by_quarter_excludes_the_live_starting_score():
    ns._CACHE.clear()
    ns._RES.clear()
    start = {"score": (24, 17), "gsec": 200.0, "poss": 0, "yl": 50.0, "down": 1, "ytg": 10, "timeouts": (2, 2)}
    r = ns.simulate_matchup("SF", "MIN", n=240, use_espn=False, use_lineup=False, start=start)
    q4 = r["points_by_quarter"]["home"]["Q4"] + r["points_by_quarter"]["away"]["Q4"]
    assert q4 < 12.0                       # ~41 points were already on the board: the old accounting put them in Q4
    ns._RES.clear()


def test_load_plays_warns_when_a_newer_season_file_would_be_ignored(tmp_path, monkeypatch):
    pd.DataFrame({"season_type": ["REG", "POST"], "week": [1, 19], "play_id": [1, 2]}).to_csv(tmp_path / "pbp_2026.csv.gz", index=False, compression="gzip")
    (tmp_path / "pbp_2027.csv.gz").write_bytes(b"")
    monkeypatch.setattr(nds, "NFLV", tmp_path)
    with pytest.warns(RuntimeWarning, match="2027"):
        d = nds.load_plays(years=(2026,))
    assert len(d) == 1 and (d.season == 2026).all()


@needs_params
def test_live_start_with_numpy_scalars_does_not_error():
    ns._CACHE.clear()
    ns._RES.clear()
    start = {"score": (np.int64(10), np.int64(7)), "gsec": np.float64(600.0), "poss": np.int64(0), "yl": np.float64(50.0), "down": np.int64(1), "ytg": np.int64(10), "timeouts": (np.int64(2), np.int64(1))}
    r = ns.simulate_matchup("SF", "MIN", n=200, use_espn=False, use_lineup=False, start=start)
    assert r["status"] == "OK"
    ns._RES.clear()
