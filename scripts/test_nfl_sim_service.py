"""Offline tests for nfl_sim_service + the /engine/nfl-sim router (ESPN is mocked; no network, no odds API)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_sim_service as ns  # noqa: E402

pytestmark = pytest.mark.skipif(not ns.PARAMS_PATH.exists(), reason="nfl_drive_sim_params.pkl not built")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    ns._CACHE.clear()
    ns._RES.clear()
    yield
    ns._CACHE.clear()
    ns._RES.clear()


def _offline(monkeypatch):
    def boom(url, timeout=8.0):
        raise OSError("offline")
    monkeypatch.setattr(ns, "_fetch", boom)


def _team(tid, abbr, name):
    return {"id": tid, "abbreviation": abbr, "displayName": name}


def _fake_espn(monkeypatch, injuries=None, depth_dal=("Dak Prescott",), depth_tb=("Baker Mayfield", "Jayden Daniels"), neutral=False):
    sb = {"season": {"year": 2026}, "events": [{"id": "9", "date": "2026-10-09T00:15Z", "season": {"year": 2026}, "competitions": [{
        "neutralSite": neutral, "venue": {"indoor": True}, "status": {"type": {"name": "STATUS_SCHEDULED"}},
        "competitors": [{"homeAway": "home", "team": _team("6", "DAL", "Dallas Cowboys")},
                        {"homeAway": "away", "team": _team("27", "TB", "Tampa Bay Buccaneers")}]}]}]}
    summ = {"injuries": [{"team": {"abbreviation": "TB"}, "injuries": injuries or []}]}

    def depth(names):
        return {"items": [{"positions": {"qb": {"athletes": [{"rank": i + 1, "athlete": {"$ref": f"http://x/ath/{n.replace(' ', '_')}"}} for i, n in enumerate(names)]}}}]}

    def fetch(url, timeout=8.0):
        if url.endswith("/scoreboard"):
            return sb
        if "summary?event=9" in url:
            return summ
        if "/teams/6/depthcharts" in url:
            return depth(depth_dal)
        if "/teams/27/depthcharts" in url:
            return depth(depth_tb)
        if "/ath/" in url:
            return {"displayName": url.rsplit("/", 1)[1].replace("_", " ")}
        raise OSError("unexpected " + url)
    monkeypatch.setattr(ns, "_fetch", fetch)


# ── team codes ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name,code", [("Dallas Cowboys", "DAL"), ("DAL", "DAL"), ("Cowboys", "DAL"), ("tampa bay buccaneers", "TB"), ("Bucs", "TB"),
                                       ("LAR", "LA"), ("LA", "LA"), ("Los Angeles Rams", "LA"), ("LAC", "LAC"), ("Los Angeles Chargers", "LAC"),
                                       ("WSH", "WAS"), ("WAS", "WAS"), ("Washington", "WAS"), ("Washington Commanders", "WAS"),
                                       ("JAC", "JAX"), ("49ers", "SF"), ("San Francisco", "SF"), ("Las Vegas Raiders", "LV"), ("NY Giants", "NYG")])
def test_team_code_mapping(name, code):
    assert ns.team_code(name) == code


@pytest.mark.parametrize("name", ["Los Angeles", "New York", "", None, "Springfield Isotopes", "Giants Jets"])
def test_team_code_ambiguous_or_unknown_is_none(name):
    assert ns.team_code(name) is None


def test_all_32_codes_round_trip():
    assert len(ns.TEAMS) == 32
    for code, (city, nick) in ns.TEAMS.items():
        assert ns.team_code(code) == code
        assert ns.team_code(f"{city} {nick}") == code


# ── QB selection ──────────────────────────────────────────────────────────────
PAR = {"qb_names": {"00-1": "D.Prescott", "00-2": "B.Mayfield", "00-3": "J.Daniels", "00-4": "J.Daniels", "00-5": "S.Howell"},
       "qb_team": {"00-1": "DAL", "00-2": "TB", "00-3": "TB", "00-4": "WAS", "00-5": "DAL"},
       "qb_tot": {"00-1": 1788, "00-2": 2025, "00-3": 40, "00-4": 900, "00-5": 300}}


def test_qb_name_matching_prefers_team():
    assert ns.qb_id_from_name(PAR, "Dak Prescott", "DAL") == "00-1"
    assert ns.qb_id_from_name(PAR, "Jayden Daniels", "TB") == "00-3"
    assert ns.qb_id_from_name(PAR, "Jayden Daniels", "WAS") == "00-4"
    assert ns.qb_id_from_name(PAR, "00-2", None) == "00-2"
    assert ns.qb_id_from_name(PAR, "Sam Howell Jr.", "DAL") == "00-5"
    assert ns.qb_id_from_name(PAR, "Nobody Here", "DAL") is None


def test_choose_qb_skips_out_and_ir():
    inj = [{"team": "TB", "player": "Baker Mayfield", "pos": "QB", "status": "Out"}]
    q = ns.choose_qb(PAR, "TB", None, [{"rank": 1, "name": "Baker Mayfield"}, {"rank": 2, "name": "Jayden Daniels"}], inj)
    assert q["id"] == "00-3" and q["low_sample"] and q["skipped_unavailable"] == ["Baker Mayfield"] and q["source"] == "espn_depth_chart"


def test_choose_qb_questionable_still_starts_and_is_flagged():
    inj = [{"team": "TB", "player": "Baker Mayfield", "pos": "QB", "status": "Questionable"}]
    q = ns.choose_qb(PAR, "TB", None, [{"rank": 1, "name": "Baker Mayfield"}], inj)
    assert q["id"] == "00-2" and q["injury_status"] == "Questionable" and not q["low_sample"]


def test_choose_qb_unknown_name_is_low_sample_with_warning():
    q = ns.choose_qb(PAR, "DAL", None, [{"rank": 1, "name": "Rookie McNoData"}], [])
    assert q["id"] is None and q["low_sample"] and "warning" in q


def test_choose_qb_override_and_fallback():
    assert ns.choose_qb(PAR, "DAL", "Sam Howell", [{"rank": 1, "name": "Dak Prescott"}], [])["id"] == "00-5"
    assert ns.choose_qb(PAR, "DAL", "00-1", None, [])["source"] == "request_override"
    fb = ns.choose_qb(PAR, "DAL", None, [], [])
    assert fb["id"] == "00-1" and fb["source"] == "roster_fallback_unverified" and "warning" in fb


# ── ESPN context ──────────────────────────────────────────────────────────────
def test_espn_context_parses_mock(monkeypatch):
    _fake_espn(monkeypatch, injuries=[{"status": "Out", "athlete": {"displayName": "Baker Mayfield", "position": {"abbreviation": "QB"}}, "details": {"type": "Knee"}}])
    ctx = ns.espn_context("DAL", "TB")
    assert ctx["available"] and ctx["event"]["indoor"] is True and ctx["event"]["neutral"] is False
    assert ctx["injuries"][0]["team"] == "TB" and ctx["injuries"][0]["pos"] == "QB" and ctx["injuries"][0]["detail"] == "Knee"
    assert [d["name"] for d in ctx["depth_qbs"]["TB"]] == ["Baker Mayfield", "Jayden Daniels"]


def test_espn_context_offline_and_missing_event(monkeypatch):
    _offline(monkeypatch)
    ctx = ns.espn_context("DAL", "TB")
    assert not ctx["available"] and ctx["notes"]
    _fake_espn(monkeypatch)
    ns._CACHE.clear()
    ctx = ns.espn_context("KC", "BUF")
    assert not ctx["available"] and "not on the current" in ctx["notes"][0]


# ── simulation ────────────────────────────────────────────────────────────────
def test_simulate_matchup_sane_offline(monkeypatch):
    _offline(monkeypatch)
    r = ns.simulate_matchup("Dallas Cowboys", "TB", n=240, seed=1)
    assert r["status"] == "OK" and r["home"] == "DAL" and r["away"] == "TB"
    assert r["p_home_win"] + r["p_away_win"] == pytest.approx(1.0, abs=1e-3)
    assert 0.05 < r["p_home_win"] < 0.95 and 0 <= r["p_tie"] < 0.1
    assert 25 < r["total"]["mean"] < 70 and r["margin_home_minus_away"]["sd"] > 5
    assert sum(r["margin_buckets"].values()) == pytest.approx(1.0, abs=2e-3)
    assert len(r["top_scores"]) == 8 and r["n_param_sets"] == 24
    assert r["method"]["betting_lines_used"] is False and r["reliability_notes"] and r["injuries"]["note"]
    assert r["context"]["espn_available"] is False and r["neutral_source"] == "default_false"
    assert r["qbs"]["home"]["source"] == "roster_fallback_unverified"
    for side in ("home", "away"):
        assert 30 < r["box_stats"][side]["plays"] < 110 and 0 < r["box_stats"][side]["comp_pct"] < 100
        assert sum(r["drive_outcomes"][side].values()) == pytest.approx(1.0, abs=1e-2)


def test_simulate_matchup_with_espn_context_and_cache(monkeypatch):
    _fake_espn(monkeypatch, injuries=[{"status": "Out", "athlete": {"displayName": "Baker Mayfield", "position": {"abbreviation": "QB"}}, "details": {"type": "Knee"}}])
    r = ns.simulate_matchup("DAL", "TB", n=240)
    assert r["status"] == "OK" and r["context"]["espn_available"] and r["context"]["indoor"] is True
    assert r["qbs"]["away"]["name"] and r["injuries"]["qb_items"][0]["player"] == "Baker Mayfield"
    assert ns.simulate_matchup("DAL", "TB", n=240).get("cached") is True


def test_neutral_flag_changes_result_and_request_overrides(monkeypatch):
    _fake_espn(monkeypatch)
    r = ns.simulate_matchup("DAL", "TB", n=240, neutral=True)
    assert r["neutral_site"] is True and r["neutral_source"] == "request"


def test_bad_inputs_return_error_not_raise():
    assert ns.simulate_matchup("Los Angeles", "Dallas")["status"] == "ERROR"
    assert ns.simulate_matchup("Dallas", "Dallas Cowboys")["status"] == "ERROR"
    assert ns.simulate_matchup(None, "TB")["status"] == "ERROR"


def test_n_is_clamped(monkeypatch):
    _offline(monkeypatch)
    r = ns.simulate_matchup("DAL", "TB", n=5)
    assert r["status"] == "OK" and r["n_games"] >= 200 and r["n_games"] < 300


def test_slate_with_mock(monkeypatch):
    _fake_espn(monkeypatch)
    r = ns.simulate_slate(n_per_game=240)
    assert r["status"] == "OK" and r["n_events"] == 1 and r["games"][0]["home"] == "DAL"
    assert 0 < r["games"][0]["p_home_win"] < 1


# ── router ────────────────────────────────────────────────────────────────────
def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import engine_router
    app = FastAPI()
    app.include_router(engine_router.router)
    return TestClient(app)


def test_router_endpoints(monkeypatch):
    _fake_espn(monkeypatch)
    c = _client()
    h = c.get("/engine/nfl-sim/health").json()
    assert h["status"] == "OK" and h["cur_season"] and h["n_param_sets"] == 24
    r = c.post("/engine/nfl-sim", json={"home": "Dallas Cowboys", "away": "Tampa Bay Buccaneers", "n": 240}).json()
    assert r["status"] == "OK" and r["p_home_win"] + r["p_away_win"] == pytest.approx(1, abs=1e-3)
    bad = c.post("/engine/nfl-sim", json={"home": "Los Angeles", "away": "Dallas"}).json()
    assert bad["status"] == "ERROR"
    s = c.get("/engine/nfl-sim/slate?n_per_game=240").json()
    assert s["status"] == "OK" and s["n_events"] == 1
    assert c.post("/engine/nfl-sim", json={"home": "Dallas"}).status_code == 422       # pydantic validation, as for the other routes


def test_multi_initial_names_resolve():
    # 'C.J. Stroud' used to be read as last name 'j.stroud' and fall through to the low-sample QB prior
    assert ns._split_name("C.J. Stroud") == ("c", "stroud")
    assert ns._split_name("D.Prescott") == ("d", "prescott")
    assert ns._split_name("Dak Prescott") == ("d", "prescott")
    par = {"qb_names": {"00-0039163": "C.Stroud"}, "qb_team": {"00-0039163": "HOU"}, "qb_tot": {"00-0039163": 1808}}
    assert ns.qb_id_from_name(par, "C.J. Stroud", "HOU") == "00-0039163"


def test_lineup_layer_moves_points_in_the_measured_direction():
    import numpy as np
    import nfl_drive_sim as nds
    par = nds.load_params()
    assert set(nds.AV_COLS) == set(nds.AV_SRC) and all("av" in e for e in par["eff"].values())
    def pts(avail):
        g = nds.GameSim(par, "DAL", "TB", "x", "y", eff=par["eff"], seed=9, neutral=True, avail=avail)      # main fit (single bootstrap sets are noisy)
        r = [g.play_game()["score"] for _ in range(5000)]
        return float(np.mean([a for a, _ in r]))
    base = pts(None)
    assert pts({"home": {"ol_lost": 2}}) < base            # losing 2 linemen costs the offence points
    assert pts({"away": {"cb_lost": 2}}) > base            # the opposing defence missing 2 corners helps the offence


def test_norm_name_matches_suffix_variants():
    import nfl_availability as av
    assert av._norm_name("Joey Porter Jr.") == av._norm_name("Joey Porter")
    assert av._norm_name("Walter Nolen III") == av._norm_name("Walter Nolen")
