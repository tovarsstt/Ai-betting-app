"""Live-path regressions: in-game injuries that came back, ties in P(win), per-game seeds, overtime state, midfield yard line."""
import gzip, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import nfl_gameday as G
import nfl_live as NL

FIX = json.load(gzip.open(Path(__file__).parent / "fixtures" / "espn_finished_plays.json.gz", "rt"))


def _texts(ev): return [p["text"] for dr in FIX[ev]["drives"] for p in dr["plays"]]


def test_players_who_returned_to_the_game_are_not_out():
    assert G.ingame_players_out(_texts("401873071")) == []                                   # Bradbury, Riley, Benedet all came back
    assert G.ingame_players_out(_texts("401873072")) == [("TB", "E.Simmons"), ("TB", "J.Parrish")]
    assert G.ingame_players_out(_texts("401873076")) == [("PHI", "J.Jones")]                # hurt, back, hurt again


def test_injured_then_ruled_out_stays_out_and_return_reopens_nothing():
    t = ["X. CHI-G.Bradbury was injured during the play.", "** Injury Update: CHI-G.Bradbury has returned to the game.", "CHI-G.Bradbury was injured during the play.",
         "** Injury Update: NO-A.Kamara is ruled out for the rest of the game."]
    assert G.ingame_players_out(t) == [("CHI", "G.Bradbury"), ("NO", "A.Kamara")]


def test_p_home_win_counts_ties_half():
    res = np.array([[20, 17], [17, 17], [10, 13], [17, 17.0]])
    assert G.p_home_win(res) == (1 + 0.5 + 0 + 0.5) / 4


def test_seed_is_per_game_and_per_bootstrap_but_stable():
    a, b = G._seed("MIN@SF", 0), G._seed("DEN@LV", 0)
    assert a != b and G._seed("MIN@SF", 0) == a and G._seed("MIN@SF", 1) == a + 1
    assert len({G._seed(g, k) for g in ("MIN@SF", "DEN@LV", "BUF@KC", "NYJ@MIA") for k in range(24)}) == 96


def test_ot_context_counts_completed_ot_drives_and_who_opened(monkeypatch):
    drives = {"previous": [{"team": {"id": "8"}, "plays": [{"period": {"number": 4}}]}, {"team": {"id": "27"}, "plays": [{"period": {"number": 5}}]}]}
    monkeypatch.setattr(G, "_g", lambda u: {"drives": drives})
    assert G.ot_context("1", "8", "27", poss=0) == {"ot_first": 1, "ot_drives": 1}            # away team opened OT, its drive is done, home has the ball now
    drives["previous"].pop()
    assert G.ot_context("1", "8", "27", poss=0) == {"ot_first": 0, "ot_drives": 0}


def _event(per, clock, state="in", poss="8", down=1, dist=10, poss_text="DET 25"):
    t = lambda i, ab, ha: {"homeAway": ha, "score": "23", "team": {"id": i, "abbreviation": ab}}
    return {"status": {"type": {"state": state, "shortDetail": "x"}, "period": per, "displayClock": clock},
            "competitions": [{"competitors": [t("8", "DET", "home"), t("27", "TB", "away")], "situation": {"possession": poss, "down": down, "distance": dist, "possessionText": poss_text}}]}


def test_overtime_state_uses_the_ot_clock_not_zero():
    (h, a), st = NL._state_from_event(_event(5, "7:23"))
    assert (h, a) == ("DET", "TB") and st["ot"] is True and st["gsec"] == 7 * 60 + 23 and st["poss"] == 0 and st["yl"] == 75.0
    sim = NL.sim_start(st)
    assert sim["ot"] is True and sim["ot_first"] == 0 and sim["ot_drives"] == 0 and sim["gsec"] == 443
    (_, _), reg = NL._state_from_event(_event(4, "12:12"))
    assert reg["ot"] is False and reg["gsec"] == 732 and "ot" not in NL.sim_start(reg)
    (_, _), fin = NL._state_from_event(_event(5, "0:00", state="post"))
    assert fin["ot"] is False and fin["gsec"] == 0


def test_midfield_possession_text_without_team_prefix():
    assert NL._yards_to_goal("50", "DET") == 50.0 and NL._yards_to_goal("TB 50", "DET") == 50.0
    assert NL._yards_to_goal("DET 25", "DET") == 75.0 and NL._yards_to_goal("DET 25", "TB") == 25.0


# ---------------------------------------------------------------- board / spread convention
BUF_MIN = {"home": "MIN", "away": "BUF", "ml": {"home": 2.49, "away": 1.5}, "spread": {"0.5": [2.49, 1.5], "3.5": [1.88, 1.86], "6.5": [1.63, 2.2]}}               # key = points BUF gives
WAS_NYG = {"home": "NYG", "away": "WAS", "format": "nfl_game_report: spread key = AWAY handicap, values [home_price, away_price]", "ml": {"home": 1.77, "away": 2.0},
           "spread": {"-1.5": [1.69, 2.09], "1.5": [1.84, 1.9], "4.5": [2.42, 1.52]}}                                                                                      # key = signed WAS handicap


def test_spread_sign_convention_is_resolved_for_both_file_styles():
    assert G.canon_spread(BUF_MIN) == {-0.5: (2.49, 1.5), -3.5: (1.88, 1.86), -6.5: (1.63, 2.2)}          # inferred from the prices: BUF gives the points
    assert G.canon_spread(WAS_NYG) == {-1.5: (1.69, 2.09), 1.5: (1.84, 1.9), 4.5: (2.42, 1.52)}           # explicit signed AWAY handicap
    no_fmt = {k: v for k, v in WAS_NYG.items() if k != "format"}; assert G.canon_spread(no_fmt) == G.canon_spread(WAS_NYG)   # a negative key alone decides it
    assert G.canon_spread({**BUF_MIN, "spread_convention": "away_handicap"})[6.5] == (1.63, 2.2)           # explicit field wins


def test_cond_excludes_pushes():
    m = np.array([3, 3, 3, 7, -10, 10.0])                                    # 3 pushes on line 3
    assert abs(G.cond(m > 3, m < 3) - 2 / 3) < 1e-12 and abs(G.cond(m < 3, m > 3) - 1 / 3) < 1e-12
    assert G.cond(m > 3.5, m < 3.5) == (m > 3.5).mean()                      # half-point line: plain probability


def test_board_prices_the_right_side_for_both_conventions(tmp_path, capsys):
    rng = np.random.default_rng(4); n = 40000
    h = np.round(rng.normal(18, 7, n)); a = np.round(rng.normal(25, 7, n))   # away (BUF/WAS) clearly better: margin(away) ~ +7
    X = np.c_[h, a, np.zeros(n)]; np.save(tmp_path / "s.npy", X)
    (tmp_path / "b.json").write_text(json.dumps(BUF_MIN)); G.board(str(tmp_path / "s.npy"), str(tmp_path / "b.json"))
    out = capsys.readouterr().out
    row = next(l for l in out.splitlines() if l.startswith("BUF -6.5")); p_sim = float(row.split("|")[1].split()[0])
    assert abs(p_sim - 100 * ((a - h) > 6.5).mean()) < 0.1                    # BUF -6.5 means BUF wins by 7+ (not BUF +6.5)
    (tmp_path / "b.json").write_text(json.dumps(WAS_NYG)); G.board(str(tmp_path / "s.npy"), str(tmp_path / "b.json"))
    out = capsys.readouterr().out
    row = next(l for l in out.splitlines() if l.startswith("WAS +4.5")); p_sim = float(row.split("|")[1].split()[0])
    assert abs(p_sim - 100 * ((a - h) + 4.5 > 0).mean()) < 0.1                # signed key +4.5 = WAS gets 4.5


# ---------------------------------------------------------------- nfl_live.run: legs without a probability, push fair price
class _SerialEx:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, f, it): return [f(x) for x in it]


def _run_with(monkeypatch, sim_ok, legs, margin_samples):
    st = {("DEN", "LV"): {"state": "in", "score": [24, 17], "period": 4, "clock": "9:00", "gsec": 540, "poss": 0, "detail": "9:00 - 4th", "sit_text": None, "last": None, "tos": [3, 3]},
          ("NYG", "JAX"): {"state": "in", "score": [20, 6], "period": 4, "clock": "9:00", "gsec": 540, "poss": 1, "detail": "9:00 - 4th", "sit_text": None, "last": None, "tos": [3, 3]}}
    monkeypatch.setattr(NL, "states", lambda: st); monkeypatch.setattr(NL.nt, "espn_lines", lambda: {}); monkeypatch.setattr(NL, "ProcessPoolExecutor", _SerialEx)
    monkeypatch.setattr(NL, "live_market", lambda *a, **k: None); monkeypatch.setattr(NL, "pregame_spread", lambda *a, **k: -3.0)
    monkeypatch.setattr(NL, "_sim", lambda a: (a[0], a[1], (np.asarray(margin_samples, float), None) if sim_ok(a[0]) else None))
    return NL.run(legs, 10)


def test_in_progress_leg_without_sim_does_not_become_a_sure_win(monkeypatch):
    L = lambda t, o, h, k, line, od: {"team": t, "opp": o, "home": h, "kind": k, "line": line, "odds": od}
    legs = [L("DEN", "LV", "DEN", "ml", None, 1.2), L("JAX", "NYG", "NYG", "spread", 6.5, 1.9)]
    r = _run_with(monkeypatch, lambda h: h == "DEN", legs, [10, 7, 14, 3, 1, -3, 21, 8])            # NYG sim fails
    assert r["P_ticket_sim"] is None and r["EV_por_$1_sim"] is None and r["piernas_sin_probabilidad"] == ["JAX +6.5"]
    assert r["piernas"][1]["p"] is None and "no respondio" in r["piernas"][1]["nota"] and "no empieza" not in r["piernas"][1]["nota"]


def test_push_line_fair_price_uses_win_and_lose_not_half_push(monkeypatch):
    L = lambda t, o, h, k, line, od: {"team": t, "opp": o, "home": h, "kind": k, "line": line, "odds": od}
    M = [10] * 4 + [7] * 2 + [3] * 4                                  # home margin; DEN -7 lands exactly on 7 in 2 of 10: win 4/10, push 2/10, lose 4/10
    r = _run_with(monkeypatch, lambda h: True, [L("DEN", "LV", "DEN", "spread", -7.0, 1.9)], M)
    leg = r["piernas"][0]
    assert abs(leg["p"] - 0.5) < 1e-9 and leg["p_push"] == 0.2 and leg["cuota_justa"] == 2.0      # 1 + .4/.4, not 1/.5 would give 2.0 here; asymmetric case below
    M2 = [10] * 3 + [7] * 2 + [3] * 5                                 # win .3 push .2 lose .5 -> fair 1 + .5/.3 = 2.67 (1/p with p=.4 would say 2.5)
    leg2 = _run_with(monkeypatch, lambda h: True, [L("DEN", "LV", "DEN", "spread", -7.0, 1.9)], M2)["piernas"][0]
    assert leg2["cuota_justa"] == round(1 + 0.5 / 0.3, 2)


# ---------------------------------------------------------------- slate pipeline: seeds, dates, dirs, props sampler, final card
def test_slate_box_seeds_are_per_game_and_dates_are_eastern():
    import nfl_slate_box as SB
    seeds = {SB.game_seed(h, a, b) for h, a in (("SF", "MIN"), ("LV", "DEN"), ("KC", "BUF"), ("MIA", "NYJ")) for b in range(24)}
    assert len(seeds) == 96 and SB.game_seed("SF", "MIN", 3) == SB.game_seed("SF", "MIN", 3)
    assert SB._et_date("2026-11-23T01:20Z") == "2026-11-22" and SB._et_date("2026-11-22T18:00Z") == "2026-11-22" and SB._et_date(None) is None


def test_props_dirmult_conserves_counts_and_skips_inactive_players():
    import nfl_slate_props as SP
    rng = np.random.default_rng(0); n = rng.integers(10, 40, 3000)
    c = SP.dirmult(rng, n, np.array([5.0, 3.0, 2.0, 1.0]), np.array([1.0, 0.0, 1.0, 1.0]), 20.0)
    assert (c.sum(1) == n).all() and (c[:, 1] == 0).all() and c[:, 0].mean() > c[:, 2].mean() > c[:, 3].mean()


def test_latest_slate_dir_is_the_newest_run(tmp_path, monkeypatch):
    import os, nfl_slate_props as SP
    for i, d in enumerate(("slate_20261108", "slate_20261115")):
        f = tmp_path / "data" / "sim_runs" / d / "slate_summary.json"; f.parent.mkdir(parents=True); f.write_text("[]"); os.utime(f, (1000 + i, 1000 + i))
    monkeypatch.setattr(SP, "ROOT", tmp_path)
    assert SP.latest_slate_dir().endswith("slate_20261115")


def test_final_card_survives_a_line_without_total_and_headline_is_market_when_w_sim_is_zero():
    import nfl_slate_final as F
    rng = np.random.default_rng(1); n = 4000
    H = np.round(rng.normal(24, 8, n)); A = np.round(rng.normal(20, 8, n))
    g = {"P": {"M": H - A, "T": H + A, "H": H, "A": A}}
    o = F.card("BUF@MIN", {}, g, {"spread": -2.5, "home_ml": -150, "away_ml": 130}, None)            # no 'total' in the line
    assert o["over"] is None and o["cover"] is not None
    assert abs(o["p_home"] - F.devig_ml(-150, 130)) < 1e-9                                           # W_SIM = 0 -> the de-vigged market
    o3 = F.card("BUF@MIN", {}, g, {"spread": -2.5, "total": 44.5, "home_ml": -150, "away_ml": 130}, None, w_sim=0.3)
    assert o3["p_home"] > o["p_home"]                                                                 # the sim likes MIN more than the market: 30% pulls the number up


def test_state_right_after_a_score_starts_the_scorers_rival_at_the_kickoff_spot():
    ev = _event(4, "9:00", poss="8", down=0, dist=0, poss_text="TB 2")                   # ESPN still says DET (the scorer) has the ball at the 2
    ev["competitions"][0]["situation"]["lastPlay"] = {"scoreValue": 7, "type": {"text": "Passing Touchdown"}, "text": "X pass, TOUCHDOWN.", "team": {"id": "8"}, "end": {"team": {"id": "8"}}}
    (_, _), st = NL._state_from_event(ev)
    assert st["poss"] == 1 and st["yl"] == 75.0 and st["down"] == 1 and st["dist"] == 10          # TB (away) receives at its own 25
    ev["competitions"][0]["situation"]["lastPlay"] = {"scoreValue": 0, "type": {"text": "Rush"}, "text": "X rush", "team": {"id": "8"}}
    (_, _), st = NL._state_from_event(ev); assert st["poss"] == 0 and st["yl"] != 75.0
    ev["competitions"][0]["situation"]["lastPlay"] = {"scoreValue": 2, "type": {"text": "Safety"}, "text": "sacked, SAFETY", "team": {"id": "27"}, "end": {"team": {"id": "8"}}}
    (_, _), st = NL._state_from_event(ev); assert st["poss"] == 0                                    # safety: left to ESPN (the scorer's rival KICKS, the scorer receives)


def test_a_timeout_posted_after_the_extra_point_still_hands_the_ball_to_the_receiver():
    # SEA-PHI 2026-12-19, 10:07 Q4: last play is "Official Timeout", its drive ended in a TD, ESPN still gives SEA (the scorer) the ball
    ev = _event(4, "10:07", poss="8", down=-1, dist=0, poss_text=None)
    ev["competitions"][0]["situation"]["lastPlay"] = {"scoreValue": 0, "type": {"text": "Official Timeout"}, "text": "Official Timeout at 10:07.", "team": {"id": "8"}, "drive": {"result": "TD", "end": {"yardLine": 0}}}
    (_, _), st = NL._state_from_event(ev)
    assert st["poss"] == 1 and st["yl"] == 75.0 and st["down"] == 1
    ev["competitions"][0]["situation"]["lastPlay"]["drive"]["result"] = "PUNT"                     # a drive that did not score keeps ESPN's possession
    (_, _), st = NL._state_from_event(ev); assert st["poss"] == 0
