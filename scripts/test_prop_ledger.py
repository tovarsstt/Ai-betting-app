"""prop_ledger: snapshot + grading on a synthetic play-by-play (no network, no real files)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import prop_ledger as pl

COLS = ["game_date", "posteam", "two_point_attempt", "complete_pass", "pass_touchdown", "rush_touchdown", "rush_attempt", "sack", "yards_gained", "passer_player_name", "receiver_player_name", "rusher_player_name"]


def _pbp(rows):
    d = pd.DataFrame(rows, columns=COLS)
    return d


def test_actuals_counts_yards_and_tds_and_ignores_two_point_and_sacks():
    d = _pbp([
        ("2026-12-13", "DET", 0, 1, 1, 0, 0, 0, 30, "J.Goff", "A.St. Brown", None),
        ("2026-12-13", "DET", 0, 0, 0, 0, 1, 0, 12, None, None, "J.Gibbs"),
        ("2026-12-13", "DET", 0, 0, 0, 1, 1, 0, 3, None, None, "J.Gibbs"),
        ("2026-12-13", "DET", 0, 0, 0, 0, 0, 1, -7, "J.Goff", None, None),            # sack: no yards for anyone
        ("2026-12-13", "DET", 1, 1, 0, 0, 0, 0, 2, "J.Goff", "A.St. Brown", None),    # two-point try
        ("2026-12-06", "DET", 0, 1, 0, 0, 0, 0, 99, "J.Goff", "A.St. Brown", None),   # other date
    ])
    a = pl.actuals(d, "2026-12-13")
    assert a[("DET", "J.Goff")]["passY"] == 30
    assert a[("DET", "A.St. Brown")] == {"passY": 0.0, "rushY": 0.0, "recY": 30.0, "td": 1.0}
    assert a[("DET", "J.Gibbs")]["rushY"] == 15 and a[("DET", "J.Gibbs")]["td"] == 1


def test_grade_selects_by_sim_mean_not_by_outcome_and_reports_ratio_and_brier():
    led = {"fecha": "2026-12-13", "games": {"TEN@DET": {
        "DET|J.Goff passY": [300.0, 200.0, 300.0, 400.0], "DET|A.St. Brown recY": [80.0, 30.0, 70.0, 140.0],
        "DET|S.Backup recY": [5.0, 0.0, 3.0, 12.0],                      # sim volume too low: must not enter the verdict
        "DET|J.Gibbs ATD": 0.5, "DET|A.St. Brown ATD": 0.25}}}
    act = {("DET", "J.Goff"): {"passY": 250.0, "td": 0.0}, ("DET", "A.St. Brown"): {"recY": 100.0, "td": 1.0}, ("DET", "J.Gibbs"): {"rushY": 50.0, "td": 1.0}}
    r = pl.grade(led, act)["stats"]
    assert r["passY"]["n"] == 1 and r["passY"]["ratio"] == 1.2 and r["passY"]["cobertura_p10_p90"] == 1.0
    assert r["recY"]["n"] == 1 and r["recY"]["real_media"] == 100.0
    assert r["ATD"]["n"] == 2 and abs(r["ATD"]["brier"] - ((0.5 - 1) ** 2 + (0.25 - 1) ** 2) / 2) < 1e-3   # report is rounded to 4 decimals


def test_snapshot_skips_others_and_keeps_atd_probability():
    allp = {"TEN@DET": {"P": {"DET|J.Goff passY": np.array([200.0, 300.0, 400.0]), "DET|Others  recY": np.array([1.0, 2.0, 3.0]),
                              "DET|J.Gibbs ATD": np.array([1.0, 0.0, 0.0, 1.0]), "M": np.array([1.0])}}}
    s = pl.snapshot(allp)["TEN@DET"]
    assert s["DET|J.Goff passY"][0] == 300.0 and s["DET|J.Gibbs ATD"] == 0.5 and not any("Others" in k or k == "M" for k in s)


def test_contract_factor_scales_only_flagged_wr_and_rb_and_is_a_noop_at_one():
    import nfl_slate_props as sp
    P = {"A.Brown recY": np.array([100.0]), "J.Gibbs rushY": np.array([60.0]), "C.Tate recY": np.array([50.0]), "Others  recY": np.array([30.0])}
    players = [{"team": "DET", "sig": sp.sig("A.Brown"), "pos": "WR"}, {"team": "DET", "sig": sp.sig("J.Gibbs"), "pos": "RB"}]
    on = {"players": players, "factors": {"WR": {"factor": 0.9}, "RB": {"factor": 0.95}}}
    out, hit = sp.apply_contract_factor(P, "DET", on)
    assert out["A.Brown recY"][0] == 90.0 and abs(out["J.Gibbs rushY"][0] - 57.0) < 1e-9 and out["C.Tate recY"][0] == 50.0 and hit == ["A.Brown", "J.Gibbs"]
    off, hit2 = sp.apply_contract_factor(P, "DET", {"players": players, "factors": {"WR": {"factor": 1.0}, "RB": {"factor": 1.0}}})
    assert off["A.Brown recY"][0] == 100.0 and hit2 == ["A.Brown", "J.Gibbs"]          # flagged and recorded, but untouched
    assert sp.apply_contract_factor(P, "BAL", on)[1] == []                             # other team: nothing


def test_grade_games_scores_sim_vs_market_and_counts_non_offensive_tds():
    import pandas as pd
    rows = [dict(game_id="g1", game_date="2026-12-13", home_team="DET", away_team="TEN", total_home_score=30, total_away_score=10, posteam="DET", td_team="DET", touchdown=0, **{"pass": 1}, rush=0, epa=0.2, yards_gained=25, interception=0, fumble_lost=0, sack=0),
            dict(game_id="g1", game_date="2026-12-13", home_team="DET", away_team="TEN", total_home_score=30, total_away_score=10, posteam="TEN", td_team="DET", touchdown=1, **{"pass": 1}, rush=0, epa=-5.0, yards_gained=0, interception=1, fumble_lost=0, sack=0)]
    led = {"fecha": "2026-12-13", "juegos": {"TEN@DET": {"p_home_sim": 0.9, "p_home_mkt": 0.8, "mean_home_sim": 28.0, "mean_away_sim": 17.0, "total_sim": 45.0, "total_line": 50.0, "spread": -7.0}}}
    r = pl.grade_games(led, pd.DataFrame(rows))
    g = r["juegos"][0]
    assert g["real"] == [10, 30] and g["home_gano"] == 1.0 and g["cubre_home"] == 1.0 and g["over_real"] == 0.0
    assert g["stats"]["DET"]["tds_no_ofensivos"] == 1 and g["stats"]["TEN"]["perdidas"] == 1
    assert r["resumen"]["logloss_sim"] < r["resumen"]["logloss_mkt"]
    assert r["resumen"]["mae_margen_sim"] == 9.0 and r["resumen"]["mae_margen_mkt"] == 13.0


def test_espn_grading_matches_names_and_scores():
    import prop_ledger as pl
    full = {("DET", "Amon-Ra St. Brown"): {"passY": 0.0, "rushY": 0.0, "recY": 92.0, "td": 1},
            ("ATL", "Bijan Robinson Jr."): {"passY": 0.0, "rushY": 60.0, "recY": 10.0, "td": 0},
            ("TEN", "Cam Ward"): {"passY": 240.0, "rushY": 33.0, "recY": 0.0, "td": 0}}
    led = {"fecha": "2026-12-13", "games": {"TEN@DET": {"DET|A.St. Brown recY": [60, 30, 58, 90], "DET|A.St. Brown ATD": 0.3, "TEN|C.Ward passY": [220, 150, 218, 290], "DET|J.Gibbs rushY": [90, 50, 88, 130]},
                                            "ATL@CLE": {"ATL|Bi.Robinson rushY": [70, 40, 68, 100]}},
           "juegos": {"TEN@DET": {"p_home_sim": 0.6, "p_home_mkt": 0.7, "mean_home_sim": 26, "mean_away_sim": 22, "total_sim": 48, "spread": -6.5, "total_line": 47.5}}}
    act = pl.actuals_espn(led, full)
    assert act[("DET", "A.St. Brown")]["recY"] == 92.0 and act[("ATL", "Bi.Robinson")]["rushY"] == 60.0
    assert ("DET", "J.Gibbs") not in act                       # no aparece en el box: cuenta como 0, igual que con el pbp
    r = pl.grade(led, act); assert r["stats"]["recY"]["n"] == 1 and r["stats"]["ATD"]["tasa_real"] == 1.0
    g = pl.grade_games(led, pl.scores_frame({"TEN@DET": (24, 31)}))
    assert g["resumen"]["n"] == 1 and g["juegos"][0]["margen_real"] == 7.0 and g["juegos"][0]["total_real"] == 55.0
