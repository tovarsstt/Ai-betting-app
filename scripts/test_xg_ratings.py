import math
from datetime import date

import xg_ratings as X


def _rows(n=40):
    """A beats B and C, B beats C; all with SOT in line with the goals."""
    out = []
    pairs = [("A", "B", 3, 0, 9, 1), ("B", "C", 2, 0, 7, 2), ("C", "A", 0, 2, 2, 8), ("B", "A", 0, 2, 1, 7), ("C", "B", 0, 1, 2, 6), ("A", "C", 3, 0, 10, 1)]
    for i in range(n):
        h, a, hg, ag, hs, as_ = pairs[i % len(pairs)]
        out.append({"date": date(2026, 1, 1 + i % 28), "home_team": h, "away_team": a, "home_goals": hg, "away_goals": ag,
                    "home_sot": hs, "away_sot": as_})
    return out


def test_fit_orders_teams_by_strength():
    r = X.fit(_rows(), as_of=date(2026, 6, 1))
    t = r["teams"]
    strength = lambda k: t[k]["attack"] + t[k]["defense"]     # defense > 0 = concedes less
    assert strength("A") > strength("B") > strength("C")
    assert r["home_advantage"] > 0


def test_fit_ignores_matches_on_or_after_as_of():
    rows = _rows() + [{"date": date(2026, 7, 1), "home_team": "A", "away_team": "B", "home_goals": 9, "away_goals": 0, "home_sot": 20, "away_sot": 0}]
    assert X.fit(rows, as_of=date(2026, 6, 1)) == X.fit(_rows(), as_of=date(2026, 6, 1))


def test_shots_on_target_move_the_rating_when_goals_disagree():
    rows = _rows()
    for r in rows:                      # team C is unlucky: lots of SOT, no goals
        if r["home_team"] == "C":
            r["home_sot"], r["home_goals"] = 12, 0
        if r["away_team"] == "C":
            r["away_sot"], r["away_goals"] = 12, 0
    goals_only = X.fit(rows, as_of=date(2026, 6, 1), shot_w=0.0)["teams"]["C"]["attack"]
    with_shots = X.fit(rows, as_of=date(2026, 6, 1), shot_w=0.5)["teams"]["C"]["attack"]
    assert with_shots > goals_only


def test_missing_sot_falls_back_to_goals():
    rows = _rows()
    for r in rows:
        r["home_sot"] = r["away_sot"] = None
    a = X.fit(rows, as_of=date(2026, 6, 1), shot_w=0.5)
    b = X.fit(rows, as_of=date(2026, 6, 1), shot_w=0.0)
    assert math.isclose(a["teams"]["A"]["attack"], b["teams"]["A"]["attack"], abs_tol=1e-6)


def test_stretch_widens_lambdas_around_the_centre():
    lh, la = X.stretch_lambdas(mu=0.2, home_adv=0.2, log_lh=1.2, log_la=-0.4, k=1.2)
    lh1, la1 = X.stretch_lambdas(mu=0.2, home_adv=0.2, log_lh=1.2, log_la=-0.4, k=1.0)
    assert lh > lh1 and la < la1
    assert math.isclose(lh1, math.exp(1.2)) and math.isclose(la1, math.exp(-0.4))


def test_build_payload_has_the_club_ratings_schema():
    rows = [dict(r, league="La Liga") for r in _rows()]
    p = X.build_payload(rows, as_of=date(2026, 6, 1), min_matches=1)
    lg = p["leagues"]["La Liga"]
    assert {"teams", "mu", "home_advantage", "stretch"} <= set(lg) and lg["stretch"] == X.STRETCH
    assert {"attack", "defense"} <= set(lg["teams"]["A"])


def test_edge_api_applies_the_league_stretch(monkeypatch):
    import edge_api as E
    teams = {"Real Madrid": {"attack": 0.5, "defense": 0.3}, "Getafe": {"attack": -0.3, "defense": -0.2}}

    def lam(stretch):
        lg = {"teams": teams, "mu": 0.2, "home_advantage": 0.2}
        if stretch:
            lg["stretch"] = stretch
        monkeypatch.setattr(E, "CLUB_SOCCER_RATINGS", {"leagues": {"La Liga": lg}})
        return E._club_lambdas("Real Madrid", "Getafe", False)[0]

    plain, stretched = lam(None), lam(1.2)
    assert stretched[0] > plain[0] and stretched[1] < plain[1]


def test_edge_api_prefers_xg_leagues_over_the_goals_only_fit(tmp_path, monkeypatch):
    import json
    import edge_api as E
    (tmp_path / "soccer").mkdir()
    (tmp_path / "soccer" / "club_ratings.json").write_text(json.dumps({"leagues": {"La Liga": {"mu": 1}, "Europe": {"mu": 2}}}))
    (tmp_path / "soccer" / "club_ratings_xg.json").write_text(json.dumps({"leagues": {"La Liga": {"mu": 9, "stretch": 1.2}}}))
    merged = E._load_club_ratings(tmp_path)
    assert merged["leagues"]["La Liga"]["mu"] == 9 and merged["leagues"]["Europe"]["mu"] == 2


def test_load_rows_canonicalises_the_three_espn_style_names(tmp_path):
    p = tmp_path / "ms.csv"
    p.write_text("date,league,home_team,away_team,home_goals,away_goals,home_sot,away_sot\n"
                 "2026-12-01,La Liga,Atl. Madrid,Rayo Vallecano,1,0,5,2\n2026-12-02,La Liga,Dep. A Coruna,Getafe,0,0,1,1\n")
    r = X.load_rows(p)
    assert (r[0]["home_team"], r[0]["away_team"], r[1]["home_team"]) == ("Ath Madrid", "Vallecano", "La Coruna")
