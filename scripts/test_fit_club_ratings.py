"""Test for fit_club_ratings.py's grouping logic — the one new piece of glue
beyond poisson_regression.py/eigen_ratings.py, which already have their own
thorough test suites."""
from fit_club_ratings import _by_league


def test_by_league_groups_rows_by_league_field():
    rows = [
        {"league": "Premier League", "home_team": "Arsenal"},
        {"league": "La Liga", "home_team": "Barcelona"},
        {"league": "Premier League", "home_team": "Chelsea"},
    ]
    grouped = _by_league(rows)
    assert set(grouped) == {"Premier League", "La Liga"}
    assert len(grouped["Premier League"]) == 2
    assert len(grouped["La Liga"]) == 1


def test_by_league_defaults_missing_league_to_unknown_bucket():
    rows = [{"home_team": "Arsenal"}]
    grouped = _by_league(rows)
    assert grouped["?"] == rows


def _synthetic_rows():
    """Slovan: 0 goals in 5 UEFA matches vs strong sides; plus enough big-side games to anchor the fit."""
    rows = []
    strong = ["Roma", "Inter", "Stuttgart", "LASK Linz", "Paris SG"]
    for i, t in enumerate(strong):
        rows.append({"date": f"2026-0{i + 1}-10", "home_team": t, "away_team": "Slovan Bratislava",
                     "home_score": "3", "away_score": "0", "neutral": "False", "league": "Champions League"})
        rows.append({"date": f"2026-0{i + 1}-20", "home_team": t, "away_team": strong[(i + 1) % 5],
                     "home_score": "1", "away_score": "1", "neutral": "False", "league": "Champions League"})
    return rows


def test_europe_pool_shrinks_sparse_teams_harder_than_domestic_default(monkeypatch):
    import fit_club_ratings as fcr
    from datetime import date
    monkeypatch.setattr(fcr, "load_cached", _synthetic_rows)
    out = fcr.build(as_of=date(2026, 12, 1))["leagues"]
    europe = out["Europe"]["teams"]["Slovan Bratislava"]["attack"]
    own_league = out["Champions League"]["teams"]["Slovan Bratislava"]["attack"]
    # Europe (cross-league pool) uses EUROPE_RIDGE_ALPHA; the per-league fit keeps the default.
    assert fcr.EUROPE_RIDGE_ALPHA > 0.03
    assert abs(europe) < abs(own_league)
