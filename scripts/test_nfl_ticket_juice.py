"""nfl_ticket: el precio (juice) de DraftKings en ESPN entra como q_cover/q_over del motor nfl_fair y se lee la linea de apertura."""
import io
import json

import pytest

import nfl_ticket as nt


def _event(home_odds="-119", away_odds="-101", open_line="-3"):
    pt = {"home": {"close": {"line": "-3.5", "odds": home_odds}, "open": {"line": open_line, "odds": "-110"}}, "away": {"close": {"line": "+3.5", "odds": away_odds}}}
    return {"id": "1", "date": "d", "status": {"type": {"state": "pre"}},
            "competitions": [{"competitors": [{"homeAway": "home", "team": {"abbreviation": "HOU"}}, {"homeAway": "away", "team": {"abbreviation": "JAX"}}],
                              "odds": [{"details": "HOU -3.5", "overUnder": 40.5, "pointSpread": pt}]}]}


def _read(monkeypatch, ev):
    monkeypatch.setattr(nt.urllib.request, "urlopen", lambda *a, **k: io.StringIO(json.dumps({"events": [ev]})))
    return nt.espn_lines()[("HOU", "JAX")]


def test_espn_lines_devigs_the_home_spread_price_and_keeps_the_opener(monkeypatch):
    info = _read(monkeypatch, _event())
    assert info["home_spread"] == -3.5 and info["open_spread"] == -3.0
    assert info["q_home_cover"] == pytest.approx(0.521, abs=0.003)     # -119 / -101 devigged (power): the book leans toward the home side


def test_espn_lines_without_prices_has_no_q(monkeypatch):
    ev = _event(); del ev["competitions"][0]["odds"][0]["pointSpread"]
    info = _read(monkeypatch, ev)
    assert info["q_home_cover"] is None and info["open_spread"] is None


def test_market_pmf_honours_the_price_of_the_line():
    even = nt.cover_probs(nt.market_pmf(-3.5), True, -3.5)[0]
    leaned = nt.cover_probs(nt.market_pmf(-3.5, q_cover=0.543), True, -3.5)[0]
    assert even == pytest.approx(0.5, abs=0.01) and leaned == pytest.approx(0.543, abs=0.005)


def test_integer_line_keeps_its_push_meaning_and_matches_history():
    # home favoured by exactly 3 at an even price: nflverse 2015-2026 has P(home margin <= 0) = 0.405 (262 games) and P(<= 4) = 0.603.
    # Adding any constant (the old hfa 0.042) moved the line off 3, so P(cover | no push) was read as P(margin >= 4) and the favourite gained ~1.5 points.
    mk = nt.market_pmf(-3.0, total=44.0, q_cover=0.5)
    le0 = sum(p for m, p in mk.items() if m <= 0)
    le4 = sum(p for m, p in mk.items() if m <= 4)
    assert le0 == pytest.approx(0.41, abs=0.03) and le4 == pytest.approx(0.60, abs=0.03)
    mean = sum(m * p for m, p in mk.items())
    assert mean == pytest.approx(3.0, abs=0.6)


def test_market_line_is_not_shifted_by_a_home_edge_again():
    # the market number already holds home field: an away favourite by 3 is symmetric to a home favourite by 3
    home_fav = nt.market_pmf(-3.0, q_cover=0.5)
    away_fav = nt.market_pmf(3.0, q_cover=0.5)
    assert sum(p for m, p in home_fav.items() if m >= 1) == pytest.approx(sum(p for m, p in away_fav.items() if m <= -1), abs=0.01)
