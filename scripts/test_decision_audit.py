#!/usr/bin/env python3
"""Regression tests for the 2026-11-22 audit of the decision/pricing layer (slip_linter, stake_*, nfl_ticket/board, bank_builder, ticket_parser, refresh_all, predictor_audit).
Every test here failed against the code as audited; each docstring says what was wrong. Synthetic data only (no private Stake text, no network, no paid APIs).
Place this file in scripts/ (or point AUDIT_SCRIPTS at the scripts directory)."""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("AUDIT_SCRIPTS", str(Path(__file__).parent)))
import stake_history as sh
import stake_pnl as sp
import slip_linter as sl
import ticket_parser as tp

# ── synthetic Stake rows (same layout as the real crawl, invented names) ─────────────────────────────────────────────────────────────────────────────────────────────────
MULTI_CASHOUT = ("2 Multi tramo | Retirado | Ocultar piernas | Más de 4.25 | Total de goles | 1,45 | Lun, 31 Ago | 11:30 | A | B | 0 | 4 | X | 1x2 | 2,00 | Lun, 31 Ago | 14:00 | C | D | 0 | 1 | "
                 "Cuotas | 0,76 | Apuesta | 10.00000000 | Pago | 7.60000000")
MULTI_LOST = ("2 Multi tramo | Perdida | Ocultar piernas | X | Ganador | 1,50 | Lun, 31 Ago | 11:30 | A | B | 0 | 4 | Y | Ganador | 2,00 | Lun, 31 Ago | 14:00 | C | D | 0 | 1 | "
              "Cuotas | 3,00 | Apuesta | 10.00000000 | Pago | 0.00000000")
SINGLE_ML_LOST = "Foo, Bar | Ganador | Perdida | Mié, 09 Sept | 18:30 | Foo, Bar | Baz, Qux | 0 | 2 | Cuotas | 1,70 | Apuesta | 30.00000000 | Pago | 0.00000000"
SINGLE_ML_WON = "Foo, Bar | Ganador | Ganador | Mié, 09 Sept | 18:30 | Foo, Bar | Baz, Qux | 2 | 0 | Cuotas | 1,70 | Apuesta | 30.00000000 | Pago | 51.00000000"
SGM = ("Multi apuesta del mismo partido (3 tramos) | Retirado | Ocultar piernas | X | Ganador | 1,50 | Lun, 31 Ago | 11:30 | A | B | 0 | 4 | Cuotas | 0,50 | Apuesta | 10.00000000 | Pago | 5.00000000")


def row(txt, typ, legs, odds, stake, pay, status, date="2026-09-09"):
    return {"type": typ, "legs": legs, "odds": odds, "stake": stake, "payout": pay, "status": status, "date": date, "dow": "Wed", "sport": "other", "txt": txt}


# ── stake_history ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_num_handles_both_locales():
    """_num turned the en-locale '15,205.79' into 15.20579."""
    assert sh._num("1,45") == 1.45
    assert sh._num("15.205,79") == 15205.79
    assert sh._num("15,205.79") == 15205.79
    assert sh._num("1.45") == 1.45
    assert sh._num("1.234.567") == 1234567.0


def test_status_of_a_losing_single_on_the_ganador_market():
    """The market of a moneyline is itself called 'Ganador': a lost single was labelled 'Ganador' (16 of 1,032 real rows)."""
    assert sh.parse_bet(SINGLE_ML_LOST, ref=dt.date(2026, 11, 22))["status"] == "Perdida"
    assert sh.parse_bet(SINGLE_ML_WON, ref=dt.date(2026, 11, 22))["status"] == "Ganador"


def test_status_of_multis_reads_the_header():
    assert sh.parse_bet(MULTI_CASHOUT, ref=dt.date(2026, 11, 22))["status"] == "Retirado"
    assert sh.parse_bet(MULTI_LOST, ref=dt.date(2026, 11, 22))["status"] == "Perdida"
    assert sh.parse_bet(SGM, ref=dt.date(2026, 11, 22))["status"] == "Retirado"


def test_year_is_inferred_not_hardcoded():
    """year_hint was hard-coded 2026: a ticket settled 3 Jan 2027 was dated 3 Jan 2026."""
    t = SINGLE_ML_LOST.replace("Mié, 09 Sept", "Dom, 03 Ene")
    assert sh.parse_bet(t, ref=dt.date(2027, 1, 5))["date"] == "2027-01-03"
    assert sh.parse_bet(t.replace("03 Ene", "30 Dic"), ref=dt.date(2027, 1, 5))["date"] == "2026-12-30"     # newest ticket cannot be 11 months ahead
    assert sh.parse_bet(t, year_hint=2026)["date"] == "2026-01-03"                                          # explicit hint still honoured


def test_ticket_straddling_new_year_uses_both_years():
    t = MULTI_LOST.replace("Lun, 31 Ago", "Jue, 31 Dic", 1).replace("Lun, 31 Ago", "Sáb, 02 Ene", 1)
    r = sh.parse_bet(t, ref=dt.date(2027, 1, 5))
    assert r["date"] == "2027-01-02" and r["first_leg_date"] == "2026-12-31"


def test_parse_walks_year_down_a_newest_first_dump(tmp_path):
    texts = [SINGLE_ML_LOST.replace("Mié, 09 Sept", "Dom, 03 Ene"), SINGLE_ML_WON.replace("Mié, 09 Sept", "Mar, 20 Oct").replace("Foo", "Aaa"),
             SINGLE_ML_LOST.replace("Mié, 09 Sept", "Sáb, 10 Ene").replace("Foo", "Bbb")]
    dump = tmp_path / "d.json"; dump.write_text(json.dumps([{"page": 1, "txt": t} for t in texts]))
    df = sh.parse(dump, out=tmp_path / "bets.csv", ref=dt.date(2027, 1, 5))
    assert df.date.tolist() == ["2027-01-03", "2026-10-20", "2026-01-10"]      # Jan 2027 -> Oct 2026 -> back into Jan 2026
    assert (tmp_path / "bets.csv").exists()


def test_ticket_odds_of_cashouts_are_the_placed_odds():
    """Cuotas = payout/stake for a cashed-out ticket (0.76): it was banded '<1.5' (chalk) instead of by the 2.90 it was placed at."""
    df = pd.DataFrame([row(MULTI_CASHOUT, "multi", 2, 0.76, 10, 7.6, "Retirado"), row(MULTI_LOST, "multi", 2, 3.0, 10, 0, "Perdida"),
                       row(SINGLE_ML_LOST, "single", 1, 1.70, 30, 0, "Perdida"), row(SINGLE_ML_LOST, "single", 1, 0.5, 30, 15, "Retirado"),
                       row(SGM, "sgm", 3, 0.5, 10, 5, "Retirado")])
    o = sh.ticket_odds(df).tolist()
    assert o[0] == pytest.approx(2.90)       # 1.45 * 2.00
    assert o[1] == 3.0                       # untouched
    assert o[2] == 1.70
    assert np.isnan(o[3]) and np.isnan(o[4])  # cash-out of a single / SGM: placed odds unknowable -> excluded, not chalk


# ── stake_pnl ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_roi_of_an_empty_period_does_not_crash():
    """round(nan) raised ValueError: the whole report died on a Monday morning (empty 'this week')."""
    r = sp.roi(pd.DataFrame({"stake": [], "payout": []}))
    assert r["n"] == 0 and np.isnan(r["aciertos%"]) and np.isnan(r["ROI%"])


def test_hit_means_the_ticket_returned_more_than_staked():
    """payout > 0 counted voids and 25c cash-outs as wins."""
    d = pd.DataFrame({"stake": [10, 10, 10, 10], "payout": [0, 10, 3, 25]})
    assert sp.roi(d)["aciertos%"] == 25


def test_odds_bands_are_half_open_like_the_linter():
    """pd.cut right-closed put the commonest price, exactly 2.00, in '1.5-2' here and in the 2-3 band in slip_linter."""
    d = pd.DataFrame({"odds": [1.5, 2.0, 3.0, 5.0], "legs": [1, 1, 1, 1], "txt": ["x"] * 4, "type": ["single"] * 4, "status": ["Perdida"] * 4})
    assert sp.add_bands(d).banda.astype(str).tolist() == ["1.5-2", "2-3", "3-5", "5-10"]


def _synthetic_csv(path):
    rows = []
    for i in range(30):
        day = dt.date(2026, 10, 1) + dt.timedelta(days=i)
        r = row(SINGLE_ML_LOST.replace("Mié, 09 Sept", f"Jue, {day.day:02d} Oct"), "single", 1, 2.0, 10, 20 if i % 3 == 0 else 0, "Ganador" if i % 3 == 0 else "Perdida", day.isoformat())
        r["dow"] = sh.DOW[day.weekday()]; r["first_leg_date"] = day.isoformat()
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_report_survives_an_asof_with_no_bets_this_week_and_ignores_future_bets(tmp_path, capsys, monkeypatch):
    _synthetic_csv(tmp_path / "bets.csv"); (tmp_path / "data").mkdir()
    monkeypatch.setattr(sp, "CSV", tmp_path / "bets.csv"); monkeypatch.setattr(sp, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["stake_pnl", "--asof", "2026-11-09"])     # a Monday, after the last bet (Oct 30): empty week
    sp.main()
    out = capsys.readouterr().out
    assert "Esta semana (lun-hoy)" in out and "30 apuestas cerradas" in out
    monkeypatch.setattr(sys, "argv", ["stake_pnl", "--asof", "2026-10-10"])     # bets AFTER the as-of date must not leak into any period
    sp.main()
    out = capsys.readouterr().out
    assert "10 apuestas cerradas" in out
    assert json.loads((tmp_path / "data" / "stake_pnl.json").read_text())["periods"]["Lifetime"]["n"] == 10


# ── slip_linter day/leak guard ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_history_sport_is_month_gated():
    """stake_history's raw `sport` column has no month gating: Cardinals in June (MLB) were 'NFL', Cardinals in October with yardage props are NFL."""
    df = pd.DataFrame([{"txt": "Cardinals | Hits | 1,50 | Mar, 09 Jun", "date": "2026-06-09", "sport": "NFL"},
                       {"txt": "Cardinals | Yardas de pase | 1,90 | Dom, 11 Oct", "date": "2026-10-11", "sport": "other"}])
    out = sl._normalize_sport(df)
    assert out.sport.tolist() == ["MLB", "NFL"]


def test_cashouts_do_not_pollute_the_chalk_odds_band():
    """40 cash-outs (Cuotas 0.3) made 'ticket odds <1.5' look like a -70% band; they were parlays placed at 3-10x. Band by PLACED odds."""
    rows = [row(MULTI_CASHOUT, "multi", 2, 0.3, 10, 3, "Retirado", f"2026-10-{(i % 28) + 1:02d}") for i in range(40)]
    rows += [row(SINGLE_ML_WON, "single", 1, 1.3, 10, 13, "Ganador", "2026-10-15") for _ in range(10)]
    warn = sl._leak_rules({"odds": 1.3}, pd.DataFrame(rows))
    assert not any("ticket odds" in w for w in warn)


def test_hit_rate_in_warnings_ignores_voids():
    """20 voided tickets (payout == stake) were reported as a 50% hit rate."""
    df = pd.DataFrame({"date": ["2026-10-01"] * 40, "stake": [10.0] * 20 + [10.0] * 20, "payout": [10.0] * 20 + [0.0] * 20, "odds": [2.5] * 40, "legs": [2] * 40, "type": ["multi"] * 40,
                       "txt": ["x"] * 40, "status": ["Perdida"] * 40})
    warn = sl._leak_rules({"odds": 2.5}, df)
    assert warn and "only 0% hit" in warn[0]


# ── ticket_parser ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_parser_reads_thousands_dots():
    """'Pago 15.205,79' raised ValueError inside the try and silently left payout None; a 1.234,56 price never matched ODDS."""
    assert tp._f("15.205,79") == 15205.79 and tp._f("127.57") == 127.57 and tp._f("1,59") == 1.59
    assert tp.ODDS.match("1.234,56") and tp.ODDS.match("1,59") and not tp.ODDS.match("47.5")
    txt = "Apuesta\n10.0000\nPago\n15.205,79\nCuotas\n1.520,57\n"
    p = tp.parse(txt)
    assert p["stake"] == 10.0 and p["payout"] == 15205.79 and p["cuotas"] == 1520.57


def test_date_iso_follows_the_calendar_not_2026():
    """date_iso defaulted to year=2026: every January-2027 playoff ticket asked ESPN for the wrong season."""
    assert tp.date_iso("Sáb, 2 Ene", today=dt.date(2026, 12, 28)) == "2027-01-02"
    assert tp.date_iso("Dom, 11 Oct", today=dt.date(2026, 11, 22)) == "2026-10-11"
    assert tp.date_iso("Mar, 11 Feb", today=dt.date(2026, 11, 22)) == "2026-02-11"
    assert tp.date_iso("Dom, 11 Oct", 2025) == "2025-10-11"
    assert tp.date_iso(None) is None and tp.date_iso("sin fecha") is None


# ── nfl_ticket / nfl_board / stake_board_ev ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
nt = pytest.importorskip("nfl_ticket")
lm = pytest.importorskip("line_model_service")
if lm._nfl_v2() is None:                                   # pragma: no cover
    pytest.skip("line_model_nfl_v2.json missing", allow_module_level=True)


@pytest.fixture
def one_game(monkeypatch):
    """ESPN gives AAA (home) -3.0; no simulator -> pure market path."""
    monkeypatch.setattr(nt, "espn_lines", lambda: {("AAA", "BBB"): {"home_spread": -3.0, "total": 44.0, "state": "pre", "kickoff": "x", "event_id": "1"}})
    monkeypatch.setattr(nt.ns, "simulate_matchup", lambda *a, **k: {"status": "ERR"})
    return monkeypatch


def leg(team, kind, line, odds, home="AAA", opp="BBB"):
    return {"team": team, "opp": opp if team == home else home, "home": home, "kind": kind, "line": line, "odds": odds}


def test_cover_probs_split_win_and_push_and_fair_odds():
    pmf = {-4: 0.2, -3: 0.1, 0: 0.2, 3: 0.2, 4: 0.3}                    # home margin
    w, p = nt.cover_probs(pmf, True, -3.0)                               # home gives 3: wins only by 4+, pushes at +3
    assert (w, p) == pytest.approx((0.3, 0.2))
    assert nt.cover_prob(pmf, True, -3.0) == pytest.approx(0.4)          # the old half-push number
    assert nt.fair_odds(0.3, 0.2) == 2.67                                # old 1/0.4 = 2.50 underestimated the fair price by 6.7%
    assert nt.cover_probs(pmf, True, None) == pytest.approx((0.5 + 0.5 * 0.2, 0.0))   # ML: a tie splits 50/50, no refund


def test_integer_line_ev_pays_the_push_back(one_game):
    r = nt.analyze([leg("AAA", "spread", -3.0, 2.10)], 10.0, 21.0)["piernas"][0]
    mk = nt.market_pmf(-3.0)
    w, p = nt.cover_probs(mk, True, -3.0)
    assert p > 0.05                                                      # -3 is the key number
    assert r["ev_por_$1"] == pytest.approx(w * 2.10 + p - 1, abs=1e-4)
    assert r["ev_por_$1"] != pytest.approx((w + 0.5 * p) * 2.10 - 1, abs=1e-4)     # not the half-win approximation
    assert r["escalera_misma_pierna"]["-3"]["cuota_justa"] == pytest.approx((1 - p) / w, abs=0.01)


def test_moneyline_probabilities_of_both_sides_sum_to_one(one_game):
    """Platt (b != 0) was applied to the AWAY probability directly: home + away ML summed to ~0.989, the dog's win prob was understated ~6% relative."""
    home = nt.analyze([leg("AAA", "ml", None, 1.5)], 10.0, 15.0)["piernas"][0]["p_final"]
    away = nt.analyze([leg("BBB", "ml", None, 2.6)], 10.0, 26.0)["piernas"][0]["p_final"]
    assert home + away == pytest.approx(1.0, abs=2e-4)


def test_no_line_and_no_sim_is_reported_not_a_crash(monkeypatch):
    """p = None -> round(None) TypeError when ESPN dropped the line (game in progress) and the simulator failed."""
    monkeypatch.setattr(nt, "espn_lines", lambda: {})
    monkeypatch.setattr(nt.ns, "simulate_matchup", lambda *a, **k: {"status": "ERR"})
    out = nt.analyze([leg("AAA", "spread", -3.0, 1.9)], 10.0, 19.0)
    assert out["status"] == "SIN_PROBABILIDAD"


def test_same_game_legs_are_not_multiplied_as_independent(one_game):
    """ML + spread of the same favourite: the joint is P(win by 4+) = the spread alone, not P(ML) * P(spread)."""
    out = nt.analyze([leg("AAA", "ml", None, 1.5), leg("AAA", "spread", -3.5, 1.9)], 10.0, 28.5)
    assert "aviso_mismo_juego" in out
    mk = nt.market_pmf(-3.0)
    p_cover = sum(p for m, p in mk.items() if m - 3.5 > 0)
    assert out["P_gana_ticket"] == pytest.approx(p_cover, abs=1e-3)
    p_ml = sum(p for m, p in mk.items() if m > 0)
    assert out["P_gana_ticket"] > p_ml * p_cover + 0.01


def test_espn_details_without_a_number_do_not_break_the_board(monkeypatch):
    import io
    ev = {"id": "1", "date": "d", "status": {"type": {"state": "pre"}},
          "competitions": [{"competitors": [{"homeAway": "home", "team": {"abbreviation": "KC"}}, {"homeAway": "away", "team": {"abbreviation": "DEN"}}],
                            "odds": [{"details": "PK", "overUnder": 44.5}]}]}
    monkeypatch.setattr(nt.urllib.request, "urlopen", lambda *a, **k: io.StringIO(json.dumps({"events": [ev]})))
    out = nt.espn_lines()
    assert list(out.values())[0]["home_spread"] is None


def test_board_sheet_uses_the_same_weight_and_exact_fair_odds():
    import nfl_board as nb
    g = nb.game_sheet("AAA", "BBB", -3.0, 44.0, sim_pmf={-30: 1.0})     # an absurd simulator must not move anything at W_SIM = 0
    ref = nb.game_sheet("AAA", "BBB", -3.0, 44.0)
    assert nt.W_SIM == 0.0 and g["spreads"] == ref["spreads"]
    row3 = next(r for r in g["spreads"] if r["local"] == "AAA -3")
    w, p = nt.cover_probs(nt.market_pmf(-3.0), True, -3.0)
    assert row3["cuota_justa_local"] == pytest.approx((1 - p) / w, abs=0.01)


def test_stake_board_ev_ev_is_push_aware_and_sim_weight_is_shared(monkeypatch):
    import stake_board_ev as sb
    monkeypatch.setattr(sb.nt, "espn_lines", lambda: {("AAA", "BBB"): {"home_spread": -3.0, "total": 44.0, "state": "pre", "kickoff": "x", "event_id": "1"}})
    monkeypatch.setattr(sb.ns, "simulate_matchup", lambda *a, **k: {"status": "OK", "margin_pmf": {"25": 1.0}, "qbs": {}})     # absurd sim: ignored at W_SIM = 0
    monkeypatch.setattr(sb.ns, "team_code", lambda t: t)
    board = "Ganador (incl. prórroga)\nAAA\n1,70\nBBB\n2,20\nHándicap (incl. prórroga)\nAAA\nBBB\n-3\n2,10\n3\n1,75\n"
    info = sb.analyze_text(board)
    assert info["status"] == "OK"
    mk = nt.market_pmf(-3.0)
    w, p = nt.cover_probs(mk, True, -3.0)
    hc = next(r for r in info["lineas"] if r["mercado"] == "Handicap" and r["seleccion"] == "AAA -3")
    assert hc["EV_pct"] == pytest.approx(100 * (w * 2.10 + p - 1), abs=0.06)
    assert hc["cuota_justa"] == pytest.approx((1 - p) / w, abs=0.01)
    assert sb._o("1.234,56") == 1234.56 and sb.ODDS.match("1.234,56")


# ── stake_props_ev ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_prop_line_pushes_are_refunded_not_half_won():
    import stake_props_ev as pe
    x = np.random.default_rng(3).poisson(5.0, 40000).astype(float)       # receptions-like: P(x == 5) ~ 17.5%
    xa, f = pe.price_line(x, 5.0, 1.95, 1.95, np.random.default_rng(11))
    po, pp, pu = pe.ou_probs(xa, 5.0)
    assert 0.12 < pp < 0.2
    assert f["EV_over_pct"] == pytest.approx(100 * (po * 1.95 + pp - 1), abs=0.06)
    assert po / (1 - pp) == pytest.approx(0.5, abs=0.03)                 # market 1.95/1.95 is conditional on no push -> P(over | no push) ~ 0.5 after the blend
    assert f["cuota_justa_over"] == pytest.approx((1 - pp) / po, abs=0.01)


def test_prop_half_line_is_unchanged_by_the_push_logic():
    """On x.5 lines the refactor must reproduce the old arithmetic exactly."""
    import stake_props_ev as pe
    x = np.random.default_rng(4).poisson(5.0, 40000).astype(float)
    p_bl = pe.W_MODEL * float(np.mean(x > 5.5)) + (1 - pe.W_MODEL) * pe.devig2(1.9, 1.95)
    xa, f = pe.price_line(x, 5.5, 1.9, 1.95, np.random.default_rng(11))
    assert np.array_equal(xa, pe.anchor(x.astype(float), 5.5, p_bl, np.random.default_rng(11)))      # same anchored array as the pre-audit code
    po = float(np.mean(xa > 5.5))
    assert f["P_over"] == round(po, 4) and f["P_under"] == round(1 - po, 4) and f["P_push"] == 0.0
    assert f["EV_over_pct"] == round(100 * (po * 1.9 - 1), 1) and f["EV_under_pct"] == round(100 * ((1 - po) * 1.95 - 1), 1)


def test_prop_parser_reads_thousands_odds():
    import stake_props_ev as pe
    txt = "Josh Allen (QB)\nYardas por pases\nÚltimos 5: 250 / 260\n250\n260\n267.5\nSobre\n1,87\nDebajo\n1.234,00\n"
    out = pe.parse_props(txt)
    assert out and out[0]["over"] == 1.87 and out[0]["under"] == 1234.0


# ── bank_builder ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_two_way_best_price_accepts_american():
    """The anchor used price_to_decimal but the BEST price was used raw: an American +150 became decimal 150 (EV +5000%), -200 became -200."""
    import bank_builder as bb
    g = {"name": "A v B", "home": "A", "away": "B", "pinnacle": [-110, -110], "best": [150, -200]}
    c = {x["selection"]: x for x in bb.candidates_from_2way([g], "basketball_nba")}
    assert c["A ML"]["decimal"] == pytest.approx(2.5) and c["B ML"]["decimal"] == pytest.approx(1.5)


def test_build_tickets_reads_the_history_once(monkeypatch):
    import bank_builder as bb
    calls = []
    real = bb._history_rois
    monkeypatch.setattr(bb, "_history_rois", lambda: calls.append(1) or real())
    monkeypatch.setattr(bb.gate, "allows_standalone", lambda s: True)
    board = [{"match": f"M{i}", "selection": f"S{i}", "decimal": 1.45 + 0.01 * i, "prob": 0.72} for i in range(8)]
    out = bb.build_tickets(board)
    assert out["tickets"] and len(calls) == 1


# ── refresh_all / data_freshness / predictor_audit ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_refresh_downloads_have_a_timeout(monkeypatch, tmp_path):
    """urlretrieve has no timeout: one stalled connection froze the job forever holding the flock (every later run exits 'otra corrida en curso')."""
    import io
    import refresh_all as ra
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return io.BytesIO(b"hello")

    monkeypatch.setattr(ra.urllib.request, "urlopen", fake_urlopen)
    ra._download("http://x/y", tmp_path / "f", timeout=7)
    assert seen["timeout"] == 7 and (tmp_path / "f").read_bytes() == b"hello"


def test_refresh_policy_includes_missing_and_throttles_preseason():
    import refresh_all as ra
    assert ra.should_refresh({"status": "STALE"}) and ra.should_refresh({"status": "MISSING"})
    assert not ra.should_refresh({"status": "OK"}) and not ra.should_refresh({"status": "OFFSEASON"}, force=True)
    assert ra.should_refresh({"status": "OK"}, force=True)
    assert not ra.should_refresh({"status": "SEASON_BOUNDARY", "pre_season": True, "age_days": 0})       # cannot clear before the season: do not retrain every 6 h
    assert ra.should_refresh({"status": "SEASON_BOUNDARY", "pre_season": True, "age_days": 3})
    assert ra.should_refresh({"status": "SEASON_BOUNDARY", "pre_season": False, "age_days": 0})          # in-season: a refit after the start clears it


def test_freshness_failure_does_not_abort_the_run(monkeypatch):
    import refresh_all as ra
    monkeypatch.setattr(ra, "freshness", lambda: (_ for _ in ()).throw(ValueError("bad json")))
    sports, err = ra.safe_freshness()
    assert sports == {} and "bad json" in err


def test_data_freshness_marks_preseason_boundary():
    import data_freshness as df
    st = df.status_for("nfl", dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc), dt.date(2026, 8, 20))      # 15 days before the Sept 4 start
    assert st["status"] == "SEASON_BOUNDARY" and st["pre_season"] is True
    st = df.status_for("nfl", dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc), dt.date(2026, 9, 20))
    assert st["status"] == "SEASON_BOUNDARY" and st["pre_season"] is False


def test_predictor_audit_does_not_depend_on_a_worktree(tmp_path):
    import predictor_audit as pa
    assert pa.wf_dir().name == "data" and pa.wf_dir().parent == pa.ROOT
    with pytest.raises(FileNotFoundError):
        pa.wf_dir((tmp_path,))
    assert len(pa.walk_forward()) == 6
