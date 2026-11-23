#!/usr/bin/env python3
"""Tests for bank_builder.py — the 3-5x growth-lane ticket constructor."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import bank_builder as bb
import model_gate as mg


def leg(match, sel, dec, prob):
    return {"match": match, "selection": sel, "decimal": dec, "prob": prob}


# A realistic board: chalk MLs + a strong total across different matches.
# Every prob clears the implied prob of its price (model edge = +EV leg).
BOARD = [
    leg("Brasil v Chile", "Brasil ML", 1.45, 0.70),
    leg("Francia v Peru", "Francia ML", 1.48, 0.68),
    leg("Alemania v Egipto", "Alemania ML", 1.42, 0.72),
    leg("Japon v Honduras", "Over 2.5", 1.85, 0.58),
]


def test_builds_ticket_in_target_lane():
    out = bb.build_tickets(BOARD)
    assert out["tickets"], "board has valid combos — must build"
    t = out["tickets"][0]
    assert 2 <= len(t["legs"]) <= 3
    assert bb.TARGET_MIN <= t["combined"] <= bb.TARGET_MAX
    assert t["lane"] == "target"


def test_never_two_legs_same_match():
    board = BOARD + [leg("Brasil v Chile", "Over 2.5", 1.80, 0.59)]
    out = bb.build_tickets(board)
    for t in out["tickets"]:
        matches = [l["match"] for l in t["legs"]]
        assert len(matches) == len(set(matches))


def test_prob_floor_excludes_weak_legs():
    board = BOARD + [leg("Suiza v Argelia", "BTTS Yes", 2.10, 0.50)]
    out = bb.build_tickets(board)
    for t in out["tickets"]:
        for l in t["legs"]:
            assert l["prob"] >= bb.MIN_LEG_PROB


def test_negative_ev_legs_excluded():
    # 0.60 prob at 1.40 => EV -16% — a probable event priced badly is still a leak
    board = BOARD + [leg("Italia v Ghana", "Italia ML", 1.40, 0.60)]
    out = bb.build_tickets(board)
    for t in out["tickets"]:
        assert all(l["selection"] != "Italia ML" for l in t["legs"])


def test_ranked_by_joint_prob_first():
    out = bb.build_tickets(BOARD)
    probs = [t["joint_prob"] for t in out["tickets"]]
    assert probs == sorted(probs, reverse=True)


def test_returned_tickets_share_no_legs():
    # Jodar rule: one leg cloned into 2 slips = one bet bought twice
    out = bb.build_tickets(BOARD, n_tickets=3)
    seen = set()
    for t in out["tickets"]:
        for l in t["legs"]:
            key = (l["match"], l["selection"])
            assert key not in seen
            seen.add(key)


def test_fallback_pattern_lane_flagged():
    # only two chalk legs available: combined 1.45*1.48 = 2.15 — below even
    # pattern lane; add one soft fav so 2.3-6.0 is reachable but 3.0-5.0 is not
    board = [
        leg("Brasil v Chile", "Brasil ML", 1.45, 0.70),
        leg("Japon v Honduras", "Over 2.5", 1.85, 0.58),
    ]
    out = bb.build_tickets(board)
    assert out["tickets"], "2.68 combined sits in the proven 2.3-6.0 pattern lane"
    assert out["tickets"][0]["lane"] == "pattern"


def test_empty_board_is_a_pass():
    out = bb.build_tickets([])
    assert out["tickets"] == []
    assert out["pass"] is True


def test_ticket_ev_is_joint_prob_math():
    out = bb.build_tickets(BOARD)
    t = out["tickets"][0]
    assert math.isclose(t["ev_pct"], round((t["joint_prob"] * t["combined"] - 1) * 100, 1),
                        abs_tol=0.11)


def test_tickets_survive_slip_linter():
    out = bb.build_tickets(BOARD)
    for t in out["tickets"]:
        assert t["verdict"] == "ACCEPT"


# ── Strong singles: 1.75+ odds, high model prob, quarter-Kelly sized ─────────

SINGLES_BOARD = [
    leg("Brasil v Chile", "Brasil ML", 1.45, 0.70),      # great prob, pays too thin
    leg("Japon v Honduras", "Over 2.5", 1.85, 0.62),     # qualifies: EV +14.7%
    leg("Francia v Peru", "BTTS Yes", 1.90, 0.56),       # prob under 0.58 floor
    leg("Italia v Ghana", "Italia ML", 1.75, 0.59),      # EV +3.3% — edge too thin
    leg("Alemania v Egipto", "Under 3.5", 1.80, 0.60),   # qualifies: EV +8.0%
]


def test_strong_singles_gates():
    out = bb.strong_singles(SINGLES_BOARD)
    picks = {s["selection"] for s in out}
    assert picks == {"Over 2.5", "Under 3.5"}


def test_strong_singles_sorted_by_prob_first():
    out = bb.strong_singles(SINGLES_BOARD)
    probs = [s["prob"] for s in out]
    assert probs == sorted(probs, reverse=True)


def test_strong_singles_quarter_kelly_capped():
    out = bb.strong_singles(SINGLES_BOARD)
    for s in out:
        dec, p = s["decimal"], s["prob"]
        full_kelly = (p * dec - 1.0) / (dec - 1.0)
        expected = min(full_kelly * bb.KELLY_FRACTION * 100, bb.KELLY_CAP_PCT)
        # engine v2 may only shrink the stake (uncertainty-aware Kelly), never grow it, and never by more than a fifth here
        assert s["stake_pct"] <= round(expected, 2) + 0.011
        assert s["stake_pct"] >= 0.8 * round(expected, 2) - 0.011
        assert s["stake_pct"] <= bb.KELLY_CAP_PCT


def test_strong_singles_stake_usd_from_bankroll():
    out = bb.strong_singles(SINGLES_BOARD, bankroll=200.0)
    for s in out:
        assert math.isclose(s["stake_usd"], round(200.0 * s["stake_pct"] / 100, 2), abs_tol=0.011)


def test_strong_singles_empty_board():
    assert bb.strong_singles([]) == []


def test_strong_singles_one_per_match():
    # Over 2.5 AND BTTS Yes of the SAME game as two "singles" = stacked
    # exposure on one game script — keep only the highest-prob one.
    board = [
        leg("Japon v Honduras", "Over 2.5", 1.85, 0.62),
        leg("Japon v Honduras", "BTTS Yes", 1.80, 0.60),
    ]
    out = bb.strong_singles(board)
    assert len(out) == 1
    assert out[0]["selection"] == "Over 2.5"


# ── Slate auto-feed: games in, day card out — no hand-built candidates ───────

GAME = {
    "name": "Brasil v Chile",
    "h2h": [1.45, 4.60, 8.00],
    "totals": [[2.5, 1.85, 1.95]],
    "btts": [1.90, 1.85],
    "dc_x2": 2.90,
}

# Ticket-building tests below exercise the LANE/EV/leg logic, not rule 30 — pin
# the gate to passing so they stay meaningful regardless of what the live
# market_validation.json currently says (soccer happens to be blocked today;
# see test_model_gate.py for the rule-30-specific coverage on this same path).
_PASSING_GATE = {"results": {"soccer_close": {
    "vs_market": {"model_brier": 0.50, "market_brier": 0.58},
    "betting": {"roi": 0.04}}}}


@pytest.fixture
def gate_passing(monkeypatch):
    monkeypatch.setattr(mg, "_load", lambda: _PASSING_GATE)


def test_candidates_from_slate_carry_real_prices():
    cands = bb.candidates_from_slate([GAME])
    by_sel = {c["selection"]: c for c in cands}
    assert by_sel["Home ML"]["decimal"] == 1.45     # book price, not invented
    assert by_sel["Over 2.5"]["decimal"] == 1.85
    for c in cands:
        assert c["match"] == "Brasil v Chile"
        assert 0.0 < c["prob"] < 1.0
        assert c["sport"] == "SOCCER"


def test_candidates_from_slate_carry_true_split_line_ev():
    """Regression: a .25/.75 asian total's EV averages two different integer-
    line win/loss distributions (_ev_total in scan_slate.py) — it is NOT equal
    to prob*decimal-1, because prob is P(under the exact fractional line), a
    different quantity. best_per_match used to recompute EV that way and
    silently show the wrong number for these lines. It must instead carry the
    real EV computed by scan_game through unchanged."""
    from scan_slate import scan_game
    game = {"name": "Samsunspor v Fenerbahce", "h2h": [3.20, 3.40, 2.10],
            "totals": [[2.5, 1.95, 1.90], [2.75, 1.99, 1.85]]}   # 2.5 = the half-line anchor, 2.75 = the split line under test
    raw_edges = {mkt: ev for mkt, ev, _prob, _price in scan_game(game)["edges"]}

    cands = bb.candidates_from_slate([game])
    row = bb.best_per_match(cands)[0]

    assert row["selection"] == "Under 2.75"           # only +EV option -> picked
    assert row["ev_pct"] == round(raw_edges["Under 2.75"] * 100, 1)
    # the naive prob*decimal-1 recompute the bug used gives a different (and
    # wrong) answer for this same row — pin the regression to the real gap.
    naive_ev_pct = round((row["prob"] * row["decimal"] - 1.0) * 100, 1)
    assert naive_ev_pct != row["ev_pct"]


def test_day_card_returns_tickets_and_singles(gate_passing):
    games = [
        {**GAME, "h2h": [1.30, 5.5, 12.0], "btts": [1.9, 1.95]},   # clear edge: power de-vig left the old fixture borderline (BTTS No 57.8% < 58% floor)
        {"name": "Francia v Peru", "h2h": [1.48, 4.40, 7.50], "totals": [[2.5, 1.88, 1.92]]},
        {"name": "Alemania v Egipto", "h2h": [1.42, 4.80, 8.50], "totals": []},
    ]
    card = bb.day_card(games, bankroll=200.0)
    assert "tickets" in card and "singles" in card
    assert card["singles"]                          # gate open -> board is live
    for s in card["singles"]:
        assert s["decimal"] >= bb.SINGLE_MIN_ODDS
        assert s["prob"] >= 0.58


# ── Stake-portable price floors: bet only if YOUR book's price >= min_odds ───

def test_single_min_odds_keeps_ev_floor():
    out = bb.strong_singles(SINGLES_BOARD)
    for s in out:
        # at exactly min_odds the bet still clears the +5% EV gate
        assert s["prob"] * s["min_odds"] - 1.0 >= bb.SINGLE_MIN_EV - 1e-9
        # floor is tight: one cent lower breaks the gate
        assert s["prob"] * (s["min_odds"] - 0.01) - 1.0 < bb.SINGLE_MIN_EV


def test_ticket_legs_and_combined_carry_min_odds():
    out = bb.build_tickets(BOARD)
    for t in out["tickets"]:
        for l in t["legs"]:
            assert l["min_odds"] * float(l["prob"]) >= 1.0 - 1e-9   # leg break-even
        assert t["min_combined"] * t["joint_prob"] >= 1.0 - 1e-9    # ticket break-even


# ── 2-way sports (NBA/NFL/MLB/NHL/tennis): sharp-anchored candidates ─────────

ODDS_API_EVENT = {  # exact the-odds-api /v4 event shape
    "home_team": "Lakers", "away_team": "Celtics",
    "commence_time": "2999-07-06T00:00:00Z",
    "bookmakers": [
        {"key": "pinnacle", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Lakers", "price": 1.50}, {"name": "Celtics", "price": 2.70}]}]},
        {"key": "draftkings", "markets": [{"key": "h2h", "outcomes": [
            {"name": "Lakers", "price": 1.57}, {"name": "Celtics", "price": 2.55}]}]},
    ],
}


def test_normalize_2way_event_anchors_pinnacle_and_takes_best_price():
    from scan_slate import normalize_2way_event
    g = normalize_2way_event(ODDS_API_EVENT)
    assert g["pinnacle"] == [1.50, 2.70]
    assert g["best"] == [1.57, 2.70]           # DK better on fav, pinnacle on dog
    assert g["best_books"] == ["draftkings", "pinnacle"]


def test_normalize_2way_event_no_pinnacle_no_candidate():
    from scan_slate import normalize_2way_event
    ev = {**ODDS_API_EVENT, "bookmakers": ODDS_API_EVENT["bookmakers"][1:]}
    assert normalize_2way_event(ev) is None    # no sharp anchor -> never guess


def test_candidates_from_2way_probs_and_prices():
    from scan_slate import normalize_2way_event
    g = normalize_2way_event(ODDS_API_EVENT)
    cands = bb.candidates_from_2way([g])
    by_sel = {c["selection"]: c for c in cands}
    lak = by_sel["Lakers ML"]
    assert lak["decimal"] == 1.57              # best price, not pinnacle's
    assert 0.62 < lak["prob"] < 0.66           # devigged pinnacle fair prob
    assert by_sel["Celtics ML"]["prob"] < 0.38
    assert math.isclose(lak["prob"] + by_sel["Celtics ML"]["prob"], 1.0, abs_tol=1e-9)


def test_day_card_2way_mode_runs_the_same_gates():
    from scan_slate import normalize_2way_event
    g = normalize_2way_event(ODDS_API_EVENT)
    card = bb.day_card([g], bankroll=200.0, mode="2way")
    assert "tickets" in card and "singles" in card
    for s in card["singles"]:
        assert s["prob"] >= 0.58 and s["decimal"] >= bb.SINGLE_MIN_ODDS


# ── Best-per-match: EVERY match gets an answer with an honest verdict ────────

PER_MATCH_BOARD = [
    # match A: clear +EV probable pick -> BET
    leg("Brasil v Chile", "Brasil ML", 1.52, 0.70),        # EV +6.4%
    leg("Brasil v Chile", "Over 2.5", 1.85, 0.50),         # worse: lower prob
    # match B: nothing positive -> least-bad shown as NO_BET
    leg("Suiza v Argelia", "Suiza ML", 1.30, 0.72),        # EV -6.4%
    leg("Suiza v Argelia", "Under 2.5", 1.70, 0.56),       # EV -4.8% (least bad)
    # match C: fair-priced probable -> LEAN
    leg("Japon v Honduras", "Japon ML", 1.65, 0.61),       # EV +0.65%
]


def test_every_match_gets_exactly_one_answer():
    out = bb.best_per_match(PER_MATCH_BOARD)
    assert sorted(m["match"] for m in out) == sorted(
        ["Brasil v Chile", "Suiza v Argelia", "Japon v Honduras"])


def test_verdicts_are_honest():
    v = {m["match"]: m["verdict"] for m in bb.best_per_match(PER_MATCH_BOARD)}
    assert v["Brasil v Chile"] == "BET"        # probable AND clears +2% gate
    assert v["Japon v Honduras"] == "LEAN"     # fair-ish, no real edge
    assert v["Suiza v Argelia"] == "NO_BET"    # everything -EV: shown, not bet


def test_no_bet_row_shows_the_flip_price():
    row = next(m for m in bb.best_per_match(PER_MATCH_BOARD)
               if m["match"] == "Suiza v Argelia")
    assert row["selection"] == "Under 2.5"     # least-bad option, max EV
    # floor = price where it becomes a BET; at floor the +2% gate clears
    assert row["prob"] * row["min_odds"] - 1.0 >= 0.02 - 1e-9


def test_bet_rows_prefer_win_prob_among_positive_ev():
    board = [
        leg("X v Y", "X ML", 1.55, 0.68),      # EV +5.4%, prob 68  <- money first
        leg("X v Y", "Over 2.5", 2.10, 0.51),  # EV +7.1%, prob 51
    ]
    row = bb.best_per_match(board)[0]
    assert row["selection"] == "X ML"


def test_day_card_includes_per_match():
    games = [{"name": "Brasil v Chile", "h2h": [1.45, 4.60, 8.00],
              "totals": [[2.5, 1.85, 1.95]]}]
    card = bb.day_card(games, bankroll=200.0)
    assert "per_match" in card
    assert len(card["per_match"]) == 1
    assert card["per_match"][0]["verdict"] in ("BET", "LEAN", "NO_BET")


# ── MLB model enrichment on day-card candidates (Jul 17 2026) ────────────────
def _mlb_game():
    return {"name": "Tampa Bay Rays @ Boston Red Sox",
            "home": "Boston Red Sox", "away": "Tampa Bay Rays",
            "pinnacle": (1.60, 2.40), "best": (1.65, 2.50)}


def test_mlb_candidates_carry_model_read(monkeypatch):
    monkeypatch.setattr(bb, "_mlb_model_read",
                        lambda g: {"home": 0.67, "away": 0.33,
                                   "starters": {"home": "Ace", "away": "Arm"}})
    cands = bb.candidates_from_2way([_mlb_game()], sport_key="baseball_mlb")
    home = next(c for c in cands if "Boston" in c["selection"])
    assert home["model_prob"] == 0.67
    assert home["starters"]["home"] == "Ace"
    # sharp anchor still prices the bet — prob untouched by the model
    assert abs(home["prob"] - (1 / 1.60) / (1 / 1.60 + 1 / 2.40)) < 0.01
    assert "model_warn" not in home                # model above sharp, no fade


def test_mlb_fade_flag_on_big_negative_delta(monkeypatch):
    monkeypatch.setattr(bb, "_mlb_model_read",
                        lambda g: {"home": 0.45, "away": 0.55,
                                   "starters": {"home": None, "away": None}})
    cands = bb.candidates_from_2way([_mlb_game()], sport_key="baseball_mlb")
    home = next(c for c in cands if "Boston" in c["selection"])
    assert home["model_delta"] <= bb.MLB_FADE_DELTA
    assert "fade signal" in home["model_warn"]


def test_non_mlb_sports_untouched_and_model_failure_safe(monkeypatch):
    cands = bb.candidates_from_2way([_mlb_game()], sport_key="basketball_nba")
    assert all("model_prob" not in c for c in cands)

    def boom(g):
        raise RuntimeError("model exploded")
    monkeypatch.setattr(bb, "_mlb_model_read", lambda g: None)
    cands = bb.candidates_from_2way([_mlb_game()], sport_key="baseball_mlb")
    assert len(cands) == 2 and all("model_prob" not in c for c in cands)


# ── Rule 16 data gate on the day card (added 2026-08-19) ───────────────────
# The card had its own verdict and consulted neither freshness nor league skill,
# so a fixture could read LEAN from /predict and a full BET here.

def _rows():
    return [{"match": "A vs B", "verdict": "BET", "prob": 0.62, "ev_pct": 4.0},
            {"match": "C vs D", "verdict": "LEAN", "prob": 0.55, "ev_pct": 0.5},
            {"match": "E vs F", "verdict": "NO_BET", "prob": 0.40, "ev_pct": -6.0}]


def test_season_boundary_downgrades_bet_to_lean(monkeypatch):
    monkeypatch.setattr(bb, "_freshness_flag", lambda s: "SEASON_BOUNDARY")
    out = bb.apply_data_gate(_rows(), "americanfootball_nfl")
    assert out[0]["verdict"] == "LEAN"
    assert "rule 16" in out[0]["data_gate"]
    assert "predate" in out[0]["data_gate"]


def test_stale_data_downgrades_bet(monkeypatch):
    monkeypatch.setattr(bb, "_freshness_flag", lambda s: "STALE")
    out = bb.apply_data_gate(_rows(), "mlb")
    assert out[0]["verdict"] == "LEAN"


def test_gate_never_upgrades_or_touches_no_bet(monkeypatch):
    monkeypatch.setattr(bb, "_freshness_flag", lambda s: "STALE")
    out = bb.apply_data_gate(_rows(), "mlb")
    assert out[1]["verdict"] == "LEAN"     # stays LEAN, not promoted
    assert out[2]["verdict"] == "NO_BET"   # untouched
    assert "data_gate" not in out[2]


def test_fresh_data_leaves_verdicts_alone(monkeypatch):
    monkeypatch.setattr(bb, "_freshness_flag", lambda s: None)
    out = bb.apply_data_gate(_rows(), "mlb")
    assert [r["verdict"] for r in out] == ["BET", "LEAN", "NO_BET"]
    assert all("data_gate" not in r for r in out)


def test_gate_does_not_mutate_the_input_rows(monkeypatch):
    monkeypatch.setattr(bb, "_freshness_flag", lambda s: "SEASON_BOUNDARY")
    rows = _rows()
    bb.apply_data_gate(rows, "nfl")
    assert rows[0]["verdict"] == "BET"     # immutability rule


def test_unknown_sport_key_is_inert():
    assert bb.apply_data_gate(_rows(), None) == _rows()
    assert bb.apply_data_gate(_rows(), "quidditch") == _rows()


# ── engine v2 wiring ────────────────────────────────────────────────────────────────
def test_2way_uses_power_devig_and_carries_spread():
    g = {"name": "A v B", "home": "A", "away": "B", "pinnacle": [1.25, 4.20], "best": [1.27, 4.40]}
    c = {x["selection"]: x for x in bb.candidates_from_2way([g], "tennis_atp")}
    prop = (1 / 1.25) / (1 / 1.25 + 1 / 4.20)
    assert c["A ML"]["devig"] == "power"
    assert c["A ML"]["prob"] > prop                        # power strips more vig from the longshot: favourite gains
    assert math.isclose(c["A ML"]["prob"] + c["B ML"]["prob"], 1.0, abs_tol=1e-9)
    assert c["A ML"]["prob_spread"] >= 0.01


def test_single_stake_never_exceeds_quarter_kelly_and_can_shrink():
    cands = [{"match": "M", "selection": "X", "decimal": 2.0, "prob": 0.62, "sport": "NBA"}]
    base = bb.strong_singles(cands)[0]["stake_pct"]
    wide = bb.strong_singles([{**cands[0], "prob_spread": 0.15}])[0]["stake_pct"]
    qk = min(((0.62 * 2.0 - 1) / 1.0) * bb.KELLY_FRACTION * 100, bb.KELLY_CAP_PCT)
    assert base <= qk + 1e-9
    assert wide <= base


def test_scan_game_uses_power_devig_and_sums_to_one():
    import scan_slate as ss
    r = ss.scan_game({"name": "A v B", "h2h": [1.50, 4.40, 6.50]})
    dv = r["devig"]
    assert dv["devig"] == "power"
    assert math.isclose(dv["home"] + dv["draw"] + dv["away"], 1.0, abs_tol=1e-9)
    assert dv["home"] > (1 / 1.5) / (1 / 1.5 + 1 / 4.4 + 1 / 6.5)     # favourite gains vs proportional


# ── live path hardening (mocked Odds-API payloads — never hits the network) ─────────
def _ev(home, away, commence, books):
    return {"home_team": home, "away_team": away, "commence_time": commence,
            "bookmakers": [{"key": k, "markets": [{"key": "h2h", "outcomes": [
                {"name": home, "price": h}, {"name": away, "price": a}]}]} for k, h, a in books]}


def test_started_games_are_dropped_from_live_slate():
    import scan_slate as ss
    from datetime import datetime, timezone, timedelta
    past = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fut = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    books = [("pinnacle", 1.80, 2.10), ("softbook", 1.95, 1.95)]
    assert ss.normalize_2way_event(_ev("A", "B", past, books)) is None
    assert ss.normalize_2way_event(_ev("A", "B", fut, books)) is not None
    assert ss.normalize_2way_event(_ev("A", "B", None, books)) is not None     # unknown time is kept, never silently dropped
    assert ss.is_upcoming("not-a-date")


def test_no_pinnacle_means_no_candidate():
    import scan_slate as ss
    assert ss.normalize_2way_event(_ev("A", "B", "2999-01-01T00:00:00Z", [("softbook", 1.9, 1.9)])) is None


def test_stale_outlier_price_is_flagged():
    g = {"name": "A v B", "home": "A", "away": "B", "pinnacle": [1.80, 2.10], "best": [2.40, 2.12]}   # +30% on A = stale quote
    c = {x["selection"]: x for x in bb.candidates_from_2way([g], "basketball_nba")}
    assert "price_check" in c["A ML"] and "VERIFY" in c["A ML"]["price_check"]
    assert "price_check" not in c["B ML"]


def test_quota_header_is_captured():
    import scan_slate as ss
    class R:  # minimal stand-in for an HTTP response
        headers = {"x-requests-remaining": "412", "x-requests-used": "88"}
    ss.LAST_QUOTA.clear(); ss._note_quota(R())
    assert ss.LAST_QUOTA == {"remaining": 412, "used": 88}


def test_totals_and_btts_need_a_total_anchor():
    import scan_slate as ss
    # 1X2 alone barely identifies the goal total (un-anchored fit put Over 2.5 at 45.0% vs 53.0% realised on 6,166 matches)
    r = ss.scan_game({"name": "A v B", "h2h": [1.45, 4.6, 8.0], "btts": [1.9, 1.85]})
    assert r["total_anchor"] is None
    assert not [e for e in r["edges"] if e[0].startswith(("Over", "Under", "BTTS"))]
    r = ss.scan_game({"name": "A v B", "h2h": [1.45, 4.6, 8.0], "btts": [1.9, 1.85], "totals": [[2.5, 1.85, 1.95]]})
    assert r["total_anchor"]["line"] == 2.5
    ov = {e[0]: e for e in r["edges"]}
    assert abs(ov["Over 2.5"][2] - r["total_anchor"]["p_over"]) < 0.003        # matrix reproduces the anchor price
    assert ov["Over 2.5"][1] < 0 and ov["Under 2.5"][1] < 0                    # no phantom edge on the anchor line itself
