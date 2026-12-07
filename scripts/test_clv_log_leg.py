"""Tests for clv_log_leg.py - validates a leg typed from a phone and appends it in the schema clv_report.py reads. Offline."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import clv_log_leg as cl


def test_valid_leg_is_appended_with_the_schema_clv_report_reads(tmp_path):
    log = tmp_path / "stake_price_log.jsonl"
    row = cl.append_leg(log, sport="nfl", leg="DEN -2.5", game="PHI @ DEN", odds="1.43", p_fair="0.55")
    assert row["leg"] == "DEN -2.5" and row["game"] == "PHI @ DEN" and row["odds"] == 1.43 and row["p_fair"] == 0.55
    df = pd.read_json(log, lines=True)
    assert {"ts", "sport", "leg", "game", "odds", "p_fair", "market_home_spread"} <= set(df.columns)


def test_missing_p_fair_is_written_as_null_not_dropped(tmp_path):
    log = tmp_path / "log.jsonl"
    cl.append_leg(log, sport="nfl", leg="KC +3", game="BUF @ KC", odds="1.9", p_fair="")
    assert json.loads(log.read_text())["p_fair"] is None


def test_second_leg_is_appended_not_overwritten(tmp_path):
    log = tmp_path / "log.jsonl"
    cl.append_leg(log, sport="nfl", leg="DEN -2.5", game="PHI @ DEN", odds="1.43", p_fair="")
    cl.append_leg(log, sport="nfl", leg="BOS -6.5", game="NYK @ BOS", odds="1.39", p_fair="")
    assert len(log.read_text().strip().splitlines()) == 2


@pytest.mark.parametrize("leg", ["DEN", "DEN -2.5; rm -rf /", "den -2.5", "DEN  -2.5x", "-2.5", "", "DEN -2.5\nKC +3", "DEN -2,5"])
def test_rejects_malformed_leg(tmp_path, leg):
    with pytest.raises(ValueError):
        cl.append_leg(tmp_path / "l.jsonl", sport="nfl", leg=leg, game="PHI @ DEN", odds="1.4", p_fair="")


@pytest.mark.parametrize("game", ["PHI DEN", "PHI @", "phi @ den", "PHI @ DEN; ls", "", "PHI @ DEN\nx"])
def test_rejects_malformed_game(tmp_path, game):
    with pytest.raises(ValueError):
        cl.append_leg(tmp_path / "l.jsonl", sport="nfl", leg="DEN -2.5", game=game, odds="1.4", p_fair="")


@pytest.mark.parametrize("odds", ["", "abc", "1.0", "0.5", "-110", "1001", "nan", "inf"])
def test_rejects_implausible_odds(tmp_path, odds):
    with pytest.raises(ValueError):
        cl.append_leg(tmp_path / "l.jsonl", sport="nfl", leg="DEN -2.5", game="PHI @ DEN", odds=odds, p_fair="")


@pytest.mark.parametrize("p", ["0", "1", "1.2", "-0.1", "abc", "nan"])
def test_rejects_p_fair_outside_open_unit_interval(tmp_path, p):
    with pytest.raises(ValueError):
        cl.append_leg(tmp_path / "l.jsonl", sport="nfl", leg="DEN -2.5", game="PHI @ DEN", odds="1.4", p_fair=p)


def test_rejects_sport_the_report_does_not_grade(tmp_path):
    with pytest.raises(ValueError):
        cl.append_leg(tmp_path / "l.jsonl", sport="tenis", leg="DEN -2.5", game="PHI @ DEN", odds="1.4", p_fair="")


def test_rejected_leg_leaves_no_file(tmp_path):
    log = tmp_path / "l.jsonl"
    with pytest.raises(ValueError):
        cl.append_leg(log, sport="nfl", leg="bad", game="PHI @ DEN", odds="1.4", p_fair="")
    assert not log.exists()
