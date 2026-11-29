"""/tmp is wiped on reboot: the forward test must still run from its own ledger."""
import forward_tests as ft


def test_missing_study_files_do_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "KG", tmp_path)               # empty dir = after a reboot
    assert ft.hist_starters() == {}                        # only same-season games count, and those come from the ledger


def test_domes_come_from_the_ledger_when_the_study_file_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "KG", tmp_path)
    games = {"1": {"home": "Detroit Lions", "indoor": True}, "2": {"home": "Chicago Bears", "indoor": False}}
    assert ft.indoor_home_teams(games) == {"Detroit Lions"}
