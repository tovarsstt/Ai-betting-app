"""A book quoting a DIFFERENT line is a different bet. Real case 2026-11-29: 16 books quoted Toulouse team total over 0.5 at ~1.40 and one book
quoted over 1.5 at 2.75 — the scanner called that a STRONG +29.5 point edge."""
import line_shop as ls
import linemate as lmt


def _side(dec, value):
    return {"current": {"odds": {"decimal": dec}, "value": value}}


def _trend():
    same = {f"book{i}": {"over": _side(1.40, 0.5), "under": _side(2.75, 0.5)} for i in range(5)}
    other_line = {"fanatics": {"over": _side(2.75, 1.5), "under": _side(1.37, 1.5)}}
    return {"gameId": "g", "outcome": "over", "line": 0.5, "market": {"name": "TEAM_TOTAL", "books": {**same, **other_line}}}


def test_a_different_line_is_not_an_edge():
    assert ls.scan_market(_trend()) is None


def test_a_real_outlier_on_the_same_line_is_still_found():
    t = _trend()
    t["market"]["books"]["soft"] = {"over": _side(1.62, 0.5), "under": _side(2.30, 0.5)}
    row = ls.scan_market(t)
    assert row["best_book"] == "soft" and row["books_compared"] == 6


def test_best_price_in_trends_ignores_other_lines(monkeypatch):
    monkeypatch.setattr(lmt, "trends_raw", lambda lg: [_trend()])
    monkeypatch.setattr(lmt, "_get", lambda *a, **k: [_trend()])
    row = lmt.trends("ligue1")[0]
    assert row["best_decimal"] == 1.40 and row["best_book"] != "fanatics"
