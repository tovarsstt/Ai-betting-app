"""A sleeping Mac used to lose whole slates: --near only looked at the 4 hours before kickoff."""
import datetime as dt
import json

import prop_snapshots as ps

NOW = dt.datetime(2026, 11, 29, 12, 0, tzinfo=dt.timezone.utc)


def test_game_near_kickoff_is_always_captured():
    assert ps.wanted("g", NOW + dt.timedelta(hours=2), NOW, 4.0, {"g": NOW - dt.timedelta(minutes=30)})


def test_far_game_is_captured_when_not_seen_for_twelve_hours():
    ko = NOW + dt.timedelta(hours=30)
    assert ps.wanted("g", ko, NOW, 4.0, {})
    assert ps.wanted("g", ko, NOW, 4.0, {"g": NOW - dt.timedelta(hours=13)})
    assert not ps.wanted("g", ko, NOW, 4.0, {"g": NOW - dt.timedelta(hours=2)})


def test_started_game_is_never_captured():
    assert not ps.wanted("g", NOW - dt.timedelta(minutes=1), NOW, 4.0, {})


def test_last_seen_reads_the_newest_snapshot_per_event(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text("".join(json.dumps({"event": "g", "ts": t}) + "\n" for t in ("2026-11-29T01:00:00+00:00", "2026-11-29T09:00:00+00:00")))
    assert ps.last_seen(f)["g"] == dt.datetime(2026, 11, 29, 9, tzinfo=dt.timezone.utc)


def test_price_rows_keep_both_sides_at_the_same_line():
    books = {"a": {"over": {"current": {"value": 1.5, "odds": {"decimal": 2.1}}}, "under": {"current": {"value": 1.5, "odds": {"decimal": 1.7}}}},
             "b": {"over": {"current": {"value": 2.5, "odds": {"decimal": 3.9}}}, "under": {"current": {"value": 2.5, "odds": {"decimal": 1.2}}}}}
    trend = {"player": {"fullName": "P"}, "gameId": "x", "timestamp": "t", "line": 1.5, "market": {"name": "PASSING_TOUCHDOWNS", "books": books}}
    rows = ps.price_rows([trend], "2026-11-29T12:00:00+00:00")
    assert [(r["book"], r["over"], r["under"]) for r in rows] == [("a", 2.1, 1.7)]
