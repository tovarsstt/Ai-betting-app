"""live_sgp.box_now: suma carrera + recepcion por jugador desde el box score de ESPN (urlopen mockeado)."""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import live_sgp as L


def test_box_now_adds_rush_plus_receiving_yards_and_touchdowns(monkeypatch):
    box = {"boxscore": {"players": [{"statistics": [
        {"name": "rushing", "labels": ["CAR", "YDS", "AVG", "TD", "LONG"], "athletes": [{"athlete": {"displayName": "C. M"}, "stats": ["1", "4", "4.0", "0", "4"]}]},
        {"name": "receiving", "labels": ["REC", "YDS", "AVG", "TD", "LONG", "TGTS"], "athletes": [{"athlete": {"displayName": "C. M"}, "stats": ["1", "50", "50.0", "1", "50", "1"]}]}]}]}}
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(box).encode()))
    now = L.box_now("1")
    assert now["C. M"]["rush_rec"] == 54.0 and now["C. M"]["tds"] == 1.0
