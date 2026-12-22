"""game_shift must treat a dome as indoor even though ESPN's summary venue block carries no `indoor` flag (no network: payloads are faked)."""
import io, json, sys, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import nfl_weather as nw

SUMMARY = {"gameInfo": {"venue": {"id": "3727", "fullName": "Ford Field", "address": {"city": "Detroit", "state": "MI"}}},
           "header": {"competitions": [{"date": "2026-12-13T18:00Z"}]}}


def _fake_urlopen(req, timeout=0):
    url = req if isinstance(req, str) else req.full_url
    body = {"indoor": True} if "/venues/3727" in url else SUMMARY
    return io.StringIO(json.dumps(body))


class TestGameShiftIndoor(unittest.TestCase):
    def test_dome_without_indoor_flag_is_indoor_and_skips_forecast(self):
        with mock.patch("urllib.request.urlopen", _fake_urlopen), \
             mock.patch("game_weather.geocode", side_effect=AssertionError("forecast must not run for a dome")):
            out = nw.game_shift("401")
        self.assertTrue(out["indoor"])
        self.assertIsNone(out["wind_mph"])


if __name__ == "__main__":
    unittest.main()
