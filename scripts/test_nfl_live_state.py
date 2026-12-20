"""analytic_state: cobertura en vivo con posesion y campo (ajustado con 39,200 jugadas 2021-24)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import nfl_live as L


def _p(cur=0.0, f=0.5, mu=0.0, total=45.0, sgn=1.0, yl=75.0, T=0.0):
    return L.analytic_state(cur, f, mu, total, sgn, yl, T)


def test_game_over_is_exact():
    assert L.analytic_state(7, 0.0, 3.0, 45.0, 1.0, 75.0, 3.0) == 1.0
    assert L.analytic_state(-7, 0.0, 3.0, 45.0, 1.0, 75.0, -10.0) == 1.0
    assert L.analytic_state(3, 0.0, 3.0, 45.0, 1.0, 75.0, 3.0) == 0.0


def test_having_the_ball_close_to_the_end_zone_helps_that_team():
    near = _p(sgn=1.0, yl=10.0, f=0.4)         # local ataca en la yarda 10 rival
    far = _p(sgn=1.0, yl=90.0, f=0.4)
    other = _p(sgn=-1.0, yl=10.0, f=0.4)       # el visitante tiene la bola alli
    assert near > far > other


def test_possession_value_fades_at_the_end_of_the_game():
    early = _p(sgn=1.0, yl=10.0, f=0.5) - _p(sgn=-1.0, yl=10.0, f=0.5)
    late = _p(sgn=1.0, yl=10.0, f=0.02) - _p(sgn=-1.0, yl=10.0, f=0.02)
    assert early > late


def test_probability_is_monotone_in_the_threshold_and_bounded():
    ps = [_p(T=t, cur=-4.0, f=0.45, mu=-11.5, sgn=-1.0, yl=45.0) for t in (-20, -10, -3, 0, 7, 14)]
    assert all(0.0 <= p <= 1.0 for p in ps) and ps == sorted(ps, reverse=True)


def test_a_favourite_trailing_in_a_low_total_game_is_not_written_off():
    # visitante (spread +11.5 a favor) pierde por 4 al inicio del 3er cuarto con la bola: gana mas de la mitad de las veces
    p_win = 1 - _p(cur=4.0, f=0.454, mu=-11.5, total=40.5, sgn=-1.0, yl=45.0, T=0.0)
    assert 0.5 < p_win < 0.8


def test_state_mean_sd_matches_analytic_state():
    from math import erf, sqrt
    m, s = L.state_mean_sd(-4.0, 0.43, -11.5, 40.5, -1.0, 31.0)
    p = L.analytic_state(-4.0, 0.43, -11.5, 40.5, -1.0, 31.0, 2.0)
    assert p == pytest.approx(1 - 0.5 * (1 + erf((2.0 - m) / s / sqrt(2))), abs=1e-9) and s > 4


def test_summary_pregame_line_reads_the_pickcenter(monkeypatch):
    import io, json as _j
    body = _j.dumps({"pickcenter": [{"provider": {"name": "DraftKings"}, "spread": 11.5, "overUnder": 40.5}]}).encode()
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    assert L.summary_pregame_line("1") == (11.5, 40.5)
    assert L.summary_pregame_line(None) == (None, None)


def test_summary_pregame_line_falls_back_to_the_core_odds_when_the_pickcenter_is_gone(monkeypatch):
    # late in a game ESPN empties the pickcenter, but the core odds endpoint keeps the close
    import io, json as _j
    pages = {"summary": {"pickcenter": []}, "odds": {"items": [{"provider": {"name": "DraftKings"}, "details": "SEA -11.5", "spread": 11.5, "overUnder": 40.5}]}}
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, **k: io.BytesIO(_j.dumps(pages["odds" if "/odds" in req.full_url else "summary"]).encode()))
    assert L.summary_pregame_line("401873125") == (11.5, 40.5)


def test_a_lead_shrinks_a_little_with_the_score_effect():
    # same game, same ball: a 14-point lead is expected to give back part of it
    m, _ = L.state_mean_sd(14.0, 0.5, 0.0, 45.0, 0.0, 75.0)
    assert 10.0 < m < 14.0


def test_late_final_margins_only_late_and_mostly_no_change_when_the_leader_kneels():
    assert L.late_final_margins(-5.0, 0.5, -11.5, 1.0, 70.0) is None            # half left: the normal model handles it
    assert L.late_final_margins(-5.0, 0.1, -11.5, 0.0, 70.0) is None            # unknown ball
    # SEA (away) up 5 with 1:00 left and the ball at its own 30: the margin mostly does not move.
    # pbp 2016-26: a 4-8 point leader with the ball and < 2 min left fails to win ~3%; the neighbours give ~5% (a known, small overstatement)
    m = L.late_final_margins(-5.0, 1.0 / 60.0, -11.5, -1.0, 70.0, down=1.0)
    assert len(m) == 500 and (m == -5.0).mean() > 0.6 and (m < 0).mean() > 0.93


def test_late_final_margins_are_discrete_like_real_scoring():
    # with 7 minutes left a 5-point leader needs a TD to win by 10+: -9.5 and -10.5 are nearly the same
    m = L.late_final_margins(-5.0, 7.0 / 60.0, -11.5, -1.0, 64.0, down=1.0)
    assert abs((m <= -10).mean() - (m <= -11).mean()) < 0.03 and 0.1 < (m <= -10).mean() < 0.35


def test_late_final_margins_goal_line_leader_scores_like_history():
    # pbp 2016-26 (pre-play score): leader up 3-8, 1st/2nd and goal inside the 8, 1:30-3:00 left -> wins by 5+ more in 36% of 56 games
    m = L.late_final_margins(-5.0, 2.4 / 60.0, -11.5, -1.0, 5.0, down=2.0)
    assert 0.25 < (m <= -10).mean() < 0.45


def test_summary_pregame_line_serves_college_and_skips_the_live_provider(monkeypatch):
    # college: the scoreboard drops the odds once the game starts; core odds also lists 'DraftKings - Live Odds', which is not the close
    import io, json as _j
    seen = []
    pages = {"summary": {"pickcenter": []}, "odds": {"items": [{"provider": {"name": "DraftKings - Live Odds"}, "spread": -7.5, "overUnder": 48.5},
                                                                {"provider": {"name": "DraftKings"}, "spread": -8.5, "overUnder": 61.5}]}}
    def fake(req, **k):
        seen.append(req.full_url)
        return io.BytesIO(_j.dumps(pages["odds" if "/odds" in req.full_url else "summary"]).encode())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    assert L.summary_pregame_line("401874298", "college-football") == (-8.5, 61.5)
    assert all("college-football" in u for u in seen)
