"""nfl_live: la dispersion del margen restante crece mas lento que sqrt(f) (medido en 2023-26): colas mas anchas al final del juego."""
import sys
from math import sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import nfl_live as L


def test_remaining_sd_is_wider_than_the_old_sqrt_rule_late_in_the_game():
    for f in (0.5, 0.25, 0.1):
        assert L.sd_remaining(f) > 13.2 * sqrt(f)


def test_remaining_sd_grows_with_time_left_and_stays_positive_at_the_end():
    sds = [L.sd_remaining(f) for f in (0.05, 0.25, 0.5, 1.0)]
    assert sds == sorted(sds) and sds[0] > 3


def test_analytic_is_less_confident_for_a_big_late_lead_than_the_old_rule():
    old = 1 - L.Phi(-14 / (13.2 * sqrt(0.25)))
    new = L.analytic(14, 0.25, 0.0, 0.0)
    assert 0.5 < new < old


def test_analytic_finished_game_is_exact_and_even_game_is_a_coin_flip():
    assert L.analytic(3, 0.0, 0.0, 0.0) == 1.0 and L.analytic(-3, 0.0, 0.0, 0.0) == 0.0
    assert abs(L.analytic(0, 0.5, 0.0, 0.0) - 0.5) < 1e-9


def test_live_cover_uses_the_same_remaining_sd_by_default():
    lm = {"home_spread": -14.0}                       # el spread en vivo ya incluye el marcador: final esperado local +14
    p = L.live_cover(14, 0.25, lm, True, 0.0)
    assert abs(p - L.analytic(14, 0.25, 0.0, 0.0)) < 1e-9
