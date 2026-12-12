"""Ajuste en vivo de yardas por pase segun el marcador (medido con nflverse 2015-2026: arriba por 14+ al medio tiempo => 0.70x de lo esperado)."""
import math
import nfl_sgp_ticket as sg


def test_tied_game_leaves_pass_volume_unchanged():
    assert abs(sg.pass_script_mult(0, 0.5) - 0.99) < 0.02


def test_big_lead_cuts_pass_yards_to_about_70_percent_at_halftime():
    assert 0.65 <= sg.pass_script_mult(20, 0.5) <= 0.72


def test_trailing_team_passes_more():
    assert sg.pass_script_mult(-14, 0.5) > 1.15


def test_same_lead_matters_less_with_more_time_left():
    assert sg.pass_script_mult(10, 0.9) > sg.pass_script_mult(10, 0.5) > sg.pass_script_mult(10, 0.2)


def test_multiplier_is_bounded():
    lo, hi = sg.pass_script_mult(80, 0.01), sg.pass_script_mult(-80, 0.01)
    assert 0.5 <= lo < 0.65 and 1.3 < hi <= 1.5          # margen recortado a +-24 (rango medido): no extrapola
    assert not math.isnan(sg.pass_script_mult(10, 0.0))


def test_receiver_curve_is_a_bit_lower_than_qb_curve_and_same_direction():
    # nflverse 2015-2026, 13,944 receiver-games: holdout MAE 18.0 (equipo) -> 17.7 (propio); sesgo -0.87 -> +0.21
    assert sg.pass_script_mult(0, 0.5, "rec") < sg.pass_script_mult(0, 0.5, "pass")
    assert sg.pass_script_mult(20, 0.5, "rec") < sg.pass_script_mult(0, 0.5, "rec") < sg.pass_script_mult(-14, 0.5, "rec")
    assert abs(sg.pass_script_mult(0, 0.5, "rec") - 0.935) < 0.01
