import pytest

import sharp_price as sp


def test_fair_probs_remove_the_margin_and_sum_to_one():
    p = sp.fair_probs([1.91, 1.91])
    assert p == pytest.approx([0.5, 0.5], abs=1e-6)


def test_power_method_puts_more_margin_on_the_longshot():
    fav, dog = sp.fair_probs([1.20, 4.50])
    assert fav > (1 / 1.20) / (1 / 1.20 + 1 / 4.50) and fav + dog == pytest.approx(1)


def test_gate_passes_only_prices_two_percent_above_fair():
    assert not sp.check(1.95, [1.95, 1.95])["passes"]          # the sharp price itself still carries margin
    good = sp.check(2.10, [1.95, 1.95])
    assert good["passes"] and good["min_price"] == pytest.approx(2.04)


@pytest.mark.parametrize("bad", [[2.0], [1.0, 3.0], []])
def test_gate_refuses_incomplete_or_impossible_prices(bad):
    with pytest.raises((ValueError, IndexError)):
        sp.check(2.0, bad)
