import json

import numpy as np
import pytest

import nfl_fair as nf
import nfl_ticket as nt

PARAMS = json.loads(nf.PARAMS.read_text())


@pytest.mark.parametrize("spread", [-10.0, -7.0, -3.5, -3.0, 1.5, 6.5])
def test_the_market_line_is_a_coin_flip_after_pushes(spread):
    mp, _ = nf.distributions(PARAMS, -spread, 44.5)
    r = nf.price_line(nf.MARGINS, mp[0], -spread)
    assert r["p_no_push"] == pytest.approx(0.5, abs=1e-3) and mp[0].sum() == pytest.approx(1)


def test_three_and_seven_are_far_likelier_than_their_neighbours():
    mp = dict(zip(nf.MARGINS, nf.distributions(PARAMS, 3.0, 44.5)[0][0]))
    assert mp[3] > 1.8 * mp[2] and mp[7] > 1.4 * mp[8] and mp[0] < 0.01


def test_juice_on_one_side_moves_the_probability():
    even = nf.game_card(PARAMS, -3.0, 44.5)
    juiced = nf.game_card(PARAMS, -3.0, 44.5, q_cover=0.55)
    assert juiced["home_win"] > even["home_win"]


def test_a_bigger_favourite_wins_more_and_team_totals_add_up():
    small, big = nf.game_card(PARAMS, -2.5, 44.5), nf.game_card(PARAMS, -9.5, 44.5)
    assert big["home_win"] > small["home_win"] > 0.5
    mp, tp = nf.distributions(PARAMS, 9.5, 44.5)
    mean = lambda home: float((np.arange(96) * nf.team_total_pmf(mp[0], tp[0], home)).sum())
    assert mean(True) - mean(False) == pytest.approx(float((nf.MARGINS * mp[0]).sum()), abs=0.6)


def test_app_ticket_pricing_uses_the_new_engine():
    mk = nt.market_pmf(-3.0)
    assert sum(mk.values()) == pytest.approx(1) and mk[3] > 2 * mk[4] / 1.5 and mk.get(0, 0) < 0.01
    assert nt.platt(0.61) == 0.61                     # the old recalibration belonged to the old curve
