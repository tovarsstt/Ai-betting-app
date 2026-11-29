import json

import numpy as np
import pandas as pd
import pytest

import nfl_props_fair as pf

SHAPES = json.loads(pf.SHAPES.read_text())


@pytest.mark.parametrize("stat,line", [("receiving_yards", 55.5), ("rushing_yards", 62.5), ("receptions", 4.5), ("passing_yards", 231.5), ("carries", 14.5)])
def test_main_line_is_a_coin_flip_and_probability_falls_as_the_line_rises(stat, line):
    assert pf.over_probability(SHAPES, stat, line) == pytest.approx(0.5, abs=0.03)
    ladder = [pf.over_probability(SHAPES, stat, line, a) for a in pf.alt_lines(stat, line)]
    assert all(x >= y for x, y in zip(ladder, ladder[1:]))


def test_market_juice_is_respected_and_unknown_stats_are_refused():
    assert pf.over_probability(SHAPES, "receiving_yards", 55.5, q_over=0.56) == pytest.approx(0.56, abs=0.03)
    with pytest.raises(KeyError):
        pf.over_probability(SHAPES, "tackles", 5.5)


def test_proxy_line_never_includes_the_game_it_describes():
    h = pd.DataFrame({"stat": "receptions", "player": "p", "value": [2, 4, 6, 8, 100], "season": 2024, "week": [1, 2, 3, 4, 5]})
    assert list(pf.with_proxy_line(h).proxy) == [np.median([2, 4, 6, 8])]


def test_board_ladder_gets_the_tested_market_probability():
    import nfl_props_board as pb
    ladder = [{"linea": 39.5, "P_over": 0.9}, {"linea": 55.5, "P_over": 0.7}, {"linea": 79.5, "P_over": 0.4}]
    pb.add_market_probs(ladder, "receiving_yards", 55.5)
    p = [r["P_over_mercado"] for r in ladder]
    assert p[1] == pytest.approx(0.5, abs=0.03) and p[0] > p[1] > p[2] and ladder[1]["P_over"] == 0.7
