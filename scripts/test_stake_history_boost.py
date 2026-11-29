"""Boosted tickets used to be dropped silently: winners with a 'Multi Boost' line and losers that print two prices."""
import json
from datetime import date

from stake_history import parse, parse_bet

REF = date(2026, 11, 29)


def test_winner_with_multi_boost_line_is_parsed():
    t = ("2 Multi tramo | Ganador | Paraguay | 1x2 | 1,60 | Sáb, 20 Jun | 16:00 | Paraguay | Francia | 0 | 1 | "
         "Cuotas | 3,20 | Apuesta | 5.00000000 | Multi Boost +5% | 0.76480000 | Pago | 16.00000000")
    r = parse_bet(t, ref=REF)
    assert (r["odds"], r["stake"], r["payout"], r["status"]) == (3.20, 5.0, 16.0, "Ganador")


def test_loser_with_two_prices_uses_the_final_price():
    t = ("3 Multi tramo | Perdida | Inter Milán | 1x2 | 1,38 | Mié, 25 Nov | 15:00 | Inter Milán | Stuttgart | 2 | 0 | "
         "Cuotas | 4,91 | 5,28 | Apuesta | 5.00000000 | Pago | 0.00000000")
    r = parse_bet(t, ref=REF)
    assert (r["odds"], r["stake"], r["payout"], r["status"]) == (5.28, 5.0, 0.0, "Perdida")


def test_futures_with_explicit_year_do_not_shift_the_other_dates(tmp_path):
    """A cashed-out future dated 'Dom, 30 May 2027' used to be read as 30 May 2026 and push every later (older) ticket back a year."""
    def ticket(leg_date, stake):
        return f"Equipo | Ganador (incl. prórroga) | Perdida | {leg_date} | 13:00 | A | B | 1 | 2 | Cuotas | 1,80 | Apuesta | {stake} | Pago | 0.00000000"
    raw = [{"txt": ticket("Jue, 12 Nov", "1.00000000")},
           {"txt": "Manchester City FC | Premier League - Ganador | Retirado | Premier League 26/27 | Dom, 30 May 2027 | Cuotas | 0,60 | "
                   "Apuesta | 5.00000000 | Pago | 3.01078346"},
           {"txt": ticket("Sáb, 10 Oct", "2.00000000")}]
    dump = tmp_path / "raw.json"
    dump.write_text(json.dumps(raw))
    df = parse(dump, out=tmp_path / "bets.csv", ref=REF)
    assert list(df.date) == ["2026-11-12", "2026-11-12", "2026-10-10"]
