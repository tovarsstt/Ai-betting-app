"""Tests for soccer_live: time-decayed Poisson live pricing (soccer_skill.md discipline)."""
import math
import unittest

from soccer_live import REGULATION_MIN, STOPPAGE_MIN, live_probs


LAM_H, LAM_A = 1.2, 1.6  # generic pre-match lambdas


class TestLiveProbs(unittest.TestCase):
    def test_probs_sum_to_one(self):
        p = live_probs(LAM_H, LAM_A, minute=30, score_home=0, score_away=1)
        self.assertAlmostEqual(p["home"] + p["draw"] + p["away"], 1.0, places=9)

    def test_minute_zero_equals_prematch(self):
        live = live_probs(LAM_H, LAM_A, minute=0, score_home=0, score_away=0)
        # full lambdas, no goals: the pre-match match; the score effect adds ~1% goals (trailing sides push)
        self.assertGreater(live["away"], live["home"])
        self.assertAlmostEqual(live["exp_goals_remaining"], LAM_H + LAM_A, delta=0.03 * (LAM_H + LAM_A))

    def test_full_time_collapses_to_score(self):
        # the whistle comes after the added time: 90'+10' leaves nothing (ESPN 2021-26: 99% of added-time goals by +9)
        p = live_probs(LAM_H, LAM_A, minute=REGULATION_MIN, score_home=0, score_away=1, added=10)
        self.assertAlmostEqual(p["away"], 1.0, places=6)
        self.assertAlmostEqual(p["over_2_5"], 0.0, places=6)

    def test_minute_past_90_is_added_time_not_the_end(self):
        # minute 95 used to mean full time; 90'+5' still has about a quarter of the added-time goals to come
        p = live_probs(LAM_H, LAM_A, minute=REGULATION_MIN + STOPPAGE_MIN, score_home=0, score_away=1)
        self.assertLess(p["away"], 0.995)
        self.assertGreater(p["away"], 0.97)

    def test_second_half_carries_more_goals(self):
        # 2021-26: 54.7% of goals after half time (a flat clock said 50/95 = 52.6%)
        ht = live_probs(LAM_H, LAM_A, minute=45, score_home=0, score_away=0, added=10)
        self.assertGreater(ht["frac_left"], 0.53)
        self.assertLess(ht["frac_left"], 0.57)

    def test_trailing_side_pushes_and_leader_sits(self):
        from soccer_live import remaining_goal_matrix
        import numpy as np
        G = np.array(remaining_goal_matrix(1.4, 1.4, 60, 0, 1))
        k = np.arange(G.shape[0])
        e_home, e_away = float((G.sum(1) * k).sum()), float((G.sum(0) * k).sum())
        self.assertGreater(e_home, 1.08 * e_away)       # fitted: trailing by one x1.12, leading by one x0.96

    def test_red_card_moves_the_goals(self):
        base = live_probs(1.4, 1.4, minute=30, score_home=0, score_away=0)
        red = live_probs(1.4, 1.4, minute=30, score_home=0, score_away=0, red_home=1)
        self.assertGreater(red["away"], base["away"] + 0.1)   # a man down: x0.54 for, x1.66 against

    def test_leader_prob_grows_as_clock_burns(self):
        early = live_probs(LAM_H, LAM_A, minute=20, score_home=0, score_away=1)
        late = live_probs(LAM_H, LAM_A, minute=75, score_home=0, score_away=1)
        self.assertGreater(late["away"], early["away"])

    def test_over_line_already_beaten_is_certain(self):
        p = live_probs(LAM_H, LAM_A, minute=60, score_home=2, score_away=1)
        self.assertAlmostEqual(p["over_2_5"], 1.0, places=9)

    def test_dnb_decomposition(self):
        p = live_probs(LAM_H, LAM_A, minute=30, score_home=1, score_away=1)
        dnb = p["away_dnb"]
        # DNB win prob is conditional on no push
        self.assertAlmostEqual(dnb, p["away"] / (1.0 - p["draw"]), places=9)

    def test_btts_with_both_scored_is_certain(self):
        p = live_probs(LAM_H, LAM_A, minute=50, score_home=1, score_away=1)
        self.assertAlmostEqual(p["btts"], 1.0, places=9)

    def test_stoppage_allowance_keeps_leader_below_certainty(self):
        # at min 90 score 0-1 there is still stoppage time to survive
        p = live_probs(LAM_H, LAM_A, minute=90, score_home=0, score_away=1)
        self.assertLess(p["away"], 1.0)
        self.assertGreater(p["away"], 0.9)

    def test_handicap_minus_one(self):
        p = live_probs(LAM_H, LAM_A, minute=85, score_home=0, score_away=2)
        self.assertGreater(p["away_minus_1_5"], 0.8)


class TestRatingsLookup(unittest.TestCase):
    def test_alias_miss_raises(self):
        from soccer_live import lambdas_from_ratings
        with self.assertRaises(KeyError):
            lambdas_from_ratings("Serie A", "AS Roma FC Nonsense", "Lecce")

    def test_known_teams_resolve(self):
        from soccer_live import lambdas_from_ratings
        lam_h, lam_a = lambdas_from_ratings("Serie A", "Lecce", "Roma")
        self.assertGreater(lam_a, lam_h)  # Roma stronger away than Lecce home

    def test_champions_league_uses_europe_pool(self):
        # cross-league match — only priceable off the pooled Europe fit
        from soccer_live import lambdas_from_ratings
        lam_h, lam_a = lambdas_from_ratings("Champions League", "Real Madrid", "Arsenal")
        self.assertGreater(lam_h, 0.3)
        self.assertGreater(lam_a, 0.3)


class TestAsianEv(unittest.TestCase):
    """Quarter-line EV decomposition — over X.25 half-LOSES on exact X, over X.75 half-WINS on exact X+1."""

    def setUp(self):
        # deterministic total-goals pmf: P(4)=0.35, P(5)=0.40, P(3)=0.25
        from soccer_live import asian_ev
        self.asian_ev = asian_ev
        self.pmf = {3: 0.25, 4: 0.35, 5: 0.40}

    def test_half_line_simple(self):
        # over 4.5 @ 1.60: win 0.40, lose 0.60 -> EV = .40*.6 - .60 = -0.36
        self.assertAlmostEqual(self.asian_ev(self.pmf, 4.5, 1.60, "over"), -0.36, places=9)

    def test_whole_line_push(self):
        # over 4 @ 1.60: win .40*.6=.24, push .35, lose .25 -> EV = .24-.25 = -0.01
        self.assertAlmostEqual(self.asian_ev(self.pmf, 4.0, 1.60, "over"), -0.01, places=9)

    def test_quarter_line_is_mean_of_halves(self):
        # over 4.25 = mean(over 4.0, over 4.5)
        ev = self.asian_ev(self.pmf, 4.25, 1.40, "over")
        ev40 = self.asian_ev(self.pmf, 4.0, 1.40, "over")
        ev45 = self.asian_ev(self.pmf, 4.5, 1.40, "over")
        self.assertAlmostEqual(ev, (ev40 + ev45) / 2, places=9)

    def test_over_x25_half_loses_on_exact(self):
        # exact-4 mass must HURT over 4.25 (half stake lost), not pay half a win
        pmf_all4 = {4: 1.0}
        ev = self.asian_ev(pmf_all4, 4.25, 1.40, "over")
        self.assertAlmostEqual(ev, -0.5, places=9)  # half push, half lose

    def test_over_x75_half_wins_on_exact(self):
        pmf_all4 = {4: 1.0}
        ev = self.asian_ev(pmf_all4, 3.75, 1.40, "over")
        self.assertAlmostEqual(ev, 0.5 * 0.40, places=9)  # half wins at 1.40, half pushes

    def test_under_side(self):
        # under 4.5 @ 2.35: win P(<=4)=.60 -> EV = .60*1.35 - .40 = 0.41
        self.assertAlmostEqual(self.asian_ev(self.pmf, 4.5, 2.35, "under"), 0.41, places=9)

    def test_handicap_wrapper(self):
        from soccer_live import asian_handicap_ev
        # margin pmf (team perspective): win by 3 = 0.5, win by 4 = 0.5
        mpmf = {3: 0.5, 4: 0.5}
        # team -3.25 @ 1.43: margin 3 -> half push, half lose (return -0.5 on
        # that outcome); margin 4 -> full win at 0.43 net
        ev = asian_handicap_ev(mpmf, -3.25, 1.43)
        self.assertAlmostEqual(ev, 0.5 * 0.43 + 0.5 * (-0.5), places=9)


class TestTempoMultiplier(unittest.TestCase):
    def test_baseline_game_stays_near_one(self):
        from soccer_live import tempo_multiplier
        # ~0.09 SOT/min combined is baseline
        self.assertAlmostEqual(tempo_multiplier(total_sot=4, minute=45), 1.0, delta=0.12)

    def test_hot_game_bounded(self):
        from soccer_live import tempo_multiplier
        m = tempo_multiplier(total_sot=12, minute=30)
        self.assertLessEqual(m, 1.5)
        self.assertGreater(m, 1.2)

    def test_dead_game_bounded_below(self):
        from soccer_live import tempo_multiplier
        m = tempo_multiplier(total_sot=0, minute=80)
        self.assertGreaterEqual(m, 0.7)

    def test_early_minutes_shrink_to_prior(self):
        from soccer_live import tempo_multiplier
        # 2 SOT in 5 min is noisy — must stay close to 1, not explode
        self.assertLess(tempo_multiplier(total_sot=2, minute=5), 1.2)


class TestEverLeads(unittest.TestCase):
    """1UP / 2UP markets: pay out the moment the team goes N goals ahead."""

    def test_ever_leads_exceeds_win_prob(self):
        from soccer_live import ever_leads_prob, live_probs
        p_ever = ever_leads_prob(1.4, 1.2, by=1)
        p_win = live_probs(1.4, 1.2, 0, 0, 0)["home"]
        self.assertGreater(p_ever, p_win)  # leading at some point is easier than winning

    def test_already_leading_is_certain(self):
        from soccer_live import ever_leads_prob
        p = ever_leads_prob(1.0, 1.0, by=1, score_home=1, score_away=0)
        self.assertEqual(p, 1.0)

    def test_two_up_is_harder_than_one_up(self):
        from soccer_live import ever_leads_prob
        self.assertLess(ever_leads_prob(1.5, 1.0, by=2),
                        ever_leads_prob(1.5, 1.0, by=1))

    def test_no_time_left_means_no_chance(self):
        from soccer_live import ever_leads_prob, REGULATION_MIN
        p = ever_leads_prob(1.5, 1.0, by=1, minute=REGULATION_MIN, added=10)
        self.assertEqual(p, 0.0)

    def test_one_up_is_recalibrated_up_two_up_is_not(self):
        # 2021-26 kickoff: Poisson from the Pinnacle close says a side ever leads in 53.4% (train), real 55.4%;
        # a logit shift of +0.108 fitted on 2021-24 fixes it on 2024-26 (log-loss 0.4967 -> 0.4955). 2UP: no gain, no shift
        from soccer_live import ever_leads_prob, _ever_lead_raw
        raw1, raw2 = _ever_lead_raw(1.5, 1.1, 1, 0, 0, 0), _ever_lead_raw(1.5, 1.1, 2, 0, 0, 0)
        logit = lambda p: math.log(p / (1 - p))
        self.assertAlmostEqual(logit(ever_leads_prob(1.5, 1.1, by=1)) - logit(raw1), 0.108, places=6)
        self.assertAlmostEqual(ever_leads_prob(1.5, 1.1, by=2), raw2, places=9)

    def test_ever_leads_follows_the_red_cards(self):
        from soccer_live import ever_leads_prob
        self.assertLess(ever_leads_prob(1.4, 1.2, by=1, minute=20, red_home=1), ever_leads_prob(1.4, 1.2, by=1, minute=20) - 0.1)

    def test_stronger_team_leads_more_often(self):
        from soccer_live import ever_leads_prob
        self.assertGreater(ever_leads_prob(2.2, 0.6, by=1),
                           ever_leads_prob(1.0, 1.0, by=1))

    def test_trailing_team_can_still_go_up(self):
        from soccer_live import ever_leads_prob
        # 0-1 down at 30': must score twice net to ever lead — possible, not likely
        p = ever_leads_prob(1.6, 0.8, by=1, minute=30, score_home=0, score_away=1)
        self.assertTrue(0.05 < p < 0.5)


class TestLambdasFromMarket(unittest.TestCase):
    def test_recovers_known_lambdas(self):
        from soccer_live import lambdas_from_market, _poisson_pmf
        # kickoff 1X2 of independent Poisson(1.6) x Poisson(1.1): the definition lambdas_from_market inverts
        ph, pa = _poisson_pmf(1.6, 12), _poisson_pmf(1.1, 12)
        h = sum(ph[i] * pa[j] for i in range(13) for j in range(13) if i > j); d = sum(ph[i] * pa[i] for i in range(13)); m = sum(ph) * sum(pa)
        lam_h, lam_a = lambdas_from_market(h / m, d / m, 1 - (h + d) / m)
        self.assertAlmostEqual(lam_h, 1.6, delta=0.08)
        self.assertAlmostEqual(lam_a, 1.1, delta=0.08)

    def test_rejects_unnormalized_input(self):
        from soccer_live import lambdas_from_market
        with self.assertRaises(ValueError):
            lambdas_from_market(0.5, 0.5, 0.5)


class TestTotalPmfFollowsTheLiveModel(unittest.TestCase):
    def test_total_and_margin_pmfs_match_live_probs(self):
        from soccer_live import total_pmf
        p = live_probs(1.3, 1.1, minute=70, score_home=1, score_away=0, red_away=1)
        totals, margins = total_pmf(1.3, 1.1, 70, 1, 0, red_away=1)
        self.assertAlmostEqual(sum(v for k, v in totals.items() if k > 2.5), p["over_2_5"], places=6)
        self.assertAlmostEqual(sum(v for k, v in margins.items() if k > 0), p["home"], places=6)

    def test_tempo_scales_the_remaining_goals(self):
        from soccer_live import total_pmf
        cold, _ = total_pmf(1.3, 1.1, 60, 0, 0)
        hot, _ = total_pmf(1.3, 1.1, 60, 0, 0, tempo_mult=1.4)
        mean = lambda d: sum(k * v for k, v in d.items()) / sum(d.values())
        self.assertGreater(mean(hot), mean(cold) * 1.3)


class TestFetchLiveState(unittest.TestCase):
    def _board(self, clock, status="STATUS_SECOND_HALF", details=()):
        return {"events": [{"id": "1", "name": "Chelsea at Arsenal", "status": {"displayClock": clock, "type": {"name": status, "description": "x"}},
                            "competitions": [{"competitors": [{"homeAway": "home", "score": "1", "team": {"id": "359"}},
                                                              {"homeAway": "away", "score": "0", "team": {"id": "363"}}],
                                              "details": list(details)}]}]}

    def _fetch(self, board):
        import io, json as _j, urllib.request
        from unittest import mock
        import soccer_live as S
        pages = lambda req, **k: io.BytesIO(_j.dumps(board if "scoreboard" in req.full_url else {}).encode())
        with mock.patch.object(urllib.request, "urlopen", pages):
            return S.fetch_live_state("Premier League", "Arsenal")

    def test_added_time_and_red_cards_are_read(self):
        red = {"redCard": True, "team": {"id": "363"}, "clock": {"displayValue": "70'"}}
        st = self._fetch(self._board("90'+3'", details=[red]))
        self.assertEqual((st["minute"], st["added"], st["red_home"], st["red_away"]), (90, 3.0, 0, 1))

    def test_half_time_means_the_first_half_added_time_is_gone(self):
        st = self._fetch(self._board("45'", status="STATUS_HALFTIME"))
        self.assertEqual((st["minute"], st["added"]), (45, 10.0))


class TestBuildSoccerLiveModel(unittest.TestCase):
    def test_espn_clock_maps_onto_the_model_axis(self):
        from build_soccer_live_model import goal_pos
        self.assertAlmostEqual(goal_pos(203, "4'"), 203 / 60)
        self.assertAlmostEqual(goal_pos(2700, "45'+2'"), 45.2)       # first-half added time
        self.assertAlmostEqual(goal_pos(2705, "46'"), 46 + 5 / 60)    # second half starts at 46 on the axis
        self.assertAlmostEqual(goal_pos(5400, "90'+5'"), 91.5)

    def test_segments_carry_the_score_and_the_red_cards(self):
        from build_soccer_live_model import match_rows
        rows = match_rows([(10.0, "h"), (60.0, "a")], [(30.0, "a")], 1.5, 1.0)
        # segments: 0-10 (home goal), 10-30 (red away), 30-60 (away goal), 60-92 (end); two rows each
        self.assertEqual(len(rows), 8)
        lam, ex, dif, red, goal, b = rows[4]                           # home side, 30-60: up 1, away down to ten
        self.assertEqual((lam, dif, red, goal), (1.5, 1, 1, 0))
        self.assertAlmostEqual(ex.sum(), 30.0)                         # axis 30-45, the first-half added time (1), 46-60
        self.assertEqual(rows[5][4], 1)                                # the away goal closes it
