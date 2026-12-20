import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import line_regression as L
import line_model_service as S


def _synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    ids = [str(i) for i in range(20)]
    skill = rng.normal(0, 6, 20)
    rows = []
    t0 = pd.Timestamp("2022-09-01")
    for g in range(n):
        h, a = rng.choice(20, 2, replace=False)
        m = skill[h] - skill[a] + 2.0 + rng.normal(0, 12)
        rows.append({"id": str(g), "season": 2022 + g // 300, "date": (t0 + pd.Timedelta(days=g)).isoformat(), "home": f"T{h}", "away": f"T{a}",
                     "home_id": ids[h], "away_id": ids[a], "hs": 24 + m / 2, "as": 24 - m / 2, "neutral": False, "season_type": 2, "week": 1 + g % 17})
    return pd.DataFrame(rows), skill


def test_ratings_recover_skill_order():
    d, skill = _synthetic()
    d["date"] = pd.to_datetime(d["date"])
    d["margin"] = d["hs"] - d["as"]
    F = L.fit_ratings(d, d["date"].max() + pd.Timedelta(days=1), {**L.CFG["nfl"], "tau": 2000.0})
    r = np.array([F["r"][str(i)] for i in range(20)])
    assert np.corrcoef(r, skill)[0, 1] > 0.85
    assert 0.5 < F["hfa"] < 4.0


def test_no_lookahead_in_walk_forward():
    d, _ = _synthetic(400)
    d["date"] = pd.to_datetime(d["date"])
    d["margin"], d["total"] = d["hs"] - d["as"], d["hs"] + d["as"]
    d["rest_h"] = d["rest_a"] = 7
    wf = L.walk_forward(d, L.CFG["nfl"], 2022)
    d2 = d.copy()
    d2.loc[d2.index[-1], "hs"] += 500                      # corrupt the LAST game; earlier predictions must not move
    d2["margin"] = d2["hs"] - d2["as"]
    wf2 = L.walk_forward(d2, L.CFG["nfl"], 2022)
    assert np.allclose(wf["m_model"].iloc[:-1].fillna(0), wf2["m_model"].iloc[:-1].fillna(0))


@pytest.mark.skipif(not S.available(), reason="no fitted line model on disk")
def test_service_probabilities_are_coherent():
    sp = S.available()[0]
    M = S._model(sp)
    ids = list(M["names"])
    out = S.predict(sp, M["names"][ids[0]], M["names"][ids[1]], -3.5, 45.5 if sp != "mlb" else 8.5)
    assert out["status"] == "OK"
    assert abs(out["p_home_cover"] + out["p_away_cover"] - 1) < 0.05            # push mass only
    assert abs(out["p_home_win"] + out["p_away_win"] - 1) < 1e-6
    assert out["p_home_win"] > 0.5                                              # home favourite
    lad = list(out["spread_ladder_home"].values())
    assert lad == sorted(lad, reverse=True) or lad == sorted(lad)               # monotone in the line


@pytest.mark.skipif(not S.available(), reason="no fitted line model on disk")
def test_fair_price_never_shows_edge_on_vig_only_line():
    sp = S.available()[0]
    M = S._model(sp)
    ids = list(M["names"])
    out = S.predict(sp, M["names"][ids[0]], M["names"][ids[1]], -3.5, None, odds_home_spread=-110, odds_away_spread=-110)
    assert out["verdict"]["action"] == "PASS_AT_FAIR"


def test_portfolio_shared_legs_collapse_risk():
    import portfolio_check as pc
    one = [{"stake": 10, "legs": ["A", "B"], "odds": [2.0, 2.0]}]
    # el mismo ticket repetido 5 veces con la misma pierna A: P(perder todo) NO baja
    rep = [{"stake": 10, "legs": ["A", f"X{i}"], "odds": [2.0, 2.0]} for i in range(5)]
    r = pc.analyze(rep, p={"A": 0.5, **{f"X{i}": 0.5 for i in range(5)}})
    assert r["status"] == "OK" and r["p_perder_todo"] >= 0.5 - 1e-9                      # si A pierde (50%) caen los 5
    assert r["pierna_que_mas_pesa"] == "A"
    assert abs(pc.analyze(one, {"A": 0.5, "B": 0.5})["ev_total"]) < 1e-9                 # juego justo = EV 0


def test_portfolio_nested_handicaps_move_together():
    import portfolio_check as pc, numpy as np
    G = pc.margins_from_lines({"LSU": -9.5}, "cfb", n=50000)
    legs = lambda h: {"game": "LSU", "handicap": h, "odds": 1.85}
    one = pc.analyze_mc([{"stake": 5, "legs": [legs(-7.5)]}], G)["tickets"][0]["p_gana"]
    nest = pc.analyze_mc([{"stake": 5, "legs": [legs(-7.5)]}, {"stake": 5, "legs": [legs(-10)]}], G)
    assert nest["tickets"][1]["p_gana"] < one                                  # handicap mas duro cubre menos
    assert nest["p_perder_todo"] == pytest.approx(1 - one, abs=0.02)           # si pierde el -7.5, pierde tambien el -10: caen juntos


def test_nfl_ticket_pipeline_offline(monkeypatch):
    import nfl_ticket as nt
    monkeypatch.setattr(nt, "espn_lines", lambda: {("JAX", "PHI"): {"home_spread": -7.5, "total": 41.5, "state": "pre", "kickoff": "x"}})
    pmf = {str(m): (1.0 / 91) for m in range(-45, 46)}
    monkeypatch.setattr(nt.ns, "simulate_matchup", lambda h, a, n=0: {"status": "OK", "margin_pmf": pmf, "margin_home_minus_away": {"mean": 0.0}, "total": {"mean": 41.0},
                                                                    "p_home_win": 0.5, "qbs": {"home": {"name": "X"}, "away": {"name": "Y"}}, "lineup": {}})
    leg = {"team": "JAX", "opp": "PHI", "home": "JAX", "kind": "spread", "line": -5.5, "odds": 1.59}
    r = nt.analyze([leg], 10.0, 15.9, 8.0)
    p = r["piernas"][0]
    assert 0.4 < p["p_final"] < 0.65 and r["P_gana_ticket"] == p["p_final"]
    assert r["cashout"]["oferta"] == 8.0
    easier = nt.cover_prob(nt.market_pmf(-7.5), True, -3.5)
    harder = nt.cover_prob(nt.market_pmf(-7.5), True, -9.5)
    assert easier > nt.cover_prob(nt.market_pmf(-7.5), True, -5.5) > harder        # menos puntos que dar = cubre mas


def test_count_dists_basics():
    import count_dists as C
    assert abs(C.poisson_binomial_pmf([0.5] * 4).sum() - 1) < 1e-12
    assert abs(C.at_least_k_of_n([0.55] * 5, 4) - C.binom_sf(5, 0.55, 4)) < 1e-9       # p iguales: Poisson-binomial = binomial
    assert C.at_least_k_of_n([0.9, 0.5, 0.5], 3) < C.at_least_k_of_n([0.9, 0.9, 0.5], 3)
    pm = C.nb_pmf(3.0, 4.0); assert abs(pm.sum() - 1) < 1e-6 and abs((np.arange(len(pm)) * pm).sum() - 3.0) < 1e-3
    assert C.prob_over(2, pm)["push"] > 0 and C.prob_over(2.5, pm)["push"] == 0
    import numpy as np2
    y = np2.random.default_rng(3).negative_binomial(4, 4 / 7, 40000)
    assert 3.2 < C.fit_nb_k(y, np2.full(40000, 3.0)) < 5.0


def test_tennis_ml_calibration_pinnacle_is_calibrated():
    import tennis_line_model as T
    w = T.tennis_price(0.86, tour="WTA")["ml_calibrado"]
    assert abs(w["ajuste_pp"]) < 3.0                                  # Pinnacle bien calibrado (el sesgo de favoritas de Kaggle era un artefacto)
    assert w["cuota_minima_edge_4pct"] > 1.0


def test_ticket_parser_stake_format():
    import ticket_parser as tp
    txt = "Jacksonville Jaguars (-5.5)\nHándicap (incl. prórroga)\n1,59\nDom, 11 Oct\n8:30\n\n\nJacksonville Jaguars\nPhiladelphia Eagles\nMinnesota Vikings\nGanador (incl. prórroga)\n1,70\nDom, 11 Oct\n12:00\n\n\nNew Orleans Saints\nMinnesota Vikings\nApuesta\n10.0\nPago\n27.03\nRetirarse\n8.0\n"
    r = tp.parse(txt)
    assert len(r["legs"]) == 2 and r["legs"][0]["line"] == -5.5 and r["legs"][1]["kind"] == "ml" and r["legs"][1]["first_listed"] == "New Orleans Saints"
    assert r["stake"] == 10.0 and r["cashout"] == 8.0 and r["consistent"]


def test_tennis_ticket_parse_and_router_detects_tennis():
    import ticket_parser as tp, tennis_ticket as tt
    txt = "Svitolina, Elina\nGanador\n1,29\n\nMié, 07 Oct\n8:30\nLi, Ann\nSvitolina, Elina\nmás de 20.5\nPartidos totales\n1,85\n\nMié, 07 Oct\n8:30\nLi, Ann\nSvitolina, Elina\nApuesta\n10\nPago\n23.9\n"
    ts = tp.parse_many(txt)
    assert tt.is_tennis(ts) and ts[0]["legs"][1]["kind"] == "total" and ts[0]["legs"][1]["line"] == 20.5


def test_tennis_joint_negative_correlation_handicap_and_over():
    import tennis_ticket as tt
    ms = tt.match_sim("Elina Svitolina", "Ann Li", 0.77)
    if ms is None:
        import pytest; pytest.skip("sin datos de saque")
    r, off, _ = ms
    import numpy as np
    hc = tt.leg_mask(r, off, True, {"kind": "spread", "market": "Hándicap de juego", "line": -5.5, "team": "x"})
    ov = tt.leg_mask(r, off, True, {"kind": "total", "market": "Partidos totales", "line": 20.5, "team": "más de"})
    assert (hc & ov).mean() < hc.mean() * ov.mean() * 0.6             # gran margen => pocos juegos: correlacion fuertemente negativa


def test_sgp_parser_and_router_hook():
    import nfl_sgp_ticket as sg
    txt = "Multi apuesta del mismo partido (3\nDallas Cowboys - Tampa Bay Buccaneers\njue, 08 oct 19:15\nSobre 54.5 Yardas de recepción\nGeorge Pickens\n\nDallas Cowboys (-9.5)\nHándicap (incl. tiempo adicional)\n\nSobre 47.5\nTotal (incl. tiempo adicional)\n\nCuotas\n12,00\nApuesta\n5\nPago\n60\n"
    p = sg.parse_sgp(txt)
    assert [l["kind"] for l in p["legs"]] == ["prop", "spread", "total"] and p["odds"] == 12.0 and p["teams"][0] == "Dallas Cowboys"
    assert sg.parse_sgp("Jacksonville Jaguars (-5.5)\nHándicap\n1,59") is None


def test_nfl_board_sheet_monotone_and_fair_odds_consistent():
    import nfl_board as nb
    g = nb.game_sheet("JAX", "PHI", -7.5, 41.5)
    rows = g["spreads"]
    ps = [r["p_local"] for r in rows]                       # lineas ordenadas de mas dificil a mas facil para el local? deben ser monotonas en el handicap
    assert ps == sorted(ps) or ps == sorted(ps, reverse=True)
    for r in rows:
        pp = r["p_push"]       # fair odds = (1 - P(push)) / P(win): Stake REFUNDS a push on whole-number lines (1/p understated it); p_* include half the push
        assert abs(r["cuota_justa_local"] - (1 - pp) / (r["p_local"] - 0.5 * pp)) < 0.02 and abs(r["cuota_justa_visita"] - (1 - pp) / (r["p_visita"] - 0.5 * pp)) < 0.02
    assert abs(g["ml"]["p_local"] + g["ml"]["p_visita"] - 1) < 1e-3
    assert g["ml"]["p_local"] > 0.5                        # spread local -7.5 (convencion ESPN: negativo = local favorito)


def test_cfb_margin_sim_matches_ladder_logic():
    import portfolio_check as pc, numpy as np
    m = pc.margins_from_lines({"x": -10.0}, "cfb", n=80000)["x"]
    p_easy, p_hard = float(np.mean(m - 7 > 0)), float(np.mean(m - 13 > 0))
    assert p_easy > p_hard and 0.5 < p_easy < 0.8 and 0.2 < p_hard < 0.5


def test_tennis_board_probabilities_coherent():
    import tennis_board as tb
    j = tb.board("Elina Svitolina", "Ann Li", 1.29, 3.6)
    if j["status"] != "OK":
        import pytest; pytest.skip("sin datos de saque")
    assert abs(j["P_gana_a"] + j["P_gana_b"] - 1) < 1e-3
    s = {k: v["P"] for k, v in j["marcador_en_sets"].items()}
    assert abs(sum(s.values()) - 1) < 1e-3
    hs = [x["P"] for x in j["handicap_juegos"] if x["jugador"] == "Elina Svitolina"]
    assert hs == sorted(hs)                                       # mas handicap a favor => cubre mas
    assert 0.5 < tb.devig_power(1.29, 3.6) < 0.8


def test_props_board_key_players_selection():
    import pandas as pd, nfl_props_board as pb
    logs = pd.read_parquet(__import__("pathlib").Path(__file__).parent.parent / "data" / "nfl_player_logs.parquet")
    kp = pb.key_players(logs, "DAL")
    cols = [c for _, c, _ in kp]
    assert "passing_yards" in cols and "rushing_yards" in cols and cols.count("receiving_yards") >= 2


def test_prop_snapshots_name_normalization_and_type_map():
    import prop_snapshots as ps
    assert ps.norm("Chris Godwin Jr.") == ps.norm("Chris Godwin") and ps.TYPE_COL["Total Receptions"] == "receptions"


def test_tennis_margin_tilt_matches_empirical_and_keeps_anchor():
    import tennis_ticket as tt, numpy as np
    ms = tt.match_sim("Elina Svitolina", "Ann Li", 0.78)
    if ms is None:
        import pytest; pytest.skip("sin datos de saque")
    r, off, base = ms
    w = base["_tilt_w"]
    assert w is not None and abs(w.sum() - 1) < 1e-6
    assert abs(float(np.sum(w * (np.asarray(r["winner"]) == 0))) - 0.78) < 0.01                   # P(gana) queda en el ancla del ML
    m = np.asarray(r["margin"])
    assert float(np.sum(w * (m > 5.5))) > float(np.mean(m > 5.5)) + 0.02                         # el simulador crudo subestimaba las colas grandes
    assert 0.40 < float(np.sum(w * (m > 5.5))) < 0.48                                            # empirico de tour (WTA P=.78): .438


def test_portfolio_kelly_reduces_to_classic_and_respects_correlation():
    import portfolio_check as pc
    rng = np.random.default_rng(1)
    # un bet independiente p=.55 @ 2.0 -> Kelly clasico f=(p*o-1)/(o-1)=0.10
    w = (rng.random((200000, 1)) < 0.55)
    k = pc.kelly_stakes(w, [2.0], frac=1.0, cap_total=1.0)
    assert abs(k["kelly_completo_frac"][0] - 0.10) < 0.01
    # dos tickets IDENTICOS (misma pierna): el optimo reparte, no duplica
    w2 = np.repeat(w, 2, axis=1)
    k2 = pc.kelly_stakes(w2, [2.0, 2.0], frac=1.0, cap_total=1.0)
    assert abs(sum(k2["kelly_completo_frac"]) - 0.10) < 0.015
    # EV negativo -> stake 0
    w3 = (rng.random((50000, 1)) < 0.40)
    assert pc.kelly_stakes(w3, [2.0], frac=1.0, cap_total=1.0)["kelly_completo_frac"][0] < 0.005


def test_panel_verdict_blocks_overpriced_and_old_tickets():
    import panel_verdict as pv
    fake = {"sport": "nfl", "parseado": {"legs": [{"date": "Dom, 11 Oct"}]},
            "analisis": {"piernas": [{"leg": "x", "game": "A @ B", "odds": 1.59, "p_final": 0.34}], "P_gana_ticket": 0.34, "P_solo_mercado": 0.34,
                         "P_solo_simulador": 0.34, "EV_pct": -45.9, "EV_pct_IC90": [-53.0, -38.0], "stake": 10}}
    r = pv.panel(fake)
    assert r["veredicto"] == "PASAR"
    assert {a["agente"] for a in r["agentes"]} >= {"precio", "piernas", "correlacion", "calendario", "frescura", "historial"}
    assert pv.juez([{"estado": "WARN"}, {"estado": "WARN"}]) == "RECORTAR"
    assert pv.juez([{"estado": "OK"}]) == "JUGAR"
    five = {"sport": "cfb", "piernas": [{"juego": f"g{i}", "odds": 1.8, "p": 0.55} for i in range(5)]}
    assert pv.a_piernas(pv.normalize(five))["estado"] == "BLOCK"


def test_live_uses_saved_pregame_spread_when_espn_drops_odds():
    import nfl_live
    sp = nfl_live.pregame_spread("SEA", "SF", {})          # ESPN no da cuotas en juegos en curso: debe salir de line_snapshots
    assert sp is None or -20 < sp < 20
    assert nfl_live.pregame_spread("XXX", "YYY", {}) is None
    assert nfl_live.pregame_spread("SEA", "SF", {("SEA", "SF"): {"home_spread": -7.0}}) == -7.0


def test_live_cover_math():
    import nfl_live as L
    lm = {"home_spread": -6.5, "total": 40.0, "p_home_win": 0.72}
    # juego terminado: exacto
    assert L.live_cover(7, 0, lm, True, -5.5) == 1.0 and L.live_cover(3, 0, lm, True, -5.5) == 0.0
    # mas ventaja del mercado en vivo -> mas probabilidad de cubrir; el lado contrario suma ~1
    a = L.live_cover(0, 0.5, lm, True, -2.5); b = L.live_cover(0, 0.5, {**lm, "home_spread": -10.0, "p_home_win": 0.85}, True, -2.5)
    assert b > a
    assert abs(L.live_cover(0, 0.5, lm, True, -2.5) + L.live_cover(0, 0.5, lm, False, 2.5) - 1) < 1e-9
    assert 0 < L.live_cover(3, 0.6, lm, True, -5.5) < 1


def test_total_leg_pregame_symmetry():
    import live_ticket as lt
    g_o = {"team": "m\u00e1s de", "kind": "total", "line": 44.5, "odds": 1.9, "first_listed": "Arizona Cardinals", "second_listed": "Detroit Lions"}
    g_u = {**g_o, "team": "menos de"}
    lines = {("ARI", "DET"): {"total": 44.5, "event_id": None}}
    st = {("ARI", "DET"): {"state": "pre", "score": [0, 0], "gsec": 3600, "poss": None, "detail": "pre"}}
    o, u = lt._total_leg(g_o, lines, st, 1000), lt._total_leg(g_u, lines, st, 1000)
    assert abs(o["p"] + u["p"] - 1) < 1e-3 and abs(o["p"] - 0.5) < 0.02


def test_stale_live_line_is_shifted_by_score_change(tmp_path):
    import json, nfl_live as L
    f = tmp_path / "snaps.jsonl"
    rows = [{"event": "E1", "score_h": 7, "score_a": 14, "live_home_spread": 7.5}, {"event": "E1", "score_h": 7, "score_a": 14, "live_home_spread": 7.5}]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    lm = {"home_spread": 7.5, "total": 50.0, "p_home_win": 0.17}
    adj = L.adjust_stale_line("E1", [7, 21], lm, f)                    # el visitante anoto 7 mas y la linea no se movio
    assert adj["home_spread"] == 14.5 and adj["ajustada_por_marcador"] == -7 and adj["p_home_win"] is None
    assert L.adjust_stale_line("E1", [7, 14], lm, f) == lm              # sin cambio de marcador: igual
    assert L.adjust_stale_line("E9", [0, 0], lm, f).get("sin_historial")  # otro juego: sin historial, se avisa
    # y la probabilidad de cubrir del visitante sube cuando la linea se corrige
    assert L.live_cover(-14, 0.2, adj, False, -2.5) > L.live_cover(-14, 0.2, lm, False, -2.5)


def test_cfb_joint_nested_and_opposite():
    import cfb_live as C
    mk = lambda p, d, v="margin", g="E": {"p": p, "_dir": d, "_var": v, "_gid": g}
    P, notes = C.joint([mk(0.5, 1), mk(0.39, 1)])                      # -3.5 y -7.5 del mismo equipo: manda la mas estricta
    assert abs(P - 0.39) < 1e-9 and notes
    P, _ = C.joint([mk(0.6, 1), mk(0.55, -1)])                          # lados opuestos: intervalo
    assert abs(P - 0.15) < 1e-9
    P, _ = C.joint([mk(0.4, 1), mk(0.5, 1, "total")])                   # margen y total: producto
    assert abs(P - 0.2) < 1e-9
    P, _ = C.joint([mk(0.5, 1), mk(0.5, 1, g="F")])                     # juegos distintos: producto
    assert abs(P - 0.25) < 1e-9
    assert C.joint([mk(0.5, 1), {"p": None, "_dir": 0, "_var": None, "_gid": None}])[0] is None


def test_yards_to_goal_and_sim_start():
    import nfl_live as L
    assert L._yards_to_goal("LAC 13", "DEN") == 13.0          # DEN ataca: el balon esta en la yarda 13 de LAC -> 13 yardas de anotar
    assert L._yards_to_goal("LAC 13", "LAC") == 87.0          # LAC ataca desde su propia 13
    assert L._yards_to_goal(None, "DEN") is None and L._yards_to_goal("??", "DEN") is None
    st = {"score": [17, 20], "gsec": 120, "poss": 1, "yl": 13.0, "down": 4, "dist": 2, "tos": [0, 1]}
    assert L.sim_start(st) == {"score": [17, 20], "gsec": 120, "poss": 1, "yl": 13.0, "down": 4, "ytg": 2, "timeouts": [0, 1]}
    assert L.sim_start({**st, "tos": [None, 1]})["timeouts"] is None


def test_sim_honors_real_possession_in_second_half():
    import nfl_sim_service as ns, numpy as np
    base = {"score": [17, 20], "gsec": 120, "timeouts": [0, 1]}
    den_ball = ns.simulate_matchup("LAC", "DEN", n=1500, return_arrays=True, use_espn=False, start={**base, "poss": 1, "yl": 13.0, "down": 4, "ytg": 2})
    lac_ball = ns.simulate_matchup("LAC", "DEN", n=1500, return_arrays=True, use_espn=False, start={**base, "poss": 0, "yl": 75.0, "down": 1, "ytg": 10})
    pd_ = float((-np.asarray(den_ball["_arrays"][0]) >= 6).mean()); pl_ = float((-np.asarray(lac_ball["_arrays"][0]) >= 6).mean())
    assert pd_ > pl_ + 0.3       # con la bola en zona de gol de campo DEN cubre +6 mucho mas seguido que si la tiene LAC (antes la posesion de la 2a mitad se ignoraba)


def test_market_weight_shrinks_late():
    import live_ticket as lt
    assert abs(lt.w_mkt(1.0) - 0.85) < 1e-9 and abs(lt.w_mkt(0.25) - 0.85) < 1e-9 and abs(lt.w_mkt(0.0) - 0.15) < 1e-9
    assert lt.w_mkt(0.1) < lt.w_mkt(0.2) < 0.85


def test_props_board_excludes_out_players_and_uses_starter_volume():
    import pandas as pd, nfl_props_board as npb
    rows = []
    for wk in range(1, 8):
        rows.append({"team": "BAL", "season": 2026, "week": wk, "position": "QB", "player_display_name": "Star QB", "attempts": 30, "carries": 0, "targets": 0})
        rows.append({"team": "BAL", "season": 2026, "week": wk, "position": "QB", "player_display_name": "Backup QB", "attempts": 3, "carries": 0, "targets": 0})
    logs = pd.DataFrame(rows)
    assert npb.key_players(logs, "BAL")[0][0] == "Star QB"
    assert npb.key_players(logs, "BAL", {"Star QB"})[0][0] == "Backup QB"          # el titular esta Out: el prop pasa al suplente


def test_build_player_ignores_relief_cameos_for_qb():
    import pandas as pd, nfl_sgp_ticket as sg
    rows = [{"attempts": 25 if i % 2 else 2, "carries": 0, "passing_yards": 180 if i % 2 else 10} for i in range(1, 15)]
    full = pd.DataFrame(rows)
    st = sg.starter_games(full, "QB", full.head(17))
    assert len(st) == 7 and st.passing_yards.mean() == 180                          # solo las 7 aperturas
    assert len(sg.starter_games(full.head(5), "QB", full.head(5))) == 5              # menos de 4 aperturas: bitacora completa
    assert sg.starter_games(full, "WR", full).equals(full)                           # otros roles no cambian
    assert sg.starter_games(full, "RB", full).equals(full)                           # RB: SIN filtro por acarreos (seleccionar por la variable que se predice infla a los de rotacion)


def test_sgp_parses_ml_carries_and_anytime_td():
    import nfl_sgp_ticket as sg
    T = ("Multi apuesta del mismo partido (5\nAtlanta Falcons - Baltimore Ravens\ndom, 11 oct 20:20\nAtlanta Falcons\nGanador (incl. tiempo adicional)\n\n"
         "Sobre 18.5 Intentos De Acarreo\nDerrick Henry\n\nSobre 0.5 Touchdown En Cualquier Momento\nBijan Robinson\n\nCuotas\n6,00\nApuesta\n16\nPago\n96\n").replace("\\\n", "\n")
    P = sg.parse_sgp(T)
    kinds = [(l["kind"], l.get("market")) for l in P["legs"]]
    assert ("ml", None) in kinds and ("prop", "Intentos De Acarreo") in kinds and ("prop", "Touchdown En Cualquier Momento") in kinds
    assert P["declared_legs"] == 5 and P["stake"] == 16 and P["payout"] == 96
    assert P["estado"] is None                      # "Ganador (incl. ...)" NO es el estado "Ganador" del ticket
    assert next(v for k, v in sg.STAT_MAP if k in "touchdown en cualquier momento")[0] == "anytime_td"


def test_td_logistic_increases_with_points_and_carries():
    import pandas as pd, numpy as np, nfl_sgp as S
    rng = np.random.default_rng(1); n = 4000
    pts = rng.normal(22, 8, n); car = rng.normal(15, 5, n).clip(5)
    p = 1 / (1 + np.exp(-(-0.3 + 0.06 * (pts - 22) + 0.08 * (car - 15)))); td = (rng.random(n) < p).astype(float)
    pool = pd.DataFrame({"role": "RB", "pts": pts, "car": car, "td": td, "player": "X", "date": pd.Timestamp("2025-01-01")})
    m = S.fit_td(pool); a, b, c = m["coef"]
    assert b > 0.03 and c > 0.04 and abs(a - (-0.3)) < 0.2


def test_sgp_ev_not_reported_when_a_leg_is_unmodelled():
    import nfl_sgp_ticket as sg
    T = ("Multi apuesta del mismo partido (2\nAtlanta Falcons - Baltimore Ravens\ndom, 11 oct 20:20\nSobre 0.5 Algo Raro De Mercado\nDerrick Henry\n\n"
         "Sobre 69.5 Yardas Por Acarreo\nDerrick Henry\n\nCuotas\n3,00\nApuesta\n10\nPago\n30\n").replace("\\\n", "\n")
    r = sg.analyze(T, 3000)
    assert r["status"] == "OK" and r["completo"] is False and r["EV_por_$1"] is None and "EV NO calculado" in r["aviso_EV"]


def test_live_sgp_player_already_over_line_is_not_certain_for_yards():
    import numpy as np, nfl_sgp_ticket as sg
    T = ("Multi apuesta del mismo partido (2\nAtlanta Falcons - Baltimore Ravens\ndom, 11 oct 20:20\nSobre 80.5 Yardas Por Acarreo\nBijan Robinson\n\n"
         "Sobre 18.5 Intentos De Acarreo\nDerrick Henry\n\nCuotas\n3,00\nApuesta\n10\nPago\n30\n")
    live = {"start": None, "f_rem": 0.4, "now": {"Bijan Robinson": {"rushing_yards": 82.0, "carries": 10.0}, "Derrick Henry": {"carries": 20.0}}, "sit": {}, "rb_share": {}}
    r = sg.analyze(T, 3000, live=live)
    ps = {x["leg"].split(" ")[0] + x["leg"].split(" ")[1]: x["p"] for x in r["piernas"]}
    yd = next(x["p"] for x in r["piernas"] if "Acarreo" in x["leg"] and "Bijan" in x["leg"]); ca = next(x["p"] for x in r["piernas"] if "Intentos" in x["leg"])
    assert 0.95 < yd < 1.0          # ya por encima de la linea, pero las yardas netas pueden bajar
    assert ca == 1.0                 # los acarreos solo suben: ya supero 18.5


def test_live_ticket_never_treats_a_missing_leg_probability_as_certain():
    import live_ticket as lt, inspect
    src = inspect.getsource(lt.analyze_text)
    assert "incompleto" in src and "P_t = None if incompleto" in src      # una pierna sin probabilidad deja el ticket sin probabilidad, no en 1.0


def test_ot_tie_reweighting_hits_target_and_keeps_total_mass():
    import numpy as np, ot_bets as ob
    win = np.array([1] * 40 + [-1] * 40 + [0] * 20)                        # 20% de empates en la simulacion
    w = ob.weights(win, 0.08)
    assert abs(w[win == 0].sum() / w.sum() - 0.08) < 1e-9 and abs(w.sum() - 100) < 1e-9
    assert np.allclose(ob.weights(np.array([1, -1, 1, -1]), 0.08), 1.0)    # sin empates: no cambia nada
    now = {"henry": (70.0, 17.0), "bijan": (86.0, 17.0), "penix_yds": 239.0}
    R = {k: np.zeros(4) for k in ("h_car", "h_yds", "h_td", "b_car", "b_yds", "b_td", "pts_h", "pts_a")}; R["win"] = np.array([1, 1, -1, 0])
    R["h_car"] = np.array([2, 2, 2, 0.0]); R["h_yds"] = np.array([6, 6, 6, 0.0]); R["b_td"] = np.array([1, 0, 0, 0.0])
    ev = ob.evaluate(R, now)
    assert ev["T1"] == 0.5 and ev["T2"] == 0.25                              # T1 = ATL gana + Henry >=5 yds y 2 acarreos; T2 = Henry 2 acarreos + TD de Bijan


def test_sim_can_start_inside_overtime_with_real_possession():
    import numpy as np, nfl_sim_service as ns
    st = {"score": [23, 23], "gsec": 249.0, "poss": 1, "yl": 22.0, "down": 2, "ytg": 5, "timeouts": [2, 2], "ot": True}
    r = ns.simulate_matchup("ATL", "BAL", n=1500, return_arrays=True, start=st, use_espn=False)
    M = np.asarray(r["_arrays"][0])
    assert (M < 0).mean() > (M > 0).mean() + 0.2          # BAL con la bola en la 22 rival en OT: gana bastante mas seguido que ATL (con la regla vigente ATL tambien tiene su posesion)


def test_overtime_rule_gives_both_teams_a_possession():
    import numpy as np, nfl_sim_service as ns
    # BAL abre el OT con la bola en la 1 rival; con la regla vigente un TD en la 1a posesion NO termina el juego: ATL tiene su posesion y puede empatar o ganar
    st = {"score": [23, 23], "gsec": 500.0, "poss": 1, "yl": 1.0, "down": 1, "ytg": 1, "timeouts": [2, 2], "ot": True, "ot_first": 1, "ot_drives": 0}
    r = ns.simulate_matchup("ATL", "BAL", n=1500, return_arrays=True, start=st, use_espn=False)
    M = np.asarray(r["_arrays"][0])
    assert (M > 0).mean() > 0.03                                           # con la regla vieja (TD termina) ATL ganaba ~0% desde aqui; ~8% +- 0.7 (n=1500) con la regla vigente: el umbral separa las reglas sin depender del ruido


def test_stake_board_parser_reads_all_sections():
    import stake_board_ev as sb
    T = ("Ganador (incl. prórroga)\n\nAtlanta Falcons\n1,57\n\nBaltimore Ravens\n2,43\nHándicap (incl. prórroga)\nTabla\nTodo\nAtlanta Falcons\nBaltimore Ravens\n\n-3.5\n1,96\n\n3.5\n1,82\n\n-4.5\n2,08\n\n4.5\n1,73\n"
         "Total (incl. prórroga)\nTabla\nTodo\nmás de\nmenos de\n\n44.5\n1,96\n\n44.5\n1,82\n1º Mitad - 1x2\n\nAtlanta Falcons\n1,74\n\nempate\n10,00\n\nBaltimore Ravens\n2,47\n"
         "Atlanta Falcons total (incl. prórroga)\nTabla\nTodo\nmás de\nmenos de\n\n23.5\n1,89\n\n23.5\n1,88\n2nd cuarto - hándicap\nTabla\nTodo\nAtlanta Falcons\nBaltimore Ravens\n\n2.5\n1,48\n\n-2.5\n2,48\nHabrá prórroga\n\nSí\n14,00\n\nNo\n1,04\n")
    P = sb.parse_board(T)
    assert P["teams"] == ("Atlanta Falcons", "Baltimore Ravens") and P["ML"][1] == 1.57 and P["ML"][3] == 2.43
    assert P["HC"] == [(-3.5, 1.96, 3.5, 1.82), (-4.5, 2.08, 4.5, 1.73)] and P["TOT"] == [(44.5, 1.96, 44.5, 1.82)]
    assert P["H11X2"] == (1.74, 10.0, 2.47) and P["TEAMTOT"]["Atlanta Falcons"] == [(23.5, 1.89, 23.5, 1.88)]
    assert P["Q"][2]["hc"] == [(2.5, 1.48, -2.5, 2.48)] and P["OT"] == (14.0, 1.04)


def test_stake_props_parser_and_market_classifier():
    import stake_props_ev as sp
    T = ("Davante Adams (WR)\nTouchdown en cualquier momento\nÚltimos 5:\n1\n0\n2\n0\n0\n0.5\n\nSobre\n2,04\n\nDebajo\n1,67\nYardas de recepción, 1ra mitad\nÚltimos 5:\n23\n0\n145\n71\n27\n27.5\n\nSobre\n1,84\n\nDebajo\n1,83\n"
         "Kam Curl (S)\nBlake Corum (RB)\nIntentos de acarreo\nÚltimos 5:\n9\n10\n12\n6\n5\n7.5\n\nSobre\n2,06\n\nDebajo\n1,66\n")
    P = sp.parse_props(T)
    assert [(p["player"], p["market"], p["line"], p["over"], p["under"]) for p in P] == [("Davante Adams", "Touchdown en cualquier momento", 0.5, 2.04, 1.67),
        ("Davante Adams", "Yardas de recepción, 1ra mitad", 27.5, 1.84, 1.83), ("Blake Corum", "Intentos de acarreo", 7.5, 2.06, 1.66)]
    assert P[0]["last5"] == [1, 0, 2, 0, 0] and sp.classify("Yardas de recepción, 1ra mitad") == ("receiving_yards", "1H") and sp.classify("Recepción más Larga")[0] is None


def test_roster_moves_reassign_player_and_remove_from_old_team():
    import pandas as pd, roster_moves as rm, nfl_props_board as npb
    assert rm.effective_team("Marvin Harrison Jr.", "ARI") == "HOU" and rm.effective_team("Otro Jugador", "ARI") == "ARI"
    assert "Marvin Harrison Jr." in rm.moved_in("HOU") and "Marvin Harrison Jr." in rm.moved_out("ARI")
    rows = [{"team": "ARI", "season": 2026, "week": w, "position": "WR", "player_display_name": n, "targets": t, "attempts": 0, "carries": 0} for w in range(1, 6) for n, t in (("Marvin Harrison Jr.", 9), ("Michael Wilson", 6))]
    ks = [x[0] for x in npb.key_players(pd.DataFrame(rows), "ARI")]
    assert "Marvin Harrison Jr." not in ks and "Michael Wilson" in ks                       # traspasado: ya no es WR de ARI


def test_sgp_same_role_players_are_not_perfectly_correlated():
    import numpy as np, nfl_sgp as S
    mk = lambda nm: {"name": nm, "team": "LA", "role": "WR2", "stat": "val", "log": [30.0, 25.0, 40.0, 20.0, 35.0, 28.0, 33.0, 22.0], "log_exp": (3.0, 47.0), "n_log": 8}
    rng = np.random.default_rng(3); M = rng.normal(3, 13, 6000); T = rng.normal(47, 13, 6000)
    r = S.simulate([mk("A|val"), mk("B|val")], script=(M, T), seed=2, home_team="LA")["stats"]
    c = float(np.corrcoef(r["A|val"], r["B|val"])[0, 1])
    assert c < 0.7          # antes 1.0: ambos copiaban la misma columna de residuos


def test_td_props_of_different_players_are_not_comonotonic():
    import numpy as np, zlib
    a = np.random.default_rng(zlib.crc32(b"Davante Adams|Touchdown")).random(5000) < 0.4
    b = np.random.default_rng(zlib.crc32(b"James Cook III|Touchdown")).random(5000) < 0.4
    assert abs(np.mean(a & b) - 0.16) < 0.03          # independientes dado el guion; con la misma semilla daba 0.40


def test_tilt_total_sube_la_media_y_conserva_enteros():
    import numpy as np, nfl_sim_service as s
    rng = np.random.default_rng(1); H = rng.poisson(22, 20000); A = rng.poisson(20, 20000); OT = np.zeros(20000, bool); B = np.zeros(20000, int)
    import json, tempfile, pathlib
    old_cal = s._CAL
    with tempfile.TemporaryDirectory() as td:                       # the shift lives in data/sim_calibration.json (0 since the weather/total fix): pin it for this unit test
        cal = pathlib.Path(td) / "cal.json"; cal.write_text(json.dumps({"total_shift": 3.3})); s._CAL = cal
        try:
            H2, A2, _, _ = s._tilt_total(H, A, OT, B, 0)
        finally:
            s._CAL = old_cal
    assert 2.5 < (H2 + A2).mean() - (H + A).mean() < 4.0 and abs((H2 - A2).mean() - (H - A).mean()) < 0.5 and H2.dtype.kind == "i"


def test_stake_kb_void_y_promo():
    import stake_kb as kb
    assert abs(kb.void_adjusted_ev(0.30, 3.0, 0.0) - (-0.1)) < 1e-9 and abs(kb.void_adjusted_ev(0.28, 3.5, 0.08) - 0.06) < 1e-9
    assert abs(kb.sgm_void_prob([0.03, 0.05]) - (1 - 0.97 * 0.95)) < 1e-12
    assert kb.promo_ev_pts("nfl", "ml") == 0.0118 and kb.promo_ev_pts("tenis", "ml") == 0.0
    assert "anytime_td" in kb.rules("american_football") and "Periodos" in kb.rules("ice_hockey")["pestañas"]


def test_cfb_without_live_line_uses_the_state_model_with_ball_and_field(monkeypatch):
    import cfb_live as C, nfl_live as L
    monkeypatch.setattr(L, "live_market", lambda *a, **k: None)
    ev = {"id": "E", "home": "Miami Hurricanes", "away": "Texas Tech Red Raiders", "state": "in", "score": [7, 7], "gsec": 1800, "detail": "x", "home_spread": -8.5, "total": 61.5, "sgn": 1.0, "yl": 5.0}
    g = {"kind": "spread", "line": -10.5, "odds": 1.9, "team": "Miami Hurricanes"}
    near = C._leg(g, ev)["p"]
    assert near > C._leg(g, {**ev, "sgn": -1.0, "yl": 80.0})["p"]          # Miami at the 5 covers more often than Texas Tech with the ball at its 20
    m, s = L.state_mean_sd(0.0, 0.5, 8.5, 61.5, 1.0, 5.0, params=C.STATE)
    assert near == pytest.approx(round(1 - L.Phi((10.5 - m) / s), 4))
    old = C._leg(g, {k: v for k, v in ev.items() if k not in ("sgn", "yl")})["p"]   # without ball/field: pregame + score, sd 15.1*sqrt(f)
    assert old == pytest.approx(round(1 - L.Phi((10.5 - 0.5 * 8.5) / (15.1 * 0.5 ** 0.5)), 4))


def test_cfb_state_builder_uses_the_score_before_each_play():
    import build_cfb_live_state as B
    play = lambda per, clk, team, yl, dn, hs, as_: {"period": {"number": per}, "clock": {"displayValue": clk}, "start": {"down": dn, "yardsToEndzone": yl, "team": {"id": team}}, "homeScore": hs, "awayScore": as_}
    d = {"header": {"competitions": [{"competitors": [{"homeAway": "home", "team": {"id": "1"}}, {"homeAway": "away", "team": {"id": "2"}}]}]},
         "drives": {"previous": [{"plays": [play(1, "15:00", "1", 75, 1, 0, 0), play(1, "10:00", "1", 3, 1, 7, 0)]},
                                 {"plays": [play(2, "5:30", "2", 60, 2, 7, 0), play(5, "5:00", "2", 10, 1, 7, 6)]}]}}
    rows = B.summary_states(d)
    assert rows == [[3600, 0, 0, 1, 75, 1], [3300, 0, 0, 1, 3, 1], [2130, 7, 0, -1, 60, 2]]   # la jugada del TD aun no trae los 7; la prorroga no entra
    games = [{"id": str(i), "season": 2024, "spread": -7.0, "total": 55.0, "hs": 30, "as": 20, "rows": [[3600 - 80 * k, 0, 0, 1, 50, 1] for k in range(45)]} for i in range(3)]
    fr = B.state_frame(games)
    assert len(fr) == 3 * B.PER_GAME and fr.mu.iloc[0] == 7.0 and fr.fin.iloc[0] == 10


def test_cfb_board_keeps_the_close_when_the_scoreboard_drops_the_odds_in_play(monkeypatch):
    import io, json as _j, cfb_live as C, nfl_live as L
    comp = lambda side, name, pts: {"homeAway": side, "team": {"displayName": name, "id": "1" if side == "home" else "2"}, "score": str(pts)}
    sb = {"events": [{"id": "401874298", "status": {"displayClock": "2:53", "period": 1, "type": {"state": "in", "detail": "Q1 2:53"}},
                      "competitions": [{"competitors": [comp("home", "Miami Hurricanes", 0), comp("away", "Texas Tech Red Raiders", 0)]}]}]}
    monkeypatch.setattr(C.urllib.request, "urlopen", lambda req, **k: io.BytesIO(_j.dumps(sb).encode()))
    monkeypatch.setattr(L, "summary_pregame_line", lambda eid, league="nfl": (-8.5, 61.5) if (eid, league) == ("401874298", "college-football") else (None, None))
    ev = C.board("2026-12-19")[0]
    assert (ev["home_spread"], ev["total"]) == (-8.5, 61.5)


def test_cfb_late_table_is_from_the_offense_view_and_only_late():
    import build_cfb_live_state as B
    g = {"id": "9", "season": 2024, "spread": -7.0, "total": 55.0, "hs": 24, "as": 20,
         "rows": [[1800, 0, 0, 1, 75, 1], [600, 17, 20, -1, 40, 2], [60, 24, 20, 1, 70, 1]]}
    t = B.late_table([g])
    assert list(t["f"]) == pytest.approx([600 / 3600, 60 / 3600])                 # half time play is not late
    assert list(t["lead_o"]) == [3.0, 4.0] and list(t["mu_o"]) == [-7.0, 7.0]     # away ball up 3 vs home favourite; home ball up 4
    assert list(t["dO"]) == [-7, 0]                                                # away lost by 4 from up 3; home kept the 4


def test_cfb_late_margins_kneel_and_the_leg_uses_them(monkeypatch):
    import cfb_live as C, nfl_live as L
    m = L.late_final_margins(7.0, 1.0 / 60.0, 3.0, 1.0, 70.0, down=1.0, league="college-football")
    # home up 7 with the ball and 1:00 left. ESPN pbp 2023-25: leader up 4-8 with the ball and < 2 min fails to win 6.3% of 2025 test plays, the neighbours say 6.3%;
    # with exactly 7 and < 1:30 history is lower (1.5% of plays, 3.4% of games) and the neighbours (leads 4-10) give ~6%: a known, small overstatement
    assert len(m) == 500 and (m == 7.0).mean() > 0.6 and (m > 0).mean() > 0.92
    assert L.late_final_margins(7.0, 0.5, 3.0, 1.0, 70.0, league="college-football") is None
    monkeypatch.setattr(L, "live_market", lambda *a, **k: None)
    ev = {"id": "E", "home": "Miami Hurricanes", "away": "Texas Tech Red Raiders", "state": "in", "score": [24, 17], "gsec": 60, "detail": "x",
          "home_spread": -3.0, "total": 55.0, "sgn": 1.0, "yl": 70.0, "down": 1.0}
    g = {"kind": "spread", "line": -6.5, "odds": 1.9, "team": "Miami Hurricanes"}
    r = C._leg(g, ev)
    assert r["p"] == pytest.approx(round(float((m - 6.5 > 0).mean()), 4)) and "vecinos" in r["fuente"]


def test_cfb_live_total_without_a_live_line_adds_the_points_already_scored(monkeypatch):
    import cfb_live as C, nfl_live as L
    monkeypatch.setattr(L, "live_market", lambda *a, **k: None)
    ev = {"id": "E", "home": "Miami Hurricanes", "away": "Texas Tech Red Raiders", "state": "in", "score": [21, 14], "gsec": 1800, "detail": "x", "home_spread": -8.5, "total": 61.5}
    r = C._leg({"kind": "total", "line": 60.5, "odds": 1.9, "team": "over"}, ev)
    assert r["p"] == pytest.approx(round(1 - L.Phi((60.5 - (35 + 0.5 * 61.5)) / (15.7 * 0.5 ** 0.5)), 4))   # 35 already in, half the pregame total to come


def test_cfb_live_total_state_model_counts_the_ball_near_the_goal(monkeypatch):
    import cfb_live as C, nfl_live as L
    monkeypatch.setattr(L, "live_market", lambda *a, **k: None)
    ev = {"id": "E", "home": "Miami Hurricanes", "away": "Texas Tech Red Raiders", "state": "in", "score": [21, 14], "gsec": 1800, "detail": "x",
          "home_spread": -8.5, "total": 61.5, "sgn": -1.0, "yl": 5.0}
    g = {"kind": "total", "line": 64.5, "odds": 1.9, "team": "over"}
    near, far = C._leg(g, ev)["p"], C._leg(g, {**ev, "yl": 75.0})["p"]
    tb, tvb = C.STATE["total"]["b"], C.STATE["total"]["vb"]
    m = 35 + tb[0] * 0.5 * 61.5 + tb[1] + tb[2] * 0.95 + tb[3] * 0.95 ** 2
    s = max(tvb[0] + tvb[1] * 0.5 + tvb[2] * 0.5 * (61.5 - 55) / 10, 4) ** 0.5
    assert near > far and near == pytest.approx(round(1 - L.Phi((64.5 - m) / s), 4))


def test_nfl_live_total_without_a_live_total_adds_the_points_already_scored(monkeypatch):
    import live_ticket as lt, nfl_live as L
    monkeypatch.setattr(L, "live_market", lambda *a, **k: None)
    monkeypatch.setattr(L, "sim_start", lambda s: None)
    monkeypatch.setattr(L, "_sim", lambda x: (None, None, None))
    g = {"team": "m\u00e1s de", "kind": "total", "line": 44.5, "odds": 1.9, "first_listed": "Arizona Cardinals", "second_listed": "Detroit Lions"}
    lines = {("ARI", "DET"): {"total": 44.5, "event_id": "E"}}
    st = {("ARI", "DET"): {"state": "in", "score": [14, 7], "gsec": 1800, "poss": None, "detail": "Q3"}}
    r = lt._total_leg(g, lines, st, 1000)
    assert r["p"] == pytest.approx(round(1 - L.Phi((44.5 - (21 + 0.5 * 44.5)) / (13.5 * 0.5 ** 0.5)), 4))   # 21 in, half the pregame total to come
