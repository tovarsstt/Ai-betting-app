#!/usr/bin/env python3
"""smoke_endpoints.py — golpea cada endpoint nuevo con una carga de ejemplo y reporta OK/FALLO + tiempo. Uso: python3 scripts/smoke_endpoints.py [base_url]  (por defecto el puente :5173)."""
import json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5173"
NFL_T = "Jacksonville Jaguars (-5.5)\nHándicap (incl. prórroga)\n1,59\nDom, 11 Oct\n8:30\n\n\nJacksonville Jaguars\nPhiladelphia Eagles\nApuesta\n10\nPago\n15.9\n"
TEN_T = "Svitolina, Elina\nGanador\n1,29\n\nMié, 07 Oct\n8:30\nLi, Ann\nSvitolina, Elina\nApuesta\n10\nPago\n12.9\n"
SGP_T = "Multi apuesta del mismo partido (2\nDallas Cowboys - Tampa Bay Buccaneers\njue, 08 oct 19:15\nSobre 244.5 Yardas por Pases\nDak Prescott\n\nDallas Cowboys (-9.5)\nHándicap (incl. tiempo adicional)\n\nCuotas\n3,2\nApuesta\n5\nPago\n16\n"
TESTS = [
    ("POST", "/api/engine/line-model", {"sport": "nfl", "home": "Dallas Cowboys", "away": "Tampa Bay Buccaneers", "spread": -8.5, "total": 49.5}, lambda j: j.get("status") == "OK"),
    ("POST", "/api/engine/tennis-line", {"p_a": 0.77, "handicap_a": -5.5, "tour": "WTA"}, lambda j: j.get("status") == "OK"),
    ("POST", "/api/engine/prop-line", {"stat": "recepciones_WR", "ewma_stat": 5, "ewma_vol": 7, "line": 4.5}, lambda j: j.get("status") == "OK"),
    ("POST", "/api/engine/portfolio", {"sport": "cfb", "games": {"LSU": -9.5}, "tickets": [{"stake": 5, "legs": [{"game": "LSU", "handicap": -7.5, "odds": 1.85}]}], "n": 20000}, lambda j: j.get("status") == "OK"),
    ("POST", "/api/engine/tennis-board", {"a": "Elina Svitolina", "b": "Ann Li", "odds_a": 1.29, "odds_b": 3.6}, lambda j: j.get("status") == "OK"),
    ("POST", "/api/engine/analyze-ticket-text", {"text": NFL_T, "n_sim": 1500}, lambda j: j.get("sport") == "nfl" and "analisis" in j),
    ("POST", "/api/engine/analyze-ticket-text", {"text": TEN_T}, lambda j: j.get("sport") == "tennis"),
    ("POST", "/api/engine/analyze-ticket-text", {"text": SGP_T, "n_sim": 3000}, lambda j: j.get("sport") == "nfl_sgp"),
    ("GET", "/api/engine/nfl-games", None, lambda j: j.get("status") == "OK"),
    ("GET", "/api/engine/cfb-board", None, lambda j: "juegos" in j),
    ("GET", "/api/engine/soccer-matches", None, lambda j: "partidos" in j),
    ("GET", "/api/engine/nfl-props-board?home=NE&away=LV&n_sim=2000", None, lambda j: j.get("status") in ("OK", "SIM_ERROR")),
    ("POST", "/api/full-board", {"home_team": "A", "away_team": "B", "home_odds": 1.9, "draw_odds": 3.5, "away_odds": 4.2, "over_odds": 1.95, "under_odds": 1.9, "ou_line": 2.5}, lambda j: j.get("success") and j["data"]["total_source"] == "market_total"),
]
bad = 0
for method, path, body, ok in TESTS:
    t = time.time()
    try:
        req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method=method)
        j = json.load(urllib.request.urlopen(req, timeout=300))
        good = bool(ok(j))
    except Exception as e:
        good, j = False, {"error": repr(e)[:100]}
    bad += not good
    print(f"{'OK   ' if good else 'FALLO'} {time.time()-t:6.1f}s {method:4s} {path[:60]}", "" if good else str(j)[:120])
sys.exit(1 if bad else 0)
