"""ticket_router.py — un solo punto de entrada: pega CUALQUIER ticket(s) de Stake; detecta NFL vs college y manda al analizador correcto."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import ticket_parser as tp


LOG = Path(__file__).parent.parent / "data" / "stake_price_log.jsonl"


def log_prices(out: dict) -> int:
    """Cada analisis guarda (juego, linea, cuota de Stake, probabilidad justa, desplazamiento de la linea vs mercado). Con el tiempo se puede medir EL MARGEN REAL de Stake
    por tipo de linea (alterna vs principal) con `scripts/stake_margin_study.py`."""
    import json, time
    rows = []
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    sport = out.get("sport")
    if sport == "nfl" and out.get("analisis"):
        for l in out["analisis"]["piernas"]:
            rows.append({"ts": ts, "sport": "nfl", "leg": l["leg"], "game": l["game"], "market_home_spread": l.get("mercado_ESPN_local"), "odds": l["odds"], "p_fair": l["p_final"]})
    elif sport == "cfb" and out.get("piernas"):
        for l in out["piernas"]:
            rows.append({"ts": ts, "sport": "cfb", "leg": l["leg"], "game": l["juego"], "market_home_spread": l.get("mercado_local"), "odds": l["odds"], "p_fair": l["p"]})
    if rows:
        with LOG.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return len(rows)


def analyze_any(text: str, n_sim: int = 6000) -> dict:
    out = _analyze_any(text, n_sim)
    try:
        log_prices(out)
    except Exception:
        pass
    return out


def _analyze_any(text: str, n_sim: int = 6000) -> dict:
    if "multi apuesta del mismo partido" in text.lower():
        import nfl_sgp_ticket as sg
        r = sg.analyze(text, max(6000, n_sim))
        if r.get("status") != "NO_SGP":
            return {"sport": "nfl_sgp", **r}
    ts = tp.parse_many(text)
    if not ts:
        return {"sport": None, "aviso": "No encontre piernas en el texto. Pega el ticket completo (equipo, handicap, cuota, fecha, equipos, Apuesta, Pago)."}
    import tennis_ticket as tt
    if tt.is_tennis(ts):
        return {"sport": "tennis", "n_tickets": len(ts), **tt.analyze_tickets(ts)}
    import nfl_sim_service as ns
    is_nfl = all(ns.team_code(g.get("first_listed") or "") and ns.team_code(g.get("second_listed") or "") for t in ts for g in t["legs"])
    if is_nfl and len(ts) == 1:
        import nfl_ticket as nt
        return {"sport": "nfl", **nt.analyze_text(text, n_sim)}
    import cfb_ticket as ct
    r = ct.analyze_many(ts, 100_000)
    return {"sport": "cfb" if not is_nfl else "nfl_multi", "n_tickets": len(ts), **r}
