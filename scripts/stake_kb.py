#!/usr/bin/env python3
"""stake_kb.py: lo que el motor SABE de Stake (leido de stake.com/es/policies/sportsbook, /promotions y los tableros reales el 2026-10-12). Solo hechos de la pagina; lo medido lleva su fuente.
Uso: import stake_kb as kb; kb.void_adjusted_ev(p_win, odds, p_void); kb.promo_ev_pts('nfl','ml'); kb.rules('american_football') ; kb.KB (dict completo)"""
from __future__ import annotations
KB = {
    "fuente": "stake.com/es/policies/sportsbook + /es/promotions/category/sports + tableros LAR-BUF/NBA/NHL/tenis (2026-10-12)",
    "general": {
        "mercados_incluyen_prorroga": "NO salvo que el titulo diga 'incl. prorroga' (Ganador/Handicap/Total incl. prorroga = SI; 1x2 reglamentario = NO; cuartos/mitades = NO).",
        "push_2_vias": "Mercado Ganador de 2 salidas con empate -> void. Total/Handicap con linea exacta (entera) y resultado = linea -> void (reembolso).",
        "pospuesto": "Se completa en <48h -> vale; si no -> void (NFL: void salvo que se juegue en la misma semana Jueves-Miercoles).",
        "cashout": "Disponible en simples y multis seleccionados; NO en Same Game Multi (SGM); demora; puede quitarse a quien abuse de movimientos prepartido.",
        "stake_shield": "Protege multis por N piernas perdedoras (pago fijo reducido). NO admite: SGM, player props, live, outrights, algunas lineas; sin cashout.",
        "auto_accept": "Por defecto 'no aceptar cambios de cuota'; opciones: aceptar cualquiera / solo si sube.",
        "anulaciones": "Stake puede anular por error de precio/tecnico, mercado abierto con resultado ya conocido, marcador o tiempo erroneo (>89s NFL, >2min NBA/NHL). Las apuestas anuladas no cuentan para wager/VIP.",
        "sgm": "Si UNA seleccion de un SGM se anula, TODO el SGM se anula (reembolso). SGMs combinados: cada SGM es una 'pierna'; solo se anula el SGM afectado y la cuota se recalcula con las demas. La seleccion anulada manda sobre perdidas.",
        "margen_medido": {"props_balanceadas": 0.09, "principales_ML_spread_total": "~0.05", "alternas_cuota_3_a_5": 0.147, "fuente": "HAR 2026-10-12 (2,740 lineas) + tablero LAR-BUF"},
    },
    "deportes": {
        "american_football": {
            "pestañas": ["Principal", "Lideres", "Multiple en el mismo juego", "Apuestas al Jugador", "Equipo/Partido", "Seleccion rapida", "Mitad", "Cuartos", "Especiales"],
            "prorroga": "Props de jugador y mercados de equipo/partido INCLUYEN prorroga; cuartos/mitades NO (solo puntos del periodo); el periodo debe completarse. Primera mitad = Q1+Q2.",
            "anytime_td": "Cuentan SOLO TD de recepcion y acarreo (QB que corre cuenta; QB que pasa no; retornos y TD defensivos NO).",
            "dnp": "Jugador debe tener >=1 snap (incl. special teams) o aparecer; 'Did Not Play/Not Active' -> void (y el SGM entero). Props de cuarto/mitad: valen aunque no juegue ese periodo salvo 0 snaps en TODO el juego.",
            "stats": "Yardas de equipo segun boxscore NFL.com; tackles solo en jugadas defensivas.",
            "ganador": "Ganador (incl. prorroga): empate en 2 vias -> void.",
        },
        "basketball": {"pestañas": ["Principal", "Multiple en el mismo juego", "Apuestas al Jugador", "Equipo/Partido", "Seleccion rapida"], "prorroga": "Mercados NO incluyen OT salvo indicacion; player props y equipo/partido SI.", "dnp": "Jugador con minutos segun NBA.com -> vale; si no -> void."},
        "ice_hockey": {"pestañas": ["Principal", "Multiple en el mismo juego", "Apuestas al Jugador", "Seleccion rapida", "Periodos", "Goles", "Combinacion"], "prorroga": "Mercados = tiempo reglamentario salvo periodo/OT/penales; un shootout suma 1 gol al ganador y al total; props pre-partido incluyen OT sin penales.", "dnp": "Jugador con tiempo de juego segun NHL.com."},
        "baseball": {"prorroga": "Props y equipo/partido incluyen extra innings; handicap/total/1x2 exigen todas las entradas programadas (void si no); Winner pre-partido vale desde 5 entradas (4.5 si local gana).", "dnp": "Jugador debe estar en el lineup inicial; abridor = quien lanza el primer lanzamiento."},
        "tennis": {"pestañas": ["Principal", "Multiple en el mismo juego", "Sets", "Juegos", "Competitor"], "retiro": "Retiro/descalificacion/walkover -> TODOS los mercados void salvo los ya determinados incondicionalmente. Tie-break/super tie-break cuenta como 1 juego. Cambio de superficie/sede/horario: las apuestas valen.", "fuente": "Resultados oficiales ATP/WTA (Grand Slam: el torneo)."},
        "tennis_mercados": {
            "prepartido_principal": ["Ganador", "Gana un set (cada jugador)", "Handicap de Set", "Handicap de juego", "Partidos totales", "Marcador exacto", "Doble resultado (Primer set/Partido)", "Ganador y total", "1st set - ganador", "2nd set - ganador"],
            "prepartido_sets": ["Total sets", "Sets exacto", "Cualquier set a cero"],
            "prepartido_competitor": ["Total juegos por jugador", "Gana exactamente 1 set"],
            "en_vivo": ["Ganador", "Ganador del set en juego", "Ganador del juego N (siguientes)", "Handicap de juego", "Partidos totales", "Habra un tiebreak", "Total juegos por jugador", "Gana un set"],
            "sgm": "pestaña 'Multiple en el mismo juego' (cotiza correlacion; el cupon normal multiplica cuotas)",
            "margen_ml_prepartido": "3.5-6.3% (14 partidos ATP/WTA, 2026-10-12)", "margen_ml_en_vivo": "5.1-9.3%, sube en los extremos (favorito a 1.12 = 9.3%)",
            "ui": "el icono SVG junto al nombre en /es/sports/live/tennis marca quien SACA; solo se actualiza al recargar la pagina (sus websockets fallan en la extension)",
        },
        "mma": {"ganador": "Empate (mayoritario/tecnico) -> void en Ganador; 1x2 lo incluye. Decision tecnica = no llego a la distancia. DQ cuenta como KO/TKO. Stats de ufcstats.com (golpes significativos).", "total_rondas": "Media ronda = 2:30; terminar en exactamente 2:30 de la ronda 3 = Over 2.5."},
        "soccer": {"prorroga": "Mercados = 90' + descuento; prorroga y penales NO cuentan salvo indicacion.", "player_markets": "Sure Sub: la apuesta pasa al sustituto (una vez). Jugador que no inicia ni entra -> void; entra desde el banco -> vale."},
    },
    "promos": [
        {"id": "nfl_3q_refund", "deporte": "nfl", "hasta": "2027-02-13", "mercado": "Ganador (incl. prorroga), SIMPLE, prepartido", "regla": "Si tu equipo gana por >=10 al terminar el Q3 y pierde, te reembolsan hasta $100", "limites": {"min_apuesta_usd": 5, "max_reembolso_usd": 100, "solo": "primera apuesta por partido/usuario/hogar", "no": "cashout ni apostar a ambos lados"}, "valor_pts_ev": 0.0118, "valor_fuente": "nflverse 2018-25 (n=2127): P(equipo lidera>=10 tras Q3 y pierde)=1.18% por equipo-juego; simulador 1.06-1.21%"},
        {"id": "mlb_9th_refund", "deporte": "mlb", "hasta": "2026-10-30", "regla": "Reembolso si tu seleccion va ganando al empezar la 9a entrada y pierde", "valor_pts_ev": None, "valor_fuente": "por medir con play-by-play MLB"},
        {"id": "ufc_split_decision", "deporte": "ufc", "hasta": "2026-12-30", "regla": "Reembolso en Ganador si tu seleccion pierde por decision dividida", "valor_pts_ev": None, "valor_fuente": "por medir (tasa de decisiones divididas)"},
        {"id": "soccer_min90", "deporte": "soccer", "hasta": "2027-06-10", "regla": "Pago en el minuto 90 en torneos seleccionados (ver T&C)", "valor_pts_ev": None},
        {"id": "boosted_odds", "deporte": "mlb/nhl/soccer", "hasta": "MLB 2026-10-31, NHL 2027-04-30, Futbol 2027-06-30", "regla": "Cuotas mejoradas en mercados seleccionados", "valor_pts_ev": "depende del mercado: comparar contra el precio justo"},
    ],
}


def rules(sport: str) -> dict:
    return KB["deportes"].get(sport, {})


def void_adjusted_ev(p_win: float, odds: float, p_void: float = 0.0) -> float:
    """EV por $1 cuando una pierna/SGM puede anularse (reembolso): P(void) devuelve la apuesta. p_win = P(gana Y no se anula). EV = p_win*odds + p_void - 1."""
    return float(p_win * odds + p_void - 1.0)


def sgm_void_prob(p_dnp_by_player: list[float]) -> float:
    """P(SGM entero anulado) = 1 - prod(1 - P(DNP_i)): un solo jugador inactivo anula todo el SGM."""
    out = 1.0
    for p in p_dnp_by_player: out *= (1.0 - p)
    return 1.0 - out


def promo_ev_pts(sport: str, market: str = "ml") -> float:
    """Puntos de EV por $1 que agrega la promo vigente (solo valores MEDIDOS; 0 si no hay)."""
    for p in KB["promos"]:
        if p["deporte"] == sport and p.get("valor_pts_ev") and market == "ml": return float(p["valor_pts_ev"])
    return 0.0


if __name__ == "__main__":
    import json; print(json.dumps(KB, ensure_ascii=False, indent=1)[:3000])
