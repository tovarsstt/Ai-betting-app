# Validacion UEFA contra el mercado (2026-12-09)

Datos: `data/soccer/uefa_odds.csv` + `uefa_lineups.jsonl` (ESPN, linea DraftKings de partidos terminados, 395 de 567 partidos UEFA).
Recolector: `scripts/fetch_uefa_odds_lineups.py` (idempotente). Walk-forward mensual, ridge 3.0; tramo A < 2026-07, B >= 2026-07.

## 1X2 (log-loss, menor = mejor) — n=376
| | A | B |
|---|---|---|
| Mercado DK | 0.9185 | 0.8898 |
| Modelo ratings | 0.9685 | 0.9659 |
| Mezcla w=0.1 / 0.3 / 0.5 | 0.920 / 0.926 / 0.935 | 0.893 / 0.903 / 0.916 |

El mercado gana tambien en UEFA y mezclar NO ayuda (w=0 es el mejor). Base de precio = mercado; modelo solo cuando no hay cuota.

## Totales
Goles reales 3.28/partido; modelo 3.02; mercado 3.18. Escala UEFA walk-forward k=1.027 mejora log-loss O/U solo 0.001-0.006: no se implementa.

## Alineaciones (n=313 / 206)
Continuidad del XI (jugadores repetidos del partido previo, local - visita) vs (resultado - lo que el mercado ya esperaba): corr +0.110, p(perm)=0.053.
Titulares habituales: corr +0.066, p=0.34. Pista, NO prueba (dos variables probadas, p>0.05). Seguir acumulando datos y repetir.

## Datos
football-data.co.uk habilitado en el entorno (2026-12-09): club_results 4727, match_stats 4163 (cierre domestico).
Bug corregido: `save_cache` ya no borra una liga cuando su descarga falla.
