# ¿El Elo le gana a la línea de cierre NFL? (2026-12-07)

Motivo: `docs/backtest_2026_20261113.md` reportó que la mezcla sim + Elo cubría el spread **59.2 %** en las semanas 5-9 de 2026 (72 juegos, ±6 pts) y lo llamó "prometedor, no probado". Desde entonces hay más semanas y más historia.

## Prueba (escrita antes de correrla, un solo corte)
`python3 scripts/elo_vs_close.py` (offline; usa `~/.cache/nflverse/games.csv`; no llama a ninguna API de cuotas).
- Elo solo de marcadores, con las constantes de `scripts/nfl_elo.py`, **pregame** (sin ver el resultado del juego), semana ≥ 5.
- H: en `resultado = a + b·línea + c·(Elo − línea)`, c > 0 con p < 0.05, **y** el lado del Elo cubre más de 52.4 % cuando difiere de la línea por 2+ puntos.

## Resultado
| Muestra | n | Error de margen (mercado / Elo) | c (IC95) | Cubre el spread, dif ≥ 2 |
|---|---|---|---|---|
| 2016-2025 | 2,004 | 9.77 / 10.26 | -0.006 (-0.18 a +0.16), p = 0.94 | **49.1 %** (n = 1,032, ±3.1) |
| 2016-2020 | 965 | 9.82 / 10.27 | +0.061 (p = 0.61) | 50.6 % |
| 2021-2025 | 1,039 | 9.73 / 10.25 | -0.080 (p = 0.52) | 47.8 % |
| 2026 sem 5-13 | 128 | 9.08 / 9.26 | +0.211 (p = 0.49) | 49.2 % (n = 65, ±12) |
| 2026 sem 10-13 (nuevos) | 56 | 8.73 / 8.78 | +0.170 (p = 0.72) | 44.0 % (n = 25, ±20) |

## Lectura
- **H no se sostiene.** El Elo no aporta nada que la línea de cierre no tenga (c ≈ 0 con 2,004 juegos) y su lado cubre por debajo del equilibrio de 52.4 %.
- El 59.2 % de las semanas 5-9 es compatible con azar: con 72 juegos el margen de error era ±6 pts.
- **Límite de esta prueba:** mide el Elo **solo**. La mezcla sim + Elo no se volvió a probar porque necesita el simulador (`data/nfl_drive_sim_params.pkl`, perdido con la laptop) y un re-simulado semana a semana. Que el Elo solo no tenga señal hace poco creíble que la mezcla la tenga, pero no lo demuestra.
- Consistente con `docs/auditoria_motor_20261129.md`: nada de lo probado hasta ahora le gana al cierre.
