# Soccer: como quitar el margen de las cuotas 1x2 (4,212 partidos, 2024-08 a 2026-12-14)

Datos: `data/soccer/match_stats.csv` (football-data.co.uk, cuotas de cierre, 5 ligas grandes). Solo agregados.

## Margen real del mercado
Media y mediana: **5.6%** (suma de probabilidades implicitas 1.056). El supuesto de 6% usado en analisis de copa era correcto.

## Calibracion del favorito (probabilidad implicita sin margen vs frecuencia real)
| Favorito | n | Proporcional: diferencia real - implicita | Potencia: diferencia |
|---|---|---|---|
| 30 a 45% | 1441 / 1393 | +2.1 | +1.5 |
| 45 a 55% | 1206 / 1059 | +0.4 | -0.7 |
| 55 a 65% | 811 / 888 | -0.1 | -0.6 |
| 65 a 75% | 508 / 519 | +3.3 | -0.1 |
| 75 a 85% | 215 / 286 | +6.2 | +2.7 |

El metodo proporcional (el de `soccer_markets.devig_3way`) subestima a los favoritos fuertes. Los grupos de cada metodo no tienen el mismo n porque los favoritos cambian de bucket.

## Log-loss (menor es mejor)
| Metodo | Log-loss | Mejora vs proporcional (milesimas), IC95 bootstrap |
|---|---|---|
| Proporcional | 0.96989 | - |
| Aditivo | 0.96899 | +0.895 [-0.018, +1.764] |
| Potencia | 0.96897 | +0.915 [-0.041, +1.885] |
| Shin | 0.96914 | +0.747 [+0.133, +1.389] |

Por ano (potencia menos proporcional, milesimas): 2024 +1.03, 2025 +1.64, 2026 +0.10.

## Conclusion
La direccion es la misma los tres anos, pero la mejora es **muy pequena** (menos de 0.001 de log-loss) y el IC95 de potencia incluye el cero. No se cambia `devig_3way` en produccion: el efecto no justifica desajustar calibraciones que se ajustaron con el metodo proporcional. Donde si importa: favoritos fuertes combinados en multiples, porque el error se multiplica. Para esos casos conviene usar potencia como escenario alternativo.
