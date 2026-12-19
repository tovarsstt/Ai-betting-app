# NFL en vivo: dispersion del margen restante (1,021 partidos de temporada regular 2023-26)

Problema: `nfl_live.analytic` y `live_cover` usaban `13.2 * sqrt(f)` (f = fraccion de juego que falta). Con poco tiempo, la regla dejaba las colas demasiado estrechas: con +11 al medio tiempo el simulador daba 95% de ganar y la historia da 84% (lider por 9 a 13 puntos, n=199).

Medicion: marcador y tiempo en cortes cada 5 minutos (11,231 puntos), contra el ganador real. Spread pregame de nflverse como media (beta fijo en 1, la linea del mercado no se reescala).

Ajuste con 2023-24, prueba fuera de muestra con 2025-26:

| Regla | Log-loss fuera de muestra |
|---|---|
| Vieja: sd = 13.2 * sqrt(f) | 0.5093 |
| Nueva: sd = sqrt(15.1 + 175.8 * f) | 0.4969 |
| t de Student (df 7.9) | 0.4959 (sin ventaja real, no se usa) |

Desviacion del margen restante (puntos): f=1 -> 13.8, f=0.5 -> 10.2, f=0.25 -> 7.7, f=0.1 -> 5.7 (la vieja: 13.2, 9.3, 6.6, 4.2).

Limite conocido: en estados con favorito mayor a 85% la nueva regla sigue algo confiada (dice 94% y es 90% real con 25 a 50% del juego por jugar; dice 96% y es 93% con 10 a 25%). La t de Student no lo corrige. No se aplica ningun encogimiento extra porque no esta validado fuera de muestra.

`live_cover` conserva el parametro `sd_full` para quien quiera la regla vieja explicitamente. `live_calibration.py` sigue midiendo la regla vieja a proposito, como referencia.
