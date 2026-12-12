# Hallazgos: script del partido, defensa rival y cobertura (2026-12-08)

Idea del usuario: modelar COMO se va a jugar (defensa que permite carrera vs pase, Cover 2, partido disparejo -> el que gana corre) y mover receptores y corredores en direcciones opuestas.
Metodo: ajuste con 2015-2022, evaluacion SOLO con 2023-2026 (nflverse pbp + games.csv; participacion por jugada 2018-2025). Error = MAE en yardas.

## 1. Script (spread, total) + defensa rival, a nivel EQUIPO (2,016 equipo-partidos de prueba)
| Objetivo | Promedio propio | + spread/total | + defensa rival (permitido, EPA) | + proe y ritmo |
|---|---|---|---|---|
| Yardas por pase | 56.1 (R2 .04) | 54.2 (.09) | 53.8 (.10) | 53.7 (.11) |
| Yardas por tierra | 38.2 (R2 .07) | 37.5 (.08) | 37.5 (.09) | 37.3 (.09) |
El script aporta lo mas grande; la defensa rival aporta menos. R2 ~0.1: un partido tiene mucho ruido.

## 2. Cobertura (Cover 2/3/1/4/6, hombre) y caja ligera/pesada como tendencia de la defensa (4,094 equipo-partidos, 2018-2025)
NO mejora, EMPEORA fuera de muestra: pases 53.6 -> 54.5 (con cobertura), carreras 37.8 -> 39.9. Es ruido de muestras chicas.
Descriptivo por jugada: yardas por acarreo segun defensores en la caja: 5 -> 6.03, 6 -> 4.89, 7 -> 4.24, 8 -> 3.52. Yardas por dropback: Cover 3 7.37, Cover 2 6.81, Cover 1 6.73, Cover 0 4.26. La caja manda, pero la decide la ofensiva jugada a jugada; no se predice con la tendencia de la temporada.
Limite: la participacion por jugada (cobertura) no existe para 2026.

## 3. Script PREVIO al partido a nivel JUGADOR (QB 3,899, receptores 13,767, corredores 8,057)
Razon real/promedio segun spread: casi plana (0.91x-1.05x). MAE: QB 62.3 -> 62.3; receptores 26.4 -> 25.9 (-2%); corredores 24.3 -> 24.7 (+1.5%, peor). Un spread de 10 es incertidumbre; no mueve al jugador.

## 4. Script EN VIVO (el efecto grande): ventaja ya en el marcador
Equipo, yardas por pase restantes (holdout 2023-26): al medio tiempo MAE 42.2 -> 38.9; al final del Q3 34.4 -> 30.3; al final del Q1 50.1 -> 50.0 (sin ganancia). Arriba por 14+ al final del Q3: 0.51x; abajo por 14+: 1.42x.
Reajustar con curvas separadas ganando/perdiendo y exponente de tiempo libre: 39.7 -> 39.65 yardas. Sin ganancia: se conserva `pass_script_mult` tal como esta.

## Conclusion
- La intuicion "el que gana corre, el que pierde pasa" es REAL, pero su valor esta en el estado del juego en vivo (marcador y tiempo), no en el pronostico previo ni en la tendencia de cobertura de la defensa.
- A nivel de equipo, spread y total predicen volumen (R2 de .04 a .10); a nivel de jugador individual casi no agregan.
- Sigue sin demostrar ventaja contra el mercado: eso necesita precios de cierre acumulados (job de props en la nube).
