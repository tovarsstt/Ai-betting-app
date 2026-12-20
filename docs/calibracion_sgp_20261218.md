# Calibracion del SGP NFL (2026-12-18)

Datos: `data/wf_2024.jsonl`, `data/wf_2025.jsonl`, `data/wf_2026_live.jsonl` (401 juegos con sim walk-forward y cierre) y nflverse 2006-2026 (5,407 juegos con linea).

1. **El simulador puro no aporta sobre el cierre.** Regresion (resultado - cierre) sobre (sim - cierre): k = -0.25, EE 0.13 (margen); k = -0.26, EE 0.18 (total). Mezcla optima sim/mercado en margen: peso 0 en ambos holdouts (2024 y 2025); RMSE mercado 12.17 y 12.15 contra 13.79 y 13.17 del sim. Coincide con `W_SIM = 0` en `nfl_ticket.py`.
2. **Residuo del cierre:** media +0.15 a +0.43, sd 12.6 a 13.8 por era; sobre 2010+ los totales quedan +0.55 sobre el cierre (sd 13.2).
3. **Estimadores de cover (CV por temporada, train <=2019, test 2020-26):** normal sd 13.1 logloss 0.6531; residuo agrupado 0.6524; kernel por spread 0.6518. Diferencias minimas: el motor de `nfl_fair.py` (numeros clave) es la referencia y no se reemplaza.
4. **Cambio en `nfl_sgp_ticket.analyze`:** (a) aplica `data/nfl_props_calibration.json` (k/s de yardas, logit de TD en cualquier momento) a las piernas de jugador en pregame; antes solo lo hacia `nfl_slate_props`, y las medias crudas de la bitacora salian 10 a 17% sobre lo real; (b) parametro opcional `market={"home_spread", "total"}` que recentra el guion simulado en el numero del mercado con desplazamientos enteros.
5. Efecto sobre un SGP tipico (WR sobre 101.5 yardas + TD del mismo WR + handicap): P conjunta 18.7% sin calibrar, 11.5% calibrada.

## Segunda ronda (2026-12-19): lesiones, QB y props por jugador

Datos nuevos: nflverse `injuries` 2012-2026 y `depth_charts` 2012-2024 (releases publicos).

**Lesiones y QB (3,391 juegos 2012-2024, titulares de depth chart con estado Out/Doubtful).**
- El mercado ya cobra la lesion: con efectos fijos equipo-temporada, un QB1 menos mueve la linea 2.68 puntos (EE 0.21) y el resultado real se mueve 2.70 (EE 0.88). Mismo orden para RB, WR, OL, DB (la linea baja 0.3 a 0.4 por titular).
- Eficiencia del cierre: (resultado - linea) contra titulares fuera por grupo da coeficientes dentro de 2 EE de cero y de signo inestable entre 2012-18 y 2019-24 (QB -1.2 EE 0.8; LB -1.1 EE 0.5 y TE -2.2 en 2019-24 son los unicos con |t|>2 entre 8 pruebas, sin correccion multiple). No hay base para ajustar spread/total por lesiones encima de la linea.
- Caso JAX/HOU (Lawrence Out confirmado 2026-12-18 15:42Z): DraftKings abrio HOU -3, cerro -3.5 con precio -119/-101, ML -155 a -205 y total 43.5 a 40.5. La linea ya incorpora la baja; el 0.42 del simulador puro era un sesgo del simulador, no informacion.
- `nfl_ticket.espn_lines` ahora lee el precio del spread (devig por potencia) y la linea de apertura; `market_pmf(q_cover=)` los pasa al motor `nfl_fair`, que se entreno con ese mismo q (antes se usaba 0.5 y total 44).

**Props: efecto de companeros ausentes (2022-26, 7,669 juegos de receptor y 3,041 de corredor).** Residuo relativo contra el volumen por juego (6 juegos) de companeros Out/Doubtful: +1.14% de yardas de recepcion por objetivo faltante (EE 0.26) y +1.61% de yardas por acarreo por acarreo faltante (EE 0.32). `nfl_sgp_ticket.apply_absence` lo aplica (tope 1.30 y 1.40) cuando se pasa `injuries=`.

**Props por jugador (`nfl_prop_direct.py`).** Prediccion = regresion sobre media 17, media 5, juegos jugados (con cameos) y guion (puntos esperados del equipo y total); la dispersion es la distribucion empirica de y/prediccion. Solo se modela a quien tenia rol regular ANTES del partido (media de los 6 juegos previos >= 4 objetivos, 8 acarreos o 20 pases); la primera version filtraba por el volumen del propio partido predicho y sesgaba (descartaba justo los partidos malos), corregido. Validacion walk-forward por temporada (entrena < temporada, prueba la temporada), error de P(over) en lineas 0.6, 1.0 y 1.4 de la prediccion: recepcion 2024 [+.011, -.007, +.008], 2025 [+.023, +.049, +.041], 2026 [-.016, +.002, -.005]; acarreo 2024 [+.007, -.030, -.038], 2025 [+.005, +.005, +.044], 2026 [+.002, +.032, -.001]; pase 2024 [+.026, +.022, -.014], 2025 [+.040, +.026, +.025], 2026 [+.002, -.038, -.007]. El sesgo cambia de signo por temporada: margen realista por pierna +-0.04, no se corrige con una constante. MAE recepcion 25.6-27.0, acarreo 27-29, pase ~66 yardas.

**TD de receptor (`nfl_prop_direct.fit_td`).** Logistica sobre la tasa propia de partidos con TD (ultimos 17, encogida a 0.12), objetivos por juego (ultimos 6) y puntos esperados del equipo. Fuera de muestra (entrena <=2024, prueba 2025-26) predicho vs real por quintil: .122/.120, .169/.165, .211/.220, .264/.262, .370/.364; logloss .513 vs .535 de la constante. Reemplaza la calibracion ATD en las piernas de TD de WR/TE (JSN 0.465 -> 0.424, Likely 0.276 -> 0.319). Las semillas del adelgazamiento son distintas a las de `calibrate_stats` (misma semilla elegia las mismas filas y no movia la media; hay prueba).

## Tercera ronda (2026-12-19 noche): bug de spreads enteros y modelo en vivo

**Bug en `market_pmf`.** Sumaba un "hfa" de 0.04 a la linea de mercado. En lineas enteras (-3, -7) eso sacaba la linea del entero y `solve_mu` leia P(cubre | sin push) como P(margen >= 4): el favorito ganaba ~1.5 puntos. Con local favorito por 3 a precio parejo el motor daba P(local <= 0) = 0.349; la historia 2015-2026 da 0.405 (262 juegos) y ahora sale 0.41. Prueba contra la historia en `test_nfl_ticket_juice.py`.

**Margen en vivo (`nfl_live.state_mean_sd`).** Media del margen final = actual + k*f*spread + posesion y campo + efecto marcador; varianza segun f y total. 39,200 jugadas nflverse; entrenado 2021-24 y probado en 2025-26 el log-loss pasa de 0.3747 (solo tiempo) a 0.3635. La SGP en vivo usa esta distribucion para el margen (el simulador solo ordena las filas) y toma la linea de cierre del `pickcenter` del resumen ESPN, que sigue publicada con el juego en curso.

**Yardas que faltan en vivo (`nfl_sgp_ticket.live_remaining`).** Media a*f*pred + c*actual y dispersion empirica por fraccion restante, ajustadas en pbp 2022-24 y probadas en 2025-26. La regla vieja (f*media + sqrt(f)*desvio) daba P(over) 0.437 contra 0.324 real con 1/8 de juego en recepcion, y 0.432 contra 0.290 en acarreo; la nueva da 0.331 y 0.293.

**Correlaciones de la SGP pre partido, verificadas con datos 2022-26.** QB sobre su media y WR1/WR2 sobre la suya: alza 1.27 real (el simulador da ~1.34 en TEN-IND). TD y yardas del mismo receptor: alza 1.49 a 1.59 real. Recepcion contra margen: casi plana salvo cuando el equipo pierde por 10 o mas (0.92 de su media); acarreo sube con el margen (1.26 de su media ganando por 10 o mas). No se corrige: las diferencias estan dentro del ruido.

**College football (`cfb_live.py`).** 2,710 partidos FBS 2023-25 con la linea de cierre de ESPN BET (API core de ESPN): sd del margen 15.1 (antes supuesto 15.0) y del total 15.7 (antes 14.5), planas por tamano del spread y total. Con ellas la normal acierta las lineas alternas (favorito -7: real 0.691, normal 0.680).

**TD en vivo.** La regla 1-(1-p)^f subestimaba el final (f=0.125: 0.030 contra 0.039 real; f=0.25: 0.059 contra 0.068) porque los TD se concentran en los minutos finales. Ahora 1-(1-p)^(f*a(f)) con a = 1.08, 1.01, 1.16, 1.32 en f = 0.75, 0.5, 0.25, 0.125 (pbp 2022-26).

**Probado y descartado.** Gradient boosting en vivo (estado completo con down, distancia y tiempos fuera, 2016-24): peor en 2025-26 (log-loss 0.3755 contra 0.3689 del modelo normal); solo gana con menos de 6 minutos.

## Cuarta ronda (2026-12-19, 4to cuarto PHI-SEA)

**Marcador en las props en vivo.** `live_remaining` ignoraba la ventaja del equipo. En pbp 2022-26 pesa mucho al final: con 1/8 de juego, el receptor de un equipo que gana por 9+ supera su ritmo 0.11 de las veces (el modelo decia 0.33) y el que pierde por 4-8, 0.50; el RB que gana por 4-8 lo supera 0.47 (modelo 0.34). Ahora la media que falta se multiplica por un factor por cubeta de ventaja (<=-9, -8..-4, -3..-1, 0, 1..3, 4..8, >=9; encogido con 30 juegos), con su dispersion. Entrenado 2022-24, probado 2025-26, log-loss: recepcion f=0.125 0.624 -> 0.592, f=0.25 0.648 -> 0.623; acarreo f=0.125 0.591 -> 0.570; pase f=0.25 0.632 -> 0.563. Solo acarreo f=0.75 empeora apenas (0.574 -> 0.577).

**Linea de cierre tarde en el juego.** ESPN vacia el `pickcenter` del resumen en los ultimos minutos; el endpoint core de cuotas conserva el cierre y ahora es el respaldo. Sin linea la SGP en vivo no anclaba el margen al modelo calibrado.

**Posesion tras el extra point.** Si ESPN publica un tiempo fuera justo despues de anotar, su campo de posesion sigue en el que anoto; ahora, si la serie de la ultima jugada termino en TD o FG, la bola pasa al rival (recibe la patada).

**Margen en los ultimos 18 minutos (`nfl_live.late_final_margins`).** La normal del modelo de estado inventa cambios chicos de margen con poco reloj: en 2025-26, con 3 a 15 minutos, decia que el lider suma al menos un punto neto el 0.435 de las veces y la realidad es 0.27 (muchas veces nadie anota mas). Ahora, con 18 minutos o menos, el margen final sale de las 500 jugadas historicas mas parecidas (reloj, yarda, ventaja y spread desde la ofensiva, down; 113,028 jugadas nflverse 2016-26 en `data/nfl_late_states.npz`, construidas con `scripts/build_nfl_late_states.py`) y lo que cambio desde ahi: discreto, con saltos de 3 y 7. Error corregido antes de usarlo: `total_home_score` de nflverse es el marcador DESPUES de la jugada, asi que en la jugada de TD el estado ya traia los 6 puntos y la chance de anotar cerca de la zona salia baja; la tabla usa `posteam_score`/`defteam_score` (antes de la jugada). Con eso y una escala de yarda estricta, entrenado 2016-24 y probado 2025-26, log-loss en 9 umbrales 0.385 (normal) -> 0.355; zona roja con 3.6 minutos o menos 0.438 -> 0.293. Lider por 3-8 con 1ra/2da y gol dentro de la 8 y 1:30-3:00: amplia 5+ el 36% en la historia (56 juegos), el modelo da 33%. Limite conocido: lider de 4-8 con la bola y menos de 2 minutos no gana ~3% en la historia y el modelo da ~5%. La SGP en vivo toma los cuantiles de esta muestra en lugar de la normal.

**Marcador antes de la jugada en el modelo de estado.** El mismo error de `total_home_score` (marcador despues de la jugada) estaba en el ajuste de `data/nfl_live_state.json`. Reajustado con `posteam_score`/`defteam_score`: log-loss 2025-26 0.3642 -> 0.3639 y, sobre todo, el valor de tener la bola cerca de la zona sube (en la 5 rival la media del margen sube 4.1 puntos; antes 2.7). Los demas usos de `total_home_score` en el repo son marcadores finales (max por juego) y estan bien.
