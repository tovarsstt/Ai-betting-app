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

**TD de RB (`nfl_prop_direct.fit_rb_td`).** Antes el TD de un RB salia del simulador de acarreos con la recalibracion general de TD. Ahora tiene modelo directo como WR/TE: logistica sobre su tasa propia de partidos con TD (ultimos 17, encogida a 0.25), acarreos y targets por juego (ultimos 6) y puntos esperados del equipo. 3,470 partidos de RB; entrenado 2022-24 y probado 2025-26: log-loss 0.625 contra 0.667 de la constante; predicho/real por quintil 0.22/0.25, 0.30/0.31, 0.37/0.32, 0.45/0.42, 0.60/0.63. La parte del equipo en acarreos a la 5 o menos no agrega nada sobre el volumen. Tabla `data/nfl_rb_games.parquet` (`scripts/build_nfl_rb_games.py`). Ejemplo PIT-BAL: Warren 0.369 -> 0.401, Henry 0.389 -> 0.463.

**Probado y descartado esta ronda.** Defensa rival (yardas permitidas al grupo, ultimos 10 juegos, encogida) en las props pre partido: recepcion igual (0.6176), acarreo peor (0.602 -> 0.605), pase apenas mejor (0.4975 -> 0.4931); el total y los puntos esperados del mercado ya la traen. Volumen en vivo (targets/acarreos que lleva contra lo esperado): recepcion igual, acarreo peor al final (0.570 -> 0.577), pase apenas mejor (0.583 -> 0.579).

**Dependencia spread-props de la SGP, verificada.** Real 2022-26 (residuo del margen contra el spread y yardas sobre la prediccion directa): RB Spearman 0.28 (si cubre, supera su prediccion 0.54 contra 0.33; alza 1.25), WR/TE 0.05 (WR1 0.09; alza 1.03-1.04), QB 0.10 (alza 1.06). El simulador en cuatro partidos del 2026-12-20 (TEN-IND, PIT-BAL, NYG-CLE, DEN-LV): RB 0.31-0.33, WR 0.05-0.12, QB 0.05-0.10. Coincide dentro del ruido; no se corrige.

## Quinta ronda (2026-12-19 noche): college en vivo

**Modelo de estado para college sin linea en vivo (`cfb_live._leg`, `data/cfb_live_state.json`).** Antes, si DraftKings en vivo no respondia, college usaba solo marcador y reloj (actual + f*spread, sd 15.1*sqrt f). Ahora usa la misma forma del modelo de estado de la NFL con parametros propios: bola, yarda, marcador y efecto de ventaja. Play by play de ESPN de 2,595 partidos FBS 2023-25 (40 jugadas por partido, marcador ANTES de la jugada; `scripts/build_cfb_live_state.py`). Entrenado 2023-24 y probado en 2025 (915 partidos), log-loss de lineas alternas: 0.3092 -> 0.3009; por tramo de tiempo restante: 0-10% 0.186 -> 0.166, 10-30% 0.228 -> 0.215, 30-60% 0.304 -> 0.298, 60-100% 0.391 -> 0.387. La varianza ajustada libre sale 1.0 + 228*f (sd del juego completo 15.1), asi que la escala sqrt(f) queda validada para college. Bola en la 5 rival a mitad de juego vale +3.9 puntos de margen final.

**Cierre de college con el juego en curso.** El scoreboard de ESPN quita las cuotas cuando empieza el partido; antes eso dejaba la pierna "sin linea". Ahora `nfl_live.summary_pregame_line(evento, liga)` sirve tambien a college (pickcenter del resumen, luego core odds) y se salta el proveedor "Live Odds", que es la linea en vivo y no el cierre.

**Final de partido en college con vecinos historicos.** Igual que en la NFL, con 18 minutos o menos y sin linea en vivo, el spread/ML de college sale de las 500 jugadas historicas mas parecidas (tiempo, yarda, ventaja, spread y down desde la ofensiva; `data/cfb_late_states.npz`, 132,113 jugadas FBS 2023-25) en vez de la normal. Prueba 2025: log-loss 0.1751 -> 0.1562; zona roja con 3.6 minutos o menos 0.276 -> 0.169. Lider de 4 a 8 con la bola y menos de 2 minutos: predice 6.3% de no ganar, real 6.3%. Limite conocido: con ventaja exacta de 7 y menos de 1:30 la historia da 1.5% por jugada (3.4% de partidos) y los vecinos ~6%. Mezclar con la normal no ayuda en la NFL (0.355 -> 0.356 con 15% de normal); en college empata, se deja puro.

**Bug corregido: total en vivo sin total en vivo de DK.** En college (`cfb_live`) y en la NFL (`live_ticket._total_leg`), si DraftKings no daba total en vivo se usaba el total PREGAME como si fuera el total final, sin sumar lo ya anotado. Ahora la media es lo anotado + f * total pregame. En college ademas va con bola y yarda (la bola cerca de la end zone suma puntos sea de quien sea): prueba 2025 log-loss 0.4114 -> 0.4080, ultimo 10% del juego 0.212 -> 0.189.

## Sexta ronda (2026-12-20 madrugada): futbol en vivo

**Modelo nuevo de goles restantes (`soccer_live.remaining_goal_matrix`, `data/soccer/live_model.json`).** Antes: lambda restante = lambda prepartido x (95 - minuto)/95, goles parejos en el tiempo, sin marcador ni rojas, y el partido "terminaba" en el 95. Datos: 11,094 partidos (Premier, Championship, LaLiga, Bundesliga, Serie A, Ligue 1, 2021-26) con el minuto de cada gol y roja (scoreboard diario de ESPN) y las lambdas prepartido sacadas del cierre de Pinnacle (1X2 y mas/menos 2.5 sin margen, football-data.co.uk). Ajuste por maxima verosimilitud de proceso de Poisson (`scripts/build_soccer_live_model.py`). Lo que muestran los datos:
- Los primeros 5 minutos traen 31% menos goles que el promedio; el segundo tiempo 54.7% de los goles (el reloj plano decia 52.6% al descanso).
- El descuento es un tramo propio: el del 1T trae 2.9% de los goles y el del 2T 6.7% (como 6 minutos normales). Dentro del descuento del 2T, la mitad de sus goles llega despues del +3.
- El que pierde por uno anota x1.12 y por dos x1.09; el que gana por uno x0.96 y por dos x0.94.
- Con un jugador menos se anota x0.54; con uno mas x1.66.

El calculo es exacto (recursion sobre la grilla de marcadores en pasos de 30 segundos, la tasa cambia con cada gol). Validacion entrenando 2021-24 y probando 2024-26 (4,695 partidos) en 11 momentos (10' a 90'+2'): log-loss 1X2 0.6539 -> 0.6450, "un gol mas" 0.5119 -> 0.5037, "dos goles mas" 0.4387 -> 0.4341; mejor en los 11 momentos. En el minuto 0 queda igual al prepartido (0.9807 -> 0.9800).

Ejemplos (lambdas 1.5 y 1.1): 0-1 al 70': empate 0.211 -> 0.241; 1-0 al 88': gana el local 0.930 -> 0.909; 1-0 al 90'+3': 0.978 -> 0.955; 0-0 al 30' con roja del local: gana el local 0.412 -> 0.156, visitante 0.262 -> 0.540.

`fetch_live_state` ahora lee el descuento ("90'+3'"), el medio tiempo y las rojas de ESPN; `/soccer-live` acepta `added`, `red_home` y `red_away`. `lambdas_from_market` sigue invirtiendo el Poisson independiente de la patada inicial (la definicion con que se ajustaron las lambdas). `ever_leads_prob` (1UP/2UP): ver el parrafo siguiente.

**1UP / 2UP (`soccer_live.ever_leads_prob`).** Antes: simulacion de dos Poisson independientes con el reloj plano. Ahora: la misma recursion exacta del modelo en vivo, sacando la masa que llega a la ventaja en el momento en que llega (con marcador, rojas y descuento). Prueba 2024-26 en 5 momentos (0', 30', MT, 60', 75'): mejor en todos, local y visitante (1UP local al 30': 0.4246 -> 0.4186). Aun asi la Poisson del cierre subestima el 1UP unos 2 puntos, estable en 2021-24 (real 55.4%, modelo 53.4%) y 2024-26 (55.8% contra 53.9%), sobre todo en favoritos; un desplazamiento de +0.108 en logit ajustado en 2021-24 lo calibra y baja el log-loss de 2024-26 de 0.4967 a 0.4955. En 2UP no mejora (0.3424 igual) y no se aplica. Ejemplo lambdas 1.5 y 1.1: 1UP local prepartido 0.612 -> 0.642, visitante 0.449 -> 0.479, 2UP local 0.292 -> 0.278; local 0-1 al 30': 0.194 -> 0.245.

## Septima ronda (2026-12-20): futbol prepartido con la matriz del modelo en vivo

**Mercados derivados prepartido (`soccer_markets.live_score_matrix`).** Antes, `scan_slate`, `/full-board` y `/predict-soccer` (con cuotas) armaban la matriz de marcadores con Dixon-Coles rho -0.06. Ahora usan la matriz del modelo en vivo en el minuto 0 (tramos del partido y efecto del marcador: el que pierde ataca mas), con las lambdas ancladas al mismo cierre (local, visitante y mas 2.5; `soccer_total_anchor.fit_anchored(..., live=True)`). Prueba en 16,856 partidos de cierre de Pinnacle 2019-26 (seis ligas), cada matriz anclada a los mismos tres precios:

| mercado | real | DC -0.06 | vivo | log-loss DC | log-loss vivo |
|---|---|---|---|---|---|
| ambos marcan | 53.8% | 51.9% | 54.0% | 0.6820 | 0.6812 |
| 0-0 | 6.6% | 7.5% | 7.0% | 0.2390 | 0.2384 |
| 1-1 | 12.3% | 11.7% | 12.1% | 0.3695 | 0.3693 |
| 2-1 | 8.9% | 8.1% | 8.5% | 0.2979 | 0.2974 |
| local marca | 77.0% | 75.8% | 77.0% | 0.5084 | 0.5081 |
| visitante marca | 70.2% | 68.5% | 70.0% | 0.5802 | 0.5795 |
| local gana por 2+ | 21.7% | 23.6% | 22.0% | 0.4695 | 0.4684 |
| visitante gana por 2+ | 14.1% | 14.9% | 13.6% | 0.3626 | 0.3624 |
| empate | 25.5% | 25.0% | 25.8% | 0.5607 | 0.5607 |

Suma de log-loss de 15 mercados derivados: 6.9945 -> 6.9902; solo 2019-21 (temporadas fuera del ajuste del modelo en vivo): 7.0151 -> 7.0122. Marcador exacto: 2.8710 -> 2.8687. Mas 1.5 y mas 3.5 quedan iguales (0.5340/0.5341 y 0.5839/0.5839).

Notas honestas:
- Tres precios y dos lambdas: es minimos cuadrados. La matriz en vivo trae un poco mas de empate, asi que local y visitante quedan ~0.5 puntos debajo del 1X2 del mercado. No cuesta nada medido: local 0.61374 contra DC 0.61385, empate 0.56067 contra 0.56071, 1X y X2 iguales a DC. El ML se sigue cotizando con el 1X2 sin margen, no con la matriz.
- `/full-board` multiplicaba "gana por 2+" de DC por una razon real/modelo (`_h2_ratio`). Con la matriz en vivo no se aplica: DC con razon y vivo sin razon empatan (local 0.46834 contra 0.46839, visitante 0.36230 contra 0.36239) y la razon se habia ajustado sobre datos que se solapan con esta prueba.
- Pasar un `rho` explicito en `/full-board` o `/predict-soccer` sigue dando Dixon-Coles con ese rho (y la razon en `/full-board`). La simulacion opcional de `/predict-soccer` sigue siendo Dixon-Coles.

## Octava ronda (2026-12-20): corners con datos reales

**Antes** (`soccer_markets.estimate_corners`): total de corners = 3.57 x (lambda local + lambda visitante), Poisson. Nunca se habia medido. Medido ahora en 5,196 partidos 2024-27: en las lineas de total es peor que una moneda (mas 9.5: log-loss 0.7277, moneda 0.693). El total de corners casi no sigue al total de goles: en el quintil donde la regla decia 7.9 hubo 9.2 corners, donde decia 12.1 hubo 10.3. Y por equipo los corners tienen mucha mas varianza que Poisson (local: media 5.4, varianza 8.7) y el del local y el del visitante se mueven en contra (correlacion -0.25).

**Ahora**: binomial negativa para total, local y visitante con intercepto por liga y los precios del partido (local/visitante y mas 2.5, leidos de la matriz del modelo en vivo), ajustada en 16,862 partidos de football-data.co.uk 2019-27 (`scripts/build_soccer_corners_model.py`, `data/soccer/corners_model.json`). Validacion entrenando 2019-24 y probando 2024-27, con la funcion de produccion y las lambdas ancladas igual que en produccion:

| linea | regla vieja | modelo nuevo |
|---|---|---|
| total mas 8.5 | 0.6967 | 0.6551 |
| total mas 9.5 | 0.7277 | 0.6853 |
| total mas 10.5 | 0.7098 | 0.6660 |
| total mas 11.5 | 0.6391 | 0.6000 |
| local mas 3.5 / 4.5 / 5.5 | 0.5941 / 0.6859 / 0.6873 | 0.5662 / 0.6474 / 0.6468 |
| visitante mas 3.5 / 4.5 / 5.5 | 0.6752 / 0.6797 / 0.6000 | 0.6464 / 0.6479 / 0.5682 |

Calibracion en la prueba: total mas 9.5 predice 51.9%, real 51.4%; local mas 4.5 57.6% contra 57.1%. El favorito saca mas corners (lambdas 2.2 y 0.8: 6.7 contra 3.4). La Premier y la Championship dan ~0.4 corners mas por partido que la Bundesliga y LaLiga; `/full-board` y `/predict-soccer` aceptan `league` (codigo E0/SP1/... o llave de Odds API), sin liga usa el promedio.

Limites honestos: no hay cuotas de corners en los datos, asi que nunca se probo contra el precio del libro; por eso los corners siguen fuera del ranking de picks. La forma reciente de corners de cada equipo (a favor y en contra respecto a lo esperado) mejora un poco mas (suma de 4 lineas de total -0.0135 +/- 0.0036; 6 lineas por equipo -0.0149 +/- 0.0036), y ya esta en produccion (ver novena ronda).

## Novena ronda (2026-12-20): tarjetas y forma de corners por equipo

**Forma de la liga (`scripts/soccer_league_form.py`).** Baja de football-data.co.uk la temporada anterior y la en curso de la liga (cache de 6 horas, ~2 s la primera vez) y repite los partidos en orden, sin mirar el futuro. Guarda la tasa reciente de amarillas de la liga, la razon real/esperado del arbitro (solo Premier y Championship lo publican), las amarillas propias y provocadas de cada equipo y los corners a favor y en contra de cada equipo respecto a lo esperado. El ajuste (`scripts/build_soccer_form_models.py`) usa exactamente las mismas funciones que produccion, liga por liga.

**Tarjetas (`soccer_markets.estimate_cards`, `data/soccer/cards_model.json`).** Antes no habia precio ("no per-team card-rate feed"). La tasa cambia mucho entre temporadas (Serie A 5.09 amarillas por partido en 2019-20, 3.29 en 2026-27; Premier 2.87 en 2020-21, 4.15 en 2026-27), asi que una tasa fija por liga falla. Binomial negativa con la tasa reciente de la liga, que tan parejo es el partido (mas parejo, mas tarjetas), el arbitro y los equipos. Prueba 2025-27 (3,261 partidos), suma de log-loss de mas 2.5/3.5/4.5/5.5: tasa fija por liga 2.4111, tasa reciente sola 2.3862, modelo completo 2.3394 (-0.047 +/- 0.008 sobre la tasa reciente). Calibracion: mas 3.5 predice 52.7%, real 53.7%; mas 4.5 33.9% contra 34.3%.

**Corners con forma de equipo.** Encima del modelo base de la octava ronda. Prueba 2024-27 (5,564 partidos): lineas de total -0.0127 +/- 0.0033, local -0.0103 +/- 0.0028, visitante -0.0054 +/- 0.0022.

`/full-board` y `/predict-soccer` lo usan cuando se pasa `league` (y `referee` si se sabe). Sin `league`, la liga se deduce de `data/soccer/club_ratings.json` (Premier, LaLiga, Serie A, Bundesliga, Ligue 1) y entonces solo se usa la cache: si aun no esta, se baja en segundo plano y la consulta siguiente ya la tiene, asi el tablero principal (server.ts corta a los 4 s) nunca espera a football-data. Responden `cards` (o null con el motivo en `needs_data`) y `corners.form`. Si football-data no responde o un equipo no se encuentra con certeza, los corners vuelven al modelo base y no hay precio de tarjetas; nunca se inventa. Limites: tarjetas son amarillas como las cuenta football-data (una roja no suma; libros que cuentan la roja como 2 difieren) y no hay cuotas de tarjetas ni de corners en los datos para probar contra el libro.

## Decima ronda (2026-12-20): QB suplente que pasa a titular

**Antes** (`nfl_prop_direct.player_history`): un QB cuyos ultimos 6 juegos promedian menos de 20 pases (relevos, juegos sin lanzar) no era "regular", asi que sus yardas de pase no tenian prediccion directa y el ticket SGP usaba el simulador crudo. Y con la formula de siempre su media de 17 juegos se hunde por los relevos: Dalton salia en 161 yardas despues de lanzar 41 y 40 pases como titular.

**Ahora**: si no es regular, su historial son solo sus juegos con 15 o mas pases (sus titularidades). Una linea de yardas de pase solo existe cuando el QB es titular, asi que sus relevos no dicen nada. Los titulares regulares no cambian: usar solo titularidades tambien con ellos fue un empate (pinball 20.98 contra 20.92, pero cola alta peor calibrada).

Validacion con la funcion de produccion (coeficientes entrenados 2022-24, prueba 2025-26, titular segun el QB de nflverse schedules): 54 juegos de suplentes titulares que antes no tenian prediccion. Con la formula vieja el error medio era 83 yardas (prediccion media 146 contra 199 real); ahora 66 yardas (190 contra 199), pinball 31.0 a 23.8. Calibracion: linea en 0.8 de la prediccion predice 72.9%, real 74.1%; en la prediccion 51.3% contra 59.3%; en 1.2 30.2% contra 35.2% (n=54, error estandar ~7 puntos: todavia algo bajo, pero dentro de ~1 error estandar). Reentrenar los coeficientes solo con titulares mejora un poco mas el pinball (21.1 a 20.7 en todos) pero necesita el QB titular dentro de la bitacora; queda pendiente.

**Yardas de recepcion de RB.** El ticket SGP valuaba las yardas de recepcion de un RB con el modelo de WR/TE (si tenia 4 o mas targets por juego) o con el simulador crudo. Ahora tienen su propio modelo (`rbRecY`, RBs con 3 o mas targets por juego; `nfl_prop_direct.stat_for` elige el modelo segun la posicion). Prueba 2025-26 con coeficientes 2022-24, mismas lineas para los dos (la media del jugador redondeada a x.5, y 5 y 10 yardas arriba y abajo): RBs con 4+ targets (295 juegos), el modelo WR/TE predecia 33.1 yardas contra 29.2 reales y P(over) media 56.4% contra 47.0% real, log-loss 0.6755; el modelo RB 25.8 yardas, 42.7% contra 47.0%, log-loss 0.6591. Con 3+ targets (640 juegos): 0.6996 a 0.6396. Todavia queda corto en los RBs de mas volumen (unos 4 puntos), pero el error paso de inflar el over a quedarse un poco abajo.

Probado y descartado esta ronda: ajustar por la defensa rival (yardas que permite en sus ultimos 8 juegos, encogidas a la media) no mejora ninguna de las tres props (pinball pase -0.02 +/- 0.07, carrera +0.005 +/- 0.03, recepcion +0.007 +/- 0.009): el total y el spread del mercado ya lo traen. Un modelo de yardas por tierra de QB quedo sesgado (predice 22.3 contra 20.3 reales; en la linea mediana 50% contra 46%), no se usa.
