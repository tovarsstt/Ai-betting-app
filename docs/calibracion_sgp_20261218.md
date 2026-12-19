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

**Props por jugador (`nfl_prop_direct.py`).** Prediccion = regresion sobre media 17, media 5, juegos y guion (puntos esperados del equipo y total); la dispersion es la distribucion empirica de y/prediccion. Fuera de muestra (entrena <=2024, prueba 2025-26, lineas 0.6 a 1.4 de la prediccion): P(over) pronosticada contra real: recepcion 0.432 vs 0.390 en la mediana, acarreo 0.427 vs 0.411, pase 0.477 vs 0.483. MAE 24.7, 26.0 y 54.2 yardas (la media cruda da 24.8, 27.1 y 56.8). El sesgo por temporada cambia de signo (recepcion +0.022, -0.019, +0.058, +0.010 en 2023 a 2026): el margen de error realista por pierna es +-0.04, no se corrige con una constante.

**Cambio de arquitectura en `nfl_sgp_ticket.analyze`.** El simulador aporta solo la dependencia entre piernas (rangos). Marginales: margen y total desde `nfl_fair` (mapeo por cuantiles, con numeros clave y precio) y yardas de cada jugador desde `nfl_prop_direct` (con el factor por ausencias). `NFL_PROP_DIRECT=0` y `NFL_PROPS_CAL=0` desactivan cada parte.

**Aviso de datos.** La bitacora `data/nfl_player_logs.parquet` (ignorada por git) estaba sin la mayor parte de la semana 14 de 2026; se refresco desde nflverse `stats_player_week_2026` (semanas 1-13 coinciden exactas). Los numeros de props anteriores a esta ronda usaban la bitacora vieja.
