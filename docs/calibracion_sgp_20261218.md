# Calibracion del SGP NFL (2026-12-18)

Datos: `data/wf_2024.jsonl`, `data/wf_2025.jsonl`, `data/wf_2026_live.jsonl` (401 juegos con sim walk-forward y cierre) y nflverse 2006-2026 (5,407 juegos con linea).

1. **El simulador puro no aporta sobre el cierre.** Regresion (resultado - cierre) sobre (sim - cierre): k = -0.25, EE 0.13 (margen); k = -0.26, EE 0.18 (total). Mezcla optima sim/mercado en margen: peso 0 en ambos holdouts (2024 y 2025); RMSE mercado 12.17 y 12.15 contra 13.79 y 13.17 del sim. Coincide con `W_SIM = 0` en `nfl_ticket.py`.
2. **Residuo del cierre:** media +0.15 a +0.43, sd 12.6 a 13.8 por era; sobre 2010+ los totales quedan +0.55 sobre el cierre (sd 13.2).
3. **Estimadores de cover (CV por temporada, train <=2019, test 2020-26):** normal sd 13.1 logloss 0.6531; residuo agrupado 0.6524; kernel por spread 0.6518. Diferencias minimas: el motor de `nfl_fair.py` (numeros clave) es la referencia y no se reemplaza.
4. **Cambio en `nfl_sgp_ticket.analyze`:** (a) aplica `data/nfl_props_calibration.json` (k/s de yardas, logit de TD en cualquier momento) a las piernas de jugador en pregame; antes solo lo hacia `nfl_slate_props`, y las medias crudas de la bitacora salian 10 a 17% sobre lo real; (b) parametro opcional `market={"home_spread", "total"}` que recentra el guion simulado en el numero del mercado con desplazamientos enteros.
5. Efecto sobre un SGP tipico (WR sobre 101.5 yardas + TD del mismo WR + handicap): P conjunta 18.7% sin calibrar, 11.5% calibrada.
