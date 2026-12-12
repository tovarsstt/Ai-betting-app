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

## Timing de goles y dependencia entre tiempos (4,162 partidos domesticos con marcador al descanso)
- 44.0% de los goles caen en el 1T (IC95 43.2-44.8%), 56% en el 2T. `soccer_live.goals_frac_left()` reemplaza el reloj uniforme
  en `live_probs`, `ever_leads_prob` y el precio con tempo. Efecto: al descanso quedan 0.56 de los goles, no 0.53.
- El 1T NO predice el 2T: corr de residuos +0.015 (p=0.34); 2T rinde igual con 0, 1, 2 o 3+ goles en el 1T. Sin efecto "partido abierto".
- Racha goleadora reciente (ult. 5 de ambos) vs exceso de goles sobre el mercado en UEFA: corr +0.029 (p=0.62, n=302).

## Calibracion del cierre 1X2 (4,163 partidos)
- Bien calibrado en general; sesgo favorito-longshot en tramo A (<2026-03): favoritos >=65% reales 78.3% vs 73.0%.
- Desvig por potencia (gamma 1.12) mejora A en 0.0013 de log-loss pero EMPEORA el holdout B (-0.0006, IC [-0.0036,+0.0024]). NO implementado.
- Comprar al MEJOR precio en vez del cierre mejora el ROI ~4 puntos (p. ej. visita -7.5% -> -1.3%): comparar precios pesa mas que el modelo.
- Longshots (<10% prob de mercado): real 5.5% vs 7.9% -> ROI -33% al cierre. Favoritos 65%+: ROI ~0% al cierre, +3.5% al mejor precio.

## Herramienta del dia
`python3 scripts/soccer_day.py uefa.champions YYYYMMDD`: 1X2, doble oportunidad, +1.5/+2.5/+3.5, BTTS y cuota justa por partido, con estado en vivo.
Base = mercado DK sin margen; en vivo usa el CIERRE prepartido (el `current` de ESPN es la linea en juego). Alineaciones: ESPN las publica ~1h antes.
Workflow `clv-snapshots` recolecta cuotas+XI de partidos UEFA terminados cada hora en `clv-data/soccer/` (activo cuando el PR se fusione a main).

## Alineaciones: la pista de UEFA era ruido (2,166 partidos con XI + cuota DK)
Con ligas grandes (`domestic_odds.csv`, `domestic_lineups.jsonl`, 1,771 partidos con cuota de 4,159 vistos en ESPN) + UEFA, n=1,850:
- Continuidad del XI (local - visita) vs (resultado - mercado): corr +0.005, p=0.85; tramo A +0.015, tramo B -0.005.
- Titulares habituales (>=60% de los ultimos 6): corr -0.007, p=0.75; A +0.013, B -0.023.
La correlacion +0.110 (p=0.053) de n=313 en UEFA no se sostuvo. Rotacion/continuidad NO aporta sobre el cierre; no entra al modelo.
Limite: no mide la CALIDAD de cada jugador (ausencia de una estrella), solo continuidad; eso requeriria valor por jugador.
CI: `.github/workflows/tests.yml` verificado en venv limpio con requirements.txt (1295 pruebas).

## Márgenes de gol y empates (2026-12-09, noche)

Pregunta: ¿el modelo anclado al mercado acierta cuántos partidos se deciden por 1 gol, por 2+ y cuántos empatan?
Datos: 2,166 partidos con cuotas reales de cierre (1X2 + total) y marcador final (big-5 + UEFA, ESPN/DraftKings).

Hallazgos (modelo anterior, Poisson independiente + Dixon-Coles):
- Partidos decididos por exactamente 1 gol: **35.5% simulado vs 38.7% real** (~3 sigma). Victorias por 2+: sobreestimadas
  ~1.5 puntos, con el mismo signo en las dos mitades del tiempo.
- Empates: la matriz anclada (24 vs 24.0% real) estaba bien, pero la simulación en vivo (`live_probs`, Poisson
  independiente sin Dixon-Coles) fijaba el empate **1.9 puntos por debajo del mercado** al inicio del partido.

Corrección:
- `ANCHORED_MARGIN_W = (1, 1.047, 0.859, 0.859)`: peso relativo del margen final 0/1/2/3+, ajustado por máxima
  verosimilitud con 2 parámetros. Los lambdas se vuelven a resolver bajo esos pesos, así que 1X2 y O/U siguen igualando al
  mercado.
- `live_probs`/`up_bet_probs` aceptan `margin_w`; `live_probs` acepta `rho` (correlación Dixon-Coles sobre los goles
  restantes). Al inicio del partido reproduce la matriz anclada.

Validación honesta:
- Ajuste en una mitad (por fecha) y prueba en la otra, en ambas direcciones: log-verosimilitud del marcador exacto
  +0.0026 por partido (IC95% -0.0006 a +0.0061; P(>0)=93%). Pequeña y **no significativa por sí sola**; lo que sí es claro es
  el sesgo de calibración (márgenes de 1 gol y victorias de 2+), consistente en ambas mitades.
- Brecha de empate de la ruta en vivo vs mercado: -1.93 pts -> -0.17 pts. Log-loss 1X2 en 722 partidos: 0.9714 -> 0.9696.
- NO validado: el efecto dentro del partido (sin datos de minuto a minuto); ahí se aplica el mismo reponderado de margen
  final como aproximación. `up_bet_probs` usa los pesos de margen pero no Dixon-Coles.
- Esto no crea ventaja sobre el mercado: solo hace que los precios justos de hándicap, 2UP y empate sean más fieles.

## En vivo: tarjetas rojas y efecto del marcador (2026-12-10)

Datos: minutos de gol y tarjeta roja de los 2,166 partidos (ESPN `keyEvents`, `scripts/fetch_goal_events.py`; 6,367 goles,
394 rojas en 344 partidos; los goles de cada partido cuadran con el marcador final en el 100% de los casos).
Método: para cada intervalo del partido, goles esperados = lambda anclada al mercado x fracción del reloj de goles (44%/56%)
vs goles reales, agrupados por estado.

| Estado | Goles reales / esperados | IC95% |
|---|---|---|
| Equipo con **menos** jugadores | **0.56** (rel. a 11v11: **0.58**) | 0.46–0.68 |
| Equipo con **más** jugadores | **1.63** (rel.: **1.67**) | 1.46–1.79 |
| Perdiendo por 1 / por 2+ | 1.09 / 1.09 (rel. al empate: 1.13 / 1.13) | 1.03–1.15 / 1.00–1.18 |
| Ganando por 1 / por 2+ | 0.94 / 0.90 (rel. al empate: 0.98 / 0.93) | 0.89–1.00 / 0.84–0.96 |

El efecto de la roja es estable en las dos mitades del tiempo (0.59/0.56 y 1.65/1.70). El del marcador es menor y ganar por 1
es ruidoso (0.94 vs 1.01 entre mitades).

Modelo nuevo `scripts/soccer_state_model.py`: cadena de Markov minuto a minuto sobre los goles que faltan, con esos multiplicadores
(la roja se aplica una vez, según el signo de la diferencia de rojas). `soccer_day.py` lo usa y lee las rojas del `details` del
marcador de ESPN; los 1UP/2UP usan el multiplicador de roja.

Validación (log-loss 1X2 del resultado final, 542 partidos, modelo anterior vs nuevo con el estado real al minuto):
- **Todos los partidos: sin diferencia detectable** (min 0: +0.0003; 30: +0.005; 45: +0.004; 60: +0.001; 75: -0.001; todos los IC
  incluyen cero). Son pocos los partidos con roja en cada corte, así que el promedio no se mueve.
- **Solo partidos con un equipo con 10** (n = 55 / 89 / 149 / 212 en los minutos 30 / 45 / 60 / 75): log-loss **-0.154 / -0.129 /
  -0.094 / -0.039** por partido (IC95% excluye 0 en los tres primeros).
- NO validado: el efecto de ir ganando o perdiendo por separado (no hay mejora detectable en log-loss), ni tarjetas amarillas, ni
  lesiones. Esto no crea ventaja contra la cuota en vivo (que ya incorpora la roja): mejora la fidelidad del modelo.

## NFL en vivo: el modelo analítico era sobreconfiado al final (2026-12-10, corregido)

`nfl_live.analytic` usaba margen restante ~ N(f·mu_pre, 13.2·sqrt(f)). Prueba: 536,580 jugadas de temporada regular 2015-2026
(nflverse pbp, 3,076 juegos), probabilidad de que gane el local desde cada estado (marcador, reloj, spread pregame, posesión, yarda).
Ajuste en 2015-2022, prueba en **2023-2026: 173,116 jugadas de 1,006 juegos** (la versión anterior de este texto decía 3,076: ese es el total).

**Dos errores míos corregidos en esta revisión:**
1. *Fuga de información.* En nflverse `total_home_score/total_away_score` ya incluyen los puntos de la misma jugada; yo usaba ese marcador
   como "antes de la jugada". Ahora se usa el marcador de la jugada anterior. Los parámetros se refitaron; el cambio es pequeño pero
   el resultado anterior no era 100% limpio.
2. *Referencia equivocada.* Comparé contra `home_wp` de nflfastR, que es el modelo SIN spread (correlación 0.06 con el spread al kickoff).
   La referencia justa es `vegas_home_wp` (con spread). Contra ella NO igualamos al final, como decía antes.

Log-loss en la prueba (menos es mejor), modelo anterior / nuevo (`nfl_wp.py`) / nflfastR con spread:

| Momento | Anterior | Nuevo | nflfastR (con spread) |
|---|---|---|---|
| Todas las jugadas | 0.4891 | **0.4550** | 0.4479 |
| 30 min restantes | 0.4898 | 0.4768 | 0.4709 |
| 15 min | 0.4029 | 0.3809 | 0.3732 |
| 10 min | 0.4122 | 0.3651 | 0.3582 |
| 5 min | 0.3278 | 0.2740 | 0.2661 |
| 2 min | 0.3632 | 0.2762 | 0.2499 |

El modelo nuevo recorta casi toda la brecha pero sigue por detrás de nflfastR, sobre todo en los últimos 2 minutos.
Qué estaba mal: la incertidumbre del margen no baja como sqrt(f) sino como f^0.32, y la ventaja pregame se desvanece más lento que lineal (f^0.61).
Con 7 puntos arriba y 2 minutos el modelo viejo daba 99.8% de ganar. Se añade el valor de la posesión (más cerca de la yarda rival = más puntos).
Se probó añadir timeouts, down, distancia y términos de final de partido con regresión logística y con gradient boosting
(entrenado 2015-2022): **ninguno mejora el modelo paramétrico en la prueba** (boosting: 0.4621 vs 0.4550; peor por sobreajuste).

Repetición de apuestas con precio sintético (9,054 puntos de reloj de los 1,006 juegos de prueba, cuota = nflfastR con spread con
4.5% de margen; NO es una casa real, no hay cuotas en vivo históricas): ROI anterior -3.8% (IC -8.3/+0.3) y nuevo -1.6% a -5.8%
según umbral, **todos los IC incluyen 0 o son negativos**. Sin margen de casa, +0.5% el anterior y -1.5% a +6.5% el nuevo, también
con IC que incluye 0. Conclusión honesta: el modelo mejora su calibración, pero no demostramos ventaja de apuesta contra un precio fino.
`live_cover` (con la línea en vivo de DraftKings) conserva su dispersión sqrt(f): no hay histórico de líneas en vivo para validarla.
Límites: no modela tiempos fuera ni prórroga.

## NBA en vivo y sigma de margen (2026-12-10)

Datos: `scripts/fetch_nba_live_history.py` baja de ESPN (summary) 1,405 juegos terminados (nov 2025 a 9 dic 2026) con cierre de
DraftKings (spread local, total, ML) y la línea de tiempo del marcador. ESPN solo expone `pickcenter` desde nov 2025.

- **Ganar / cubrir en vivo (`nba_wp.py`)**: ajuste con los juegos antes de 2026-27, prueba en **2026-27 (342 juegos)**.
  Log-loss de ganar: **0.368 → 0.338** (la probabilidad propia de ESPN: 0.343). Bootstrap pareado: mejora 0.030, IC95% [0.012, 0.052].
- **Totales (over/under) en vivo**: la versión previa daba ~43% de over *antes* del partido (bug: el término de ritmo no se apagaba
  a f=1). Nueva forma suave (sd = 22.05·f^0.274, término de ritmo recortado a 30% de los puntos restantes): over pregame = 50.0%.
  Log-loss prueba vs ley sqrt(f): min 10 0.6444 vs 0.6448; 20: 0.5894 vs 0.5875 (ligeramente peor); 30: 0.4911 vs 0.4890 (igual);
  36: 0.4264 vs 0.4289; 40: 0.3820 vs 0.3953; 44: 0.3310 vs 0.3533; 46: 0.3041 vs 0.3704; 47: 0.2711 vs 0.3287.
  La mejora es tardía; en el primer tiempo no hay diferencia real.
- **Sigma del margen**: el residual del margen contra el cierre es **14.1** (n = 1,405), no 11.5–11.77 (ajustado con temporadas ≤2018).
  `edge_api.predict` usaba además el MAE del modelo como sigma (10.9, demasiado angosto). Ahora `PROB_SIGMA` (NBA 14.0, NFL 13.5)
  se usa solo para probabilidades; el filtro de uso del modelo no cambia. Efecto: spreads y moneylines se acercan más a 50%
  (menos sobreconfianza), no crea ventaja.
- `nba_day.py`: lista el día de la NBA con probabilidad de ganar (ML sin vig), cubrir y over, en vivo si ya empezó.
- Límites: solo ~1 temporada de líneas; sin lesiones ni descansos; no vencemos al cierre, solo evitamos sobreconfianza.

## Modelo de ratings con tiros a puerta (2026-12-12)

Pregunta: ¿se puede mejorar la simulación propia (la que no usa la cuota) hasta acercarla al mercado?
Datos: football-data.co.uk, 5 ligas grandes, temporadas 2017-18 a 2026-27 (16,768 partidos con goles, tiros y cuota de cierre de
Pinnacle, o bet365 si no hay). Prueba **walk-forward mensual**: cada mes se reajusta con partidos anteriores a ese mes y se predice ese
mes. **9,565 partidos de prueba (2021-08 a 2026-12).** Log-loss 1X2, menos es mejor.

| | Log-loss | Distancia al mercado |
|---|---|---|
| Mercado (cierre, sin margen) | 0.9680 | - |
| Modelo anterior (goles, memoria 730 días) | 0.9905 | +0.0224 |
| **Modelo nuevo (goles + tiros a puerta, memoria 270 días, estiramiento 1.2)** | **0.9852** | **+0.0172** |
| Frecuencia fija 44/26/30 | 1.0727 | |

- Mejora vs el anterior: **-0.0053** (bootstrap pareado IC95% [-0.0075, -0.0030]); -0.0054 en 2021-24 y -0.0051 en 2024-26.
- Lo que NO funcionó: memoria corta + ridge + estiramiento solo con goles (+0.0019, IC [-0.0008, +0.0046]); encoger los extremos (k<1)
  empeora; mezclar con el mercado nunca mejora (w=0 es el mejor: 0.9688 con w=0.1, 0.9745 con w=0.5).
- Sin estiramiento el modelo subestimaba a los favoritos fuertes (quintil superior: predicho 66%, real 72%); los tiros comprimen
  los ratings y el factor 1.2 lo corrige.
- El modelo sigue por detrás del mercado en todos los tramos de favorito (p. ej. favorito 70%+: 0.660 vs 0.639). Cerramos ~24% de la
  brecha, no la brecha. **No es una mejor cuota que el cierre**: es una segunda opinión independiente más fiable.

Implementación: `scripts/xg_ratings.py` (genera `data/soccer/club_ratings_xg.json` desde `match_stats.csv`); `edge_api._club_lambdas` aplica
el estiramiento por liga y `_load_club_ratings` reemplaza las 5 ligas domésticas (la Europe/UEFA sigue con el ajuste de goles).
Efecto en el multi de 7 del 12-dic (mi sim, sin cuota): P(7/7) 4.73% -> 4.22%, EV -13.8% -> -23.0% (el mercado daba 3.26% y -40.6%).
