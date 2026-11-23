# Las matematicas de la app (referencia viva)

Cada bloque dice **que es, la formula, por que se usa, donde esta en el codigo y como se verifico**. Todo lo marcado "medido" salio de datos reales, walk-forward, contra el cierre.

## 1. Probabilidad, cuotas, margen
- Cuota decimal `d`, probabilidad implicita `q = 1/d`. En un mercado de `n` salidas, `S = sum q_i`; el **overround** (margen) es `S - 1`. Pinnacle ~2.5-3% (medido: futbol 2.45%, tenis 2.6%, NFL ML 2.98%); Stake en ML de tenis ~4.3%, en handicaps de juegos ~7.9%.
- **EV por $1** de apostar a `p` real con cuota `d`: `EV = p*d - 1`. **Cuota justa** `= 1/p`. **Edge** `= p - 1/d`.
- Un **parlay** de piernas independientes tiene `P = prod p_i`, cuota `prod d_i`: `EV = prod(p_i d_i) - 1`. Si cada pierna cuesta margen `m_i` (p_i d_i = 1 - m_i), el EV del parlay es `prod(1-m_i) - 1` (5 piernas con 7% de margen: -30%). Las piernas del MISMO partido no son independientes: se simula la conjunta (seccion 7).

## 2. Quitar el margen (devig) — `scripts/devig_lab.py`
Metodos: proporcional `p=q/S`; aditivo `p=q-(S-1)/n`; **potencia** `p=q^k` con `sum p=1`; odds-ratio (Cheung) `p=q/(c+(1-c)q)`; Shin (insider).
**Medido** (logloss, 40k futbol / 58k tenis / 3.7k NFL): proporcional es el peor; los otros cuatro empatan dentro de 0.0002 de logloss (con margen de 2.5-3% da igual). Se usa **potencia** porque pesa el margen en los longshots (consistente con el sesgo favorito-longshot) y es el mejor o empatado en los tres deportes. Con margenes grandes (Stake) la diferencia crece: no devigues Stake para sacar "la verdad", compara contra un libro afilado o contra el consenso.

## 3. Kelly y tamano de apuesta — `portfolio_check.kelly_stakes`
- Un bet: `f* = (p*d - 1)/(d - 1)` maximiza `E[log riqueza]`. Verificado contra la simulacion en `test_math_foundations`.
- **Portafolio** (apuestas correlacionadas): maximizar `E[ log(1 + sum_j s_j (W_j d_j - 1)) ]` sobre escenarios simulados, `s>=0`. Tickets que comparten una pierna **reparten** el riesgo (dos tickets identicos -> la suma de stakes = Kelly de uno).
- **Kelly fraccional 1/4 con tope 3%** porque `p` tiene error: si `p_hat = p + e`, apostar `f*(p_hat)` reduce el crecimiento esperado ~`(e^2)/(sigma^2)`; apostar el doble de Kelly da crecimiento <= 0. Verificado: `g(k) > g(k/2)` y `g(k) > g(2k)`.
- Si EV <= 0 el stake optimo es 0 (la app lo dice).

## 4. Distribuciones
- **Poisson** `P(k)=e^-l l^k/k!` (goles, ponches). Medido: los goles totales de futbol ~ Poisson (dispersion k->inf, cola dentro de 0.4 pp).
- **Binomial negativa** `var = m + m^2/k` cuando hay sobredispersion. Medido: recepciones NFL k=12 (WR) y 6.5 (RB); Brier .2372 vs .2381 (Poisson) en RB.
- **Binomial** `C(n,k)p^k(1-p)^(n-k)` (exitos con prob fija); **Poisson-binomial** (probs distintas: "N de M" de Stake) por convolucion; **Poisson inflada en cero** (tiros a puerta, tarjetas).
- **Dixon-Coles**: `P(i,j)=Pois(i;lh) Pois(j;la) tau(i,j)`, con `tau(0,0)=1-lh la rho`, `tau(1,0)=1+la rho`, `tau(0,1)=1+lh rho`, `tau(1,1)=1-rho`. Con lambdas ancladas al mercado el MLE da **rho = -0.06** (no -0.13).
- **Margen NFL**: normal discretizada con `sd(mu)` heterocedastica y **multiplicadores de numeros clave** (|m|=3 pesa 2.3x, 7 pesa 1.6x, 14 1.4x) renormalizada. Medido en lineas alternas: error max 1.5 pp.
- **Margen empirico** (college): residuos de partidos con spread parecido (ventana de ~700), ultimas ~2 temporadas porque la distribucion cambio en 2024.

## 5. Modelos y validacion
- **Ridge** `min ||y-Xb||^2 + a||b||^2` con pesos de recencia `w=exp(-edad/tau)`; ratings de equipo, regresion de props.
- **Walk-forward**: entrenar con temporadas < t, predecir t. Nunca futuro.
- **Scoring**: Brier `mean (p-y)^2` = fiabilidad - resolucion + incertidumbre (verificado); logloss; calibracion por deciles; **Platt** `p' = sigma(a logit p + b)` para recalibrar (P(gana) NFL: deciles dentro de 3.9 pp).
- **Stacking** sobre el cierre: modelar `margen - spread` (no el margen) para medir si algo agrega informacion. Resultado: no.
- **Bootstrap** para IC (pesos de lesiones B vs C; ROI). **Benjamini-Hochberg** (FDR 10%) en busquedas de segmentos, mas confirmacion fuera de tiempo: de 11k segmentos, 0 sobreviven.
- **Incertidumbre del ticket**: cada `p_i ~ Beta(p_i k, (1-p_i) k)`, k=300; el IC90 de `prod p_i` sale por Monte Carlo.

## 6. Simulacion
- **NFL drive por drive** (`nfl_drive_sim.py`): cada jugada = muestreo de logits por estado (down, distancia, yarda, marcador, cuarto, reloj) + efectos de equipo/QB (ridge) + lesiones (comp, yardas por comp.) + penales/TO/2pt/onside; 24 conjuntos de parametros (bootstrap). **En vivo**: arranca con marcador y reloj reales (`start`). No le gana al cierre (MAE 10.6 vs 9.9): se mezcla 85% mercado + 15% sim.
- **Tenis jerarquico**: punto -> game -> set -> partido, `p_servicio ~ nivel + sd(dia)`. **Raking (IPF)**: se re-ponderan las 40k simulaciones para que (a) P(gana)=ancla del ML, (b) margen de juegos y (c) marcador en sets coincidan con la distribucion empirica de partidos de tour por banda, y (d) el total de juegos conserve el del simulador. Efecto: P(fav -5.5) 0.38 -> 0.44 (real 0.438).
- **Futbol**: lambdas `(lh, la)` que reproducen `P(local)`, `P(visita)` y `P(over)` del mercado; luego matriz Dixon-Coles y mercados derivados (calibrados: BTTS +-0.25 pp, 'gana por 2+' corregido).

## 7. Dependencia (parlays, SGP)
- Piernas de un mismo juego se evaluan sobre **las mismas simulaciones**: conjunta exacta, no producto. Medido en NFL: `corr(margen-spread, total-linea)=0.034` -> cubrir y over son casi independientes (P conjunta real .235 vs producto .239).
- Tenis: handicap de la favorita y Over se oponen (margen grande = pocos juegos): conjunta 3.9% vs 12.5% independiente.
- Props: `stat = mu + sd z`, `z = b.(guion esperado) + b.(desvio del guion) + eps`, con `eps` remuestreado de UN equipo-partido real (conserva QB<->WR).

## 8. Que se mide de verdad vs el mercado
Cierre = referencia. CLV = `tu_linea - linea_cierre` (en puntos) y, mejor, `EV vs consenso`. Comprar puntos da CLV positivo pero baja la cuota; el EV por $1 es el numero que cuenta.

## 8b. Modelo en vivo (NFL)
- Estado: marcador, tiempo restante `f` (fraccion), mercado en vivo de DraftKings (ESPN core). Margen final del equipo `M ~ N(m, sd)` con `m = -spread_en_vivo` y `sd = 13.2*sqrt(f)`; si hay moneyline consistente, `sd = |m| / z(P_gana)` acotada a [0.6, 1.25] veces `13.2*sqrt(f)`.
- `P(cubrir h) = 1 - Phi((-h - m)/sd)`; con `f=0` es exacto. Spread y total del mismo juego se multiplican (corr 0.034).
- La linea en vivo de ESPN va atrasada: se desplaza por (marcador ahora - marcador cuando aparecio ese spread).
- Mezcla `0.85 mercado + 0.15 simulador`; IC90 con delta sobre `log P`: varianza relativa = suma de `(se_i/p_i)^2`, con `se_i` = error Monte Carlo + 3 pp de error de modelo por pierna sin terminar.
- Calibracion: `live_snapshots.jsonl` + `live_calibration.py` (Brier de moneyline vs normal con spread vs solo marcador); no se concluye con menos de 30 juegos.

## 8c. Tiempo extra (NFL)
- Regla vigente: cada equipo tiene al menos una posesion (un TD en la 1a posesion NO termina el juego); despues de las dos posesiones, muerte subita; 10 min; empate posible. El simulador la implementa (`ot_drives`, `ot_first`) y puede arrancar dentro de un OT en curso.
- Empate: el simulador da ~19-20% de empates en OT contra ~8-10% historico: se reportan crudo y recalibrado (reponderando los empates a `TIE_TARGET`).
- Piernas de jugador en OT: se reparten las jugadas de la traza (corrida/pase, yardas, TD segun yardas hasta la zona) entre el RB1 de cada equipo (supuestos de reparto editables).

## 9. Lo que falta / siguiente (honesto)
1. **Lineas historicas de props** (se estan juntando): con ellas, regresion binomial-negativa con efectos aleatorios por jugador y calibracion contra el cierre.
2. **Intervalos conformales** para P de pierna (cobertura garantizada sin supuestos de forma).
3. **Mezclas/skew** para margen de college (sesgo y colas distintas segun favorito).
4. **Cadena de Markov por drive** como alternativa ligera al simulador en vivo (calibrar su deriva).
5. **Multi-libro** (si hubiera feed): line shopping contra el consenso es el unico edge historicamente real (ver `soccer_line_study`: max price vs Pinnacle).

## 10. Backtest walk-forward del simulador NFL (2024-25, 388 juegos, `wf_backtest.py` / `wf_eval.py`)
- Reentrenado por bloques (sem 6-9, 10-13, 14-18) solo con datos anteriores; 4000 sims por juego.
- Peso optimo del sim sobre la linea de cierre = **0**: MAE margen 9.644 (w=0) vs 9.691 (0.15) vs 10.57 (solo sim); logloss P(gana) .5694 vs .5733; los edges del sim >3 pts aciertan 47.8% (n=203). Regresion real ~ linea + sim: coef del sim ≈ 0.
- Sesgo del sim: total -1.9 pts vs la linea (real +1.3); sd de margen 13.5 vs 12.2 real (sim ~10% ancho). Centrado en el mercado, cobertura 50/80/90% = .51/.81/.94 (algo conservador en colas).
- Decision: `W_SIM=0` en pregame (`nfl_ticket`, `nfl_board`); el sim se usa para forma y correlacion, no para mover el centro.
- **Correcciones derivadas (2026-10-12):** el total pregame del sim sale 3.3 pts bajo el real (SE 0.7; 4.2 en 2024, 2.3 en 2025) -> reponderacion `exp(lam*T)` en `nfl_sim_service._tilt_total`, parametro en `data/sim_calibration.json` (no aplica en vivo). La sd de margen del sim (13.5) calza con su propio error; solo sobra al centrarlo en el mercado (12.2).
- **Descartado con datos:** arbitro (castigos: corr .09 sig.; puntos: -.04 n.s.), FTN charting + personal + caja + blitz + presion (MSE -0.7% a +1.35%, inconsistente entre 2024 y 2025). `ref_study.py`, `charting_test.py`.

## 11. Stake: reglas, anulaciones y promos que cambian el EV (`stake_kb.py`, leido 2026-10-12)
- **SGM:** una seleccion anulada (jugador inactivo, linea entera empatada) anula TODO el SGM (reembolso). `EV = p_win*odds + P(void) - 1`; `P(void) = 1 - prod(1-P(DNP_i))`. Sin cashout ni Stake Shield en SGM/props/live.
- **Anytime TD (NFL):** solo TD de recepcion y acarreo; el modelo (`nfl_sgp`: rush+rec) coincide.
- **Prorroga:** "incl. prorroga" en Ganador/Handicap/Total; props y equipo/partido incluyen OT; cuartos/mitades no; 1x2 reglamentario no.
- **Tenis:** retiro/descalificacion -> void de todo lo no decidido (el ML pierde menos de lo que parece).
- **Promo NFL Reembolso 3er Cuarto:** ML simple prepartido, reembolso si lideras por >=10 tras Q3 y pierdes (max $100, min $5, 1a apuesta por partido). Valor medido: **+1.18 pts de EV** (nflverse 2018-25, n=2127: 1.18% por equipo-juego; simulador 1.06-1.21%). El ML de LAR pasa de -4.7% a -3.6%: no lo vuelve valor, baja el margen efectivo.
- **Margen medido (HAR):** props balanceadas 9.00% fijo; alternas 11-15%; principales ~5%.
