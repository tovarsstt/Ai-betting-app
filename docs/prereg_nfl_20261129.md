# Pre-registro: ¿algo mejora al motor NFL? (2026-11-29, escrito ANTES de correr el modelo)

## Datos
- nflverse play-by-play 2015-2026 y `games.csv` (resultado, línea de cierre, QB titular, descanso, estadio).
- Apertura y cierre de ESPN (ESPN BET 2024-25, DraftKings 2026): 738 juegos.

## Modelo candidato
- Rating ofensivo/defensivo por EPA ajustado por rival (ridge, decaimiento exponencial), solo con juegos anteriores a la semana.
- Ajuste de QB: EPA por dropback del titular (encogido a la media) menos el de los QB recientes del equipo.
- Mapeo lineal a margen/total entrenado solo con temporadas anteriores.

## Separación
- 2016-2021: elegir hiperparámetros (media vida {6,10,16,24} semanas, ridge {2,6,15,40}) por MAE de margen.
- 2022-2023: validación.
- **2024-2026: examen final. Se corre una sola vez. No se re-ajusta nada después de verlo.**

## Pruebas primarias (4, alfa 0.05/4 = 0.0125)
- **H1 (contra el cierre):** en `margen = a + b·cierre + c·(modelo − cierre)`, c > 0, y apostando el lado del modelo con diferencia ≥ 2 puntos se supera el 52.4%.
- **H2 (movimiento):** en `(cierre − apertura) = a + c·(modelo_abridor − apertura)`, c > 0.
- **H3 (apostar en la apertura):** lado del modelo con diferencia ≥ 2 puntos contra la apertura, al precio real de apertura, ROI > 0.
- **H4 (totales):** igual que H1 para el total.

## Controles anti-trampa (obligatorios)
1. En H2/H3 el QB es el **titular del juego anterior** del equipo (el de hoy puede no saberse en la apertura).
2. La apertura puede ser un "lookahead" puesto antes del juego de la semana anterior. Se repite H2/H3 con un modelo que **no ve la semana anterior** (rezago 2).
   Si la ventaja desaparece con rezago 2, no cuenta: venía de saber algo que la apertura aún no sabía.
3. Nada se integra al motor si no pasa su prueba. Un resultado negativo se reporta igual.

## Resultado del examen final (corrido una vez, 2024-2026, 738 juegos)
H1 NO (c=-0.119±0.161; ATS 47.9%) · H2 SÍ (c=+0.189, p=3e-7; con rezago 2 c=+0.122, p=4e-4) · H3 NO (49.4% a precio de apertura) · H4 NO.

## Segunda familia: tendencias pedidas por el usuario (escrito ANTES de calcularlas; motivadas por DEN@PIT, que se EXCLUYE)
Medida: ¿la tendencia, conocida antes del juego, predice `margen − cierre` (lo que el mercado no vio)?
T1 localía caliente (margen contra la línea en casa en la temporada) · T2 defensa que decayó contra el año anterior · T3 QB volátil (desviación del EPA por juego)
T4 QB que pierde balones (INT+fumbles por dropback) · T5 pánico por QB suplente · T6 underdog en casa · T7 visitante favorito con descanso corto
T8 rebote tras derrota por 14+ · T9 racha contra la línea (últimos 3).
Pasa solo si: mismo signo en 2016-2023 y en 2024-2026, y p<0.05/9 con todo junto.
Aparte (forma, no ganador): ¿el QB volátil o perdedor de balones ensancha `|margen − cierre|`? Si sí, entra al simulador como varianza.

## Tercera familia: precio blando contra casa sharp (escrito ANTES de calcularlo)
Fútbol (football-data.co.uk, 2019-20 a 2026-27) y tenis (tennis-data.co.uk, 2019-2026).
Justo = Pinnacle sin margen (método power), tomado en la MISMA foto que el precio que se apuesta (no el cierre).
Regla: apostar 1 unidad cuando `cuota_de_la_casa × prob_justa ≥ 1 + t`, con t = 0%, 2%, 5%. Casas: Bet365 (blanda) y máxima del mercado.
Criterio principal (t=2%, Bet365): ROI>0 en la primera Y la segunda mitad del periodo, e intervalo 95% del total por encima de 0.
Control: el precio tomado debe ganarle también al cierre de Pinnacle (valor de línea de cierre > 0) donde exista.

## Cuarta familia: líneas de props NFL 2026 guardadas por prop_snapshots.py (escrito ANTES de calificarlas)
Línea = última foto antes del kickoff. Resultado = nflverse pbp, unión por ID (players.csv espn_id↔gsis_id).
P1: ¿el Over pega distinto de 50% por mercado? (sesgo del público hacia el Over). P2: cuando la línea se movió desde la apertura, ¿pega el lado del movimiento?
Sesgo conocido: un jugador sin ninguna jugada registrada se excluye, lo que quita Unders (va EN CONTRA de hallar ventaja en el Under).
Pasa: mismo signo en semanas pares e impares y p<0.01. No hay precios guardados: 52.4% es el mínimo a -110.

## Resultados de las familias 2-4 (2026-11-29)
- Tendencias: 0 de 9 pasan (ATS en todo el periodo: 46.4% a 53.8%). Forma: QB volátil/perdedor de balones NO ensancha el resultado (p=0.86 y 0.58).
- Precio blando: criterio principal (Bet365, t=2%) NO pasa (fútbol -1.5%, tenis +3.8% con IC que incluye 0). Mejor precio del mercado en tenis t=2%: +5.4% IC95 [+2.8,+7.9].
  Sin filtro, una casa tipo Bet365 pierde -6.8% (fútbol) y -7.3% (tenis).
- Props: ninguna pasa p<0.01. Over total 48.1% (p=0.023); acarreos Over 42.3% (p=0.012) → vigilar hacia adelante, apuesta 0.

## Quinta familia: motor de probabilidades con números clave (escrito ANTES de ajustarlo)
Modelo: P(margen=k) ∝ normal(k; mu, sigma(total)) × peso(|k|); mu se resuelve para que la probabilidad de cubrir la línea sea la del mercado sin margen. Igual para el total.
Entrenamiento 2006-2020. **Prueba 2021-2026** (se mira una vez). Rival principal: normal discretizada con sigma ajustada en entrenamiento. Rival secundario: el simulador
(388 juegos walk-forward 2024-25).
Medidas (menor es mejor): log-loss del margen exacto, Brier de líneas alternas (±0.5 a ±6 desde la línea, sin empates), log-loss del ganador, lo mismo para total y
totales por equipo. Pasa si la mejora media en 2021-2026 tiene intervalo 95% (bootstrap pareado por juego) que no incluye 0.

### Resultado de la quinta familia (prueba 2021-2026, 1,592 juegos)
Contra curva normal: margen exacto, spreads alternos y total exacto MEJORAN; lo demás igual.
Contra el método actual de la app: margen exacto, total exacto y totales por equipo MEJORAN; spreads alternos, totales alternos y moneyline IGUAL.
Contra el simulador (388 juegos 2024-25): ganador, spreads alternos, totales alternos y totales por equipo MEJORAN.

## Sexta familia: player props (escrito ANTES de calificar)
Modelo: la línea del mercado es la mediana; la FORMA (ceros, colas) se aprende de 2015-2025 con una "línea sustituta" (mediana de los últimos 8 juegos del jugador).
Yardas: razón real/sustituta de jugadores con línea parecida, reescalada para que P(Over línea)=50%. Conteos: binomial negativa con la dispersión histórica.
**Nada se ajusta con 2026.** Prueba: líneas reales 2026 guardadas (semanas 5-11), Brier en la línea y en líneas alternas (yardas ×0.5/0.75/1.25/1.5; conteos ±1/±2).
Rivales: (a) curva simple (normal en yardas, Poisson en conteos) centrada en la línea, (b) el método de props que la app usa hoy (`line_model_service.prop_price`) donde exista.
Pasa si la mejora media tiene intervalo 95% (bootstrap por juego) sin incluir 0.

Nota: tras la prueba se corrigió el cálculo de puntos por equipo (el margen ahora queda exacto). Con la corrección, contra el método anterior quedan IGUAL (+0.00066, IC95 [-0.00009,+0.00140]);
contra el simulador siguen MEJOR.

### Resultado de la sexta familia (3,442 líneas 2026)
Líneas alternas vs curva simple: MEJORA (+0.00141, IC95 [+0.00075,+0.00206]). Por mercado: yardas de pase, carrera y recepción mejoran; completions EMPEORA; el resto igual.
Línea principal vs método anterior de la app: MEJORA.
