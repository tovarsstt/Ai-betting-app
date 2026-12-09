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
