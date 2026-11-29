# Auditoría del motor, 2026-11-29

Reglas de las pruebas: `docs/prereg_nfl_20261129.md` (escritas antes de ver resultados).

## Qué mejora y qué no
| Idea | Resultado fuera de muestra | Decisión |
|---|---|---|
| Elo sobre la línea de cierre (738 juegos) | coeficiente 0.009 ± 0.152 | no aporta |
| Modelo nuevo EPA + QB + descanso vs cierre (2024-26) | 47.9% contra el spread | rechazado |
| Mismo modelo apostando a la apertura | 49.4% | rechazado |
| Mismo modelo prediciendo hacia dónde se mueve la línea | 63% de dirección; con control anti-trampa 54% y +0.46 pts | adoptado SOLO como señal de tiempo (`nfl_epa_lab.py --stage timing`) |
| Totales con el modelo nuevo | 50.6% | rechazado |
| 9 tendencias de apostador (2,928 juegos) | ninguna pasa | solo contexto (`nfl_context.py`), no mueven probabilidad |
| Precio contra Pinnacle sin margen | una casa sin filtro -7%; con filtro cerca de 0 o positivo, no probado; mejor precio en tenis +5.4% | adoptado como filtro (`sharp_price.py check`) |
| Seguir el movimiento al cierre | 47.8% a 49.7% | no sirve |
| Props: sesgo Over/Under (3,442 líneas) | Over 48.1%, no pasa; a -110 el Under no cubre el margen | vigilar acarreos |

Los modelos de tenis y fútbol no se re-ajustaron: la prueba hecha en esos deportes es la de precio, no una de modelo.

## Cómo se comportan las líneas NFL
- Cierre más preciso que apertura (error 9.64 vs 9.81). 25% de las líneas no se mueve; 38% se mueve 1.5+.
- Tomar en la apertura el lado hacia donde luego se mueve habría ganado 60% (movimientos de 1.5+): es un techo, exige adivinar el movimiento.
- Moneyline cuota 4+ pierde en las tres épocas (-10%, -6%, -14%).
- Totales: la media real supera la línea por 0.3-0.9 puntos, pero el Over pega menos de 50%. No es ventaja.
- 3 y 7 siguen siendo los márgenes más comunes (15.5% y 7.8% en 2021-26).
- Piernas de teaser 6 pts cruzando 3 y 7: 75.1% en 2021-26 (±4.7%). Solo servirían a un precio por pierna de 1.34 o más; no probado.
- DEN@PIT: la línea era DEN -4.5 (no -20). Un local así gana por 21+ el 3% de las veces.

## Todo lo que estaba o sigue mal
Corregido hoy:
1. Sharp Scanner: la IA tenía que listar 2-3 "steam moves" y 1-2 "reverse line movement" sin tener línea de apertura ni datos del público. Eran inventados.
2. Prophet: el "EDGE" en pantalla salía de la probabilidad que inventaba la propia IA, con un comentario que decía "math only".
3. Escáner de líneas: comparaba líneas distintas y mostraba ventajas falsas de hasta +29.5 puntos.
4. Historial de Stake: perdía tickets con boost y un futuro mandaba 821 apuestas a 2024.
5. Forward test caído tras reiniciar; 2 tests viejos de tenis; rutas del servidor usadas por las páginas sin commitear.

Sigue mal o sin resolver:
1. El simulador NFL no le gana al mercado. Úsalo para forma y correlaciones, con el centro en la línea.
2. `data/wf_2026_live.jsonl` mezcla dos convenciones de signo del spread (`grade_live_preds.py` no usa ese campo).
3. `prop_snapshots.py` no guarda precios en NFL y solo captura si la Mac está despierta cerca del kickoff (hay semanas con huecos).
4. El prompt de Prophet y otras rutas con IA siguen eligiendo picks sin modelo validado; el `win_prob` de la IA se guarda para calificarla.
5. `devigged_prob` en Prophet usa un margen fijo de 4.5% para cualquier mercado.
6. La señal de tiempo se probó contra aperturas de ESPN cuya hora exacta se desconoce; usada días después vale menos.
7. 24 errores de TypeScript antiguos en `server.ts` (no entra en el chequeo por defecto).
8. Ramas viejas sin unir (`recuperar-apuesta`, `antigravity`, `ucl-nba-data-layer`), no revisadas a fondo.
9. El repositorio de GitHub es público e incluye tickets personales.

## Datos para reproducir
- `~/.cache/nflverse/`: pbp 2015-2026, `games.csv`, `players.csv` (releases de nflverse / nflverse/nfldata).
- `~/.cache/caveman_odds/`: aperturas ESPN 2024-26 y CSV de football-data.co.uk.
- `games.csv` hay que volver a bajarlo antes de usar la señal o la tarjeta con juegos nuevos.
