# Auditoría independiente del motor NFL (2026-12-13)

Revisado como código ajeno: solo cuenta lo que reproduje con datos crudos del repo en esta sesión. Cada punto dice cómo verificarlo.

## Confirmado y arreglado
1. **Los domos se trataban como estadios abiertos.** `nfl_weather.game_shift` lee el venue del endpoint `summary` de ESPN, que no trae `indoor`; `venue_from_espn` pone `False` por defecto. Ford Field (DET) y Allegiant (LV) salían `indoor: False` (log de `nfl_slate_box.py`), así que no recibían el ajuste de techo (+0.87 pts de total) y, con la API de clima disponible, habrían recibido viento de la ciudad. Arreglo: leer `indoor` del venue de la API core de ESPN (`_indoor_from_core`). Prueba nueva: `scripts/test_nfl_weather_indoor.py`.

## Confirmado, sin arreglar (decisión del dueño)
2. **Recepciones y pases son inconsistentes entre sí.** `calibrate_props` aplica k=0.81 a `recY` y k=1.0 a `passY` por separado. En las 26 ofensivas de la jornada, la suma de yardas recibidas es exactamente 0.81 veces las yardas por aire del QB. Físicamente deben ser iguales. Efecto: todo "over" de yardas recibidas queda subestimado y los de yardas por aire sobreestimados. Los QB del simulador promedian 1.08 veces su media real 2026 (Goff 308 vs 274; Darnold 264 vs 203). El log propio `slate_grades.jsonl` ya mostraba `qb_passY_bias +44.7` (12 juegos). La k de 0.81 se ajustó en jugadores elegidos por volumen simulado alto (maldición del ganador): mejora el MAE por jugador pero rompe el total del equipo. Sensibilidad (no validada): deshacer k sube St. Brown 80+ de 48% a 62% y Chase 84+ de 38% a 53%; cuota de Goff 281+ baja de 66% a 55%.
3. **El simulador no mejora al mercado.** 401 juegos (wf 2024, 2025, 2026): logloss mercado 0.580 vs sim 0.642 (diferencia +0.062, IC95 +0.038 a +0.084). Margen MAE 9.57 mercado vs 10.48 sim; total MAE 9.87 vs 10.53, sesgo del sim en total -2.9. Mezclar peso de sim empeora de forma monótona (RMSE total 12.89, 12.94, 13.02, 13.15 con peso 0, .15, .3, .5). `nfl_slate_final.W_TOTAL_SIM` era 0.15 y `nfl_slate_report.W_SIM` 0.3: ambos pasan a 0 (arreglado).
4. **TD de WR1: hallazgo retirado.** Primero vi al simulador por debajo del precio en 4 de 4 WR1 (Chase 33% vs 51%, Olave 20% vs 31%, Tate 30% vs 39%, Coker 25% vs 35%). Lo contrasté con la tasa real 2026 (juegos con TD / juegos jugados, jugadores con 7 o más juegos, elegidos por la ATD simulada): RB 0.386 sim vs 0.385 real; WR/TE 0.268 sim vs 0.281 real. En conjunto el modelo de TD está calibrado; el simulador encoge a cada jugador hacia el promedio (Chase: sim 0.32, real 6 de 12 juegos). No hay nada que arreglar ahí.
5. **Jugadores omitidos en silencio (arreglado: ahora avisa).** Isiah Pacheco (RB DET, Questionable) está en la lista ofensiva pero no tiene columna de props (poco volumen en la ventana pbp). `nfl_slate_props.py` ahora imprime `Questionable SIN props`.

## Operación
6. Sin acceso a open-meteo desde esta red, el clima cae a `shift 0.0` (arreglado el aviso: `nfl_slate_box.py` imprime `SIN CLIMA` para juegos al aire libre sin pronóstico).
7. `nfl_slate_report.DEF_DIR` apuntaba a una ruta de Mac (arreglado: ahora usa la última corrida de `data/sim_runs`). Sigue pendiente: pbp en `/tmp/kg/nflverse` (volátil).
8. `docs/RECUPERACION.md` pide repo privado; `gh api` devuelve `private: false`. Datos personales (tickets, historial) no deben subirse.
9. Con `nfl_player_logs.parquet` y `nfl_drive_sim_params.pkl` regenerados, la suite completa pasa: 1278 pruebas (la guía decía 7 fallos).

## Mejoras
Hechas: pesos del sim a 0, ruta de Mac, avisos de clima y de Questionable sin props, dominio de domos, y `scripts/prop_ledger.py` (guarda cada predicción de props antes del juego y la califica contra el pbp real: media simulada vs real, cobertura p10 a p90, Brier de ATD; selecciona por la media simulada para no sesgar).
Pendiente, necesita datos reales que aún no existen: recalibrar `recY` y `passY` juntos. Midiendo con la media real 2026 y eligiendo por la media simulada: recY sim/real 0.87 (n=50), rushY 0.91 (n=28), passY 1.06 (n=19). Señal en la dirección de 2, pero ruidosa; con el ledger de props se ajusta el k con resultados fuera de muestra en vez de promedios de temporada.

## Actualizacion: limite lineal y contrato (2026-12-13)

- `feature_gate.py` ahora corre dos estimadores sobre los mismos folds walk-forward: Ridge y HistGradientBoosting (profundidad 2, regularizado). El no lineal NO mejora al cierre en ninguna capa (margen y total); en ESTILO 2024 margen empeora +6.0 MSE (IC90 [2.2, 9.9]) y en FTN 2025-26 +3.9 ([1.6, 6.4]). Ninguna capa entra al simulador.
- `contract_effect.py`: efecto de ultimo anio de contrato por jugador (no el de equipo). WR final -6.5 yds (p<0.001), RB -4.6 (p=0.003), signo contrario a "motivacion". Entre titulares no pasa la puerta de estabilidad por periodos, asi que el factor integrado es 1.0 (`aplica: false`). Los jugadores marcados se guardan en `data/prop_ledger/*.json` (`_contract_final`) para validar fuera de muestra.
- No hay clausulas de incentivos en datos publicos (OverTheCap solo trae APY, años y garantizados). Formaciones/cobertura (participation) solo hasta 2025.
