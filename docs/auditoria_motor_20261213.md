# Auditoría independiente del motor NFL (2026-12-13)

Revisado como código ajeno: solo cuenta lo que reproduje con datos crudos del repo en esta sesión. Cada punto dice cómo verificarlo.

## Confirmado y arreglado
1. **Los domos se trataban como estadios abiertos.** `nfl_weather.game_shift` lee el venue del endpoint `summary` de ESPN, que no trae `indoor`; `venue_from_espn` pone `False` por defecto. Ford Field (DET) y Allegiant (LV) salían `indoor: False` (log de `nfl_slate_box.py`), así que no recibían el ajuste de techo (+0.87 pts de total) y, con la API de clima disponible, habrían recibido viento de la ciudad. Arreglo: leer `indoor` del venue de la API core de ESPN (`_indoor_from_core`). Prueba nueva: `scripts/test_nfl_weather_indoor.py`.

## Confirmado, sin arreglar (decisión del dueño)
2. **Recepciones y pases son inconsistentes entre sí.** `calibrate_props` aplica k=0.81 a `recY` y k=1.0 a `passY` por separado. En las 26 ofensivas de la jornada, la suma de yardas recibidas es exactamente 0.81 veces las yardas por aire del QB. Físicamente deben ser iguales. Efecto: todo "over" de yardas recibidas queda subestimado y los de yardas por aire sobreestimados. Los QB del simulador promedian 1.08 veces su media real 2026 (Goff 308 vs 274; Darnold 264 vs 203). El log propio `slate_grades.jsonl` ya mostraba `qb_passY_bias +44.7` (12 juegos). La k de 0.81 se ajustó en jugadores elegidos por volumen simulado alto (maldición del ganador): mejora el MAE por jugador pero rompe el total del equipo. Sensibilidad (no validada): deshacer k sube St. Brown 80+ de 48% a 62% y Chase 84+ de 38% a 53%; cuota de Goff 281+ baja de 66% a 55%.
3. **El simulador no mejora al mercado.** 401 juegos (wf 2024, 2025, 2026): logloss mercado 0.580 vs sim 0.642 (diferencia +0.062, IC95 +0.038 a +0.084). Margen MAE 9.57 mercado vs 10.48 sim; total MAE 9.87 vs 10.53, sesgo del sim en total -2.9. Mezclar peso de sim empeora de forma monótona (RMSE total 12.89, 12.94, 13.02, 13.15 con peso 0, .15, .3, .5). `nfl_slate_final.W_TOTAL_SIM = 0.15` no tiene respaldo: debería ser 0 igual que `W_SIM`. Ojo: `nfl_slate_report.W_SIM = 0.3` sigue desfasado.
4. **TD de WR1 por debajo del mercado.** Sim vs precio sin quitar vig: Chase 33% vs 51%, Olave 20% vs 31%, Tate 30% vs 39%, Coker 25% vs 35% (4 de 4). Muestra pequeña; los RB quedan cerca o por encima. Revisar los shares de TD por volumen.
5. **Jugadores omitidos en silencio.** Isiah Pacheco (RB DET, Questionable) está en la lista ofensiva pero no tiene ninguna columna de props. No hay aviso.

## Operación
6. Sin acceso a open-meteo desde esta red, el clima cae a `shift 0.0` sin aviso visible (solo línea de log).
7. `nfl_slate_report.DEF_DIR` apunta a una ruta de Mac (`/private/tmp/claude-501/...`); pbp en `/tmp/kg/nflverse` (volátil).
8. `docs/RECUPERACION.md` pide repo privado; `gh api` devuelve `private: false`. Datos personales (tickets, historial) no deben subirse.
9. Con `nfl_player_logs.parquet` y `nfl_drive_sim_params.pkl` regenerados, la suite completa pasa: 1278 pruebas (la guía decía 7 fallos).

## Mejoras propuestas, en orden de valor
1. Calibrar `recY` y `passY` juntos: restringir suma de recepciones = pases del equipo, y validar contra 2024-2026 por jugador antes de cambiar `nfl_props_calibration.json`.
2. Poner `W_TOTAL_SIM = 0` y alinear `nfl_slate_report.W_SIM`.
3. Ledger de props: guardar cada predicción de prop antes del juego y calificarla (`slate_grades.jsonl` tiene solo 2 días).
4. Avisar en alto cuando el clima, los inactivos o un jugador con volumen queden sin datos.
