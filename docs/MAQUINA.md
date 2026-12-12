# Máquina de trabajo (revisada 2026-12-12)

Revisión completa de la computadora donde corre el motor mientras no hay laptop. Lo medido, no lo supuesto.

## Especificaciones
| Qué | Valor |
|---|---|
| Tipo | VM Linux en la nube (Ubuntu 24.04, kernel 6.18, usuario root), **no** es una computadora física |
| CPU | 4 núcleos Intel Xeon 2.3 GHz |
| RAM | 15 GB, sin swap |
| GPU | **ninguna** |
| Disco | 252 GB en total, **~56 GB libres** (es una cuota fija por sesión) |
| Python | 3.13.18, con todo `requirements.txt` instalado (numpy 2.5, pandas 3.0, scipy, scikit-learn, xgboost, numba, fastapi...) |
| Otros | node 22, npm, git, gh, curl, jq, docker, make, gcc |

## Qué se puede hacer
- Correr todo el motor y los 1,340 tests (~80 s), simulaciones de 200k por partido (10 s para 600 partidos), ajustes con scipy/xgboost en minutos.
- Reconstruir todos los archivos generados con `python3 scripts/bootstrap_local.py run` (ver abajo).
- Bajar datos públicos: nflverse (GitHub), ESPN (APIs públicas), football-data.co.uk, PyPI.
- Subir todo a GitHub y que CI corra los tests.

## Límites (medidos)
- **Sin GPU**: no instalé `torch` ni `transformers` (Kronos). En CPU de 4 núcleos serían lentos, y `huggingface.co` está bloqueado, así que los pesos no se pueden bajar de todos modos.
- **Hosts bloqueados**: `api.the-odds-api.com`, `balldontlie.io` y `huggingface.co` dan 403. Está bien: CLAUDE.md prohíbe llamarlos en pruebas. `tennis-data.co.uk` está permitido pero su servidor devuelve 403 a esta IP.
- **No es persistente**: el contenedor se recicla tras inactividad. Solo lo que está en GitHub sobrevive. Por eso toda la sesión termina con commit + push a la rama y PR.
- **Sin secretos**: no hay `.env`, ni llaves, ni Telegram. Las llaves de la laptop robada se dan por expuestas (ver `docs/RECUPERACION.md`).
- **No hay cron/launchd**: `refresh_all.py` no corre solo. Las fotos de líneas y el CLV ya corren en GitHub Actions.
- 4 núcleos: `nfl_drive_sim.py build` tarda hasta ~40 min.

## Flujo de respaldo (siempre)
1. Trabajar en la rama `claude/intelligent-pascal-sjnd01`.
2. Commit pequeño con mensaje convencional + `git push`.
3. Mantener el PR abierto (draft) contra `main`; CI corre los tests.
4. Los archivos generados no se suben (están en `.gitignore`); se rehacen con el script de abajo.

## Reconstruir desde cero
```bash
git clone https://github.com/tovarsstt/Ai-betting-app && cd Ai-betting-app
python3 scripts/bootstrap_local.py check          # specs + qué falta
python3 scripts/bootstrap_local.py run --tests    # instala dependencias, baja nflverse, reconstruye y corre los tests
```
Reconstruye: caché nflverse (`games`, `players`, `pbp` 2015-hoy), `data/nfl_drive_sim_params.pkl`, `data/nfl_player_logs.parquet`,
`data/nba_live_history.jsonl` y `data/soccer/goal_events.jsonl`. No necesita llaves ni llama a Odds API / BallDontLie.
Lo que no se puede reconstruir (fotos de líneas pasadas, historial de Stake) está en la tabla de `docs/RECUPERACION.md`.
