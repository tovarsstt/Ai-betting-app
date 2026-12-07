# Recuperación tras perder la laptop (2026-12-07)

Esta guía existe para que nada dependa de una sola máquina. Lo que está en GitHub se recupera con `git clone`.
Lo que **no** está en GitHub (porque `.gitignore` lo excluye) se pierde con la laptop; abajo está cómo rehacerlo.

## 1. Levantar el proyecto en una máquina nueva
```bash
git clone https://github.com/tovarsstt/Ai-betting-app && cd Ai-betting-app
npm install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q          # todo offline; no llama a Odds API ni a BallDontLie
npm run typecheck
```
`requirements.txt` no existía antes: las dependencias de Python vivían solo en la laptop. Las versiones fijadas son las
con las que se corrió la suite completa.

## 2. Llaves que hay que regenerar (nunca se guardan en git)
Crear `.env` desde `.env.example`. Las llaves de la laptop robada se consideran expuestas: **no reutilizarlas**, regenerarlas.

| Variable | Dónde se genera |
|---|---|
| `ODDS_API_KEY` | the-odds-api.com (cuota limitada: ver `ODDS_QUOTA_FLOOR`) |
| `BALLDONTLIE_API_KEY` | balldontlie.io |
| `GEMINI_API_KEY`, `VITE_GEMINI_API_KEY` | Google AI Studio |
| `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY` | consolas de cada proveedor |
| `ODDSPAPI_KEY`, `ODDSPAPI_STAKE_KEY` | oddspapi.io (nivel gratis 250 req/mes) |
| `APP_TOKEN` | cualquier cadena larga aleatoria; sin ella la app corre solo local |
| Token del bot de Telegram | @BotFather → `/revoke` y crear uno nuevo |

Regla del proyecto (CLAUDE.md): nunca llamar Odds API ni BallDontLie en pruebas o depuración.

## 3. Datos que no estaban en git y qué hacer con ellos
| Dato (ignorado por git) | Se puede regenerar | Cómo |
|---|---|---|
| `~/.cache/nflverse/` (pbp 2015-2026, `games.csv`, `players.csv`) | Sí, gratis (público en nflverse) | `refresh_all.py` solo repone el pbp de la temporada en curso. Los años viejos, `games.csv` y `players.csv` se bajan a mano de los releases de `nflverse/nflverse-data` y `nflverse/nfldata` (URL en `scripts/refresh_all.py` y `scripts/nfl_epa_lab.py`) |
| `~/.cache/caveman_odds/` (aperturas ESPN 2024-26, CSV football-data) | Parcial | football-data.co.uk es público; las aperturas ESPN históricas no se pueden recuperar |
| `data/nfl_drive_sim_params.pkl`, `data/nfl_player_logs.parquet` | Sí, una vez que el pbp esté bajado | `refresh_all.py` (params) y `scripts/build_nfl_player_logs.py` (logs) |
| `data/stake_history/bets.csv` (historial de apuestas) | Sí, desde Stake | abrir Mis apuestas en Stake, correr `scripts/stake_history_extract.js` en la consola, luego `python3 scripts/stake_history.py parse DUMP.json` |
| `data/ticket_log.jsonl`, `data/stake_price_log.jsonl` | No | registros hechos al apostar; lo perdido no se reconstruye |
| `data/line_snapshots.jsonl`, `data/prop_lines*.jsonl`, `data/*_history.jsonl` | No (hacia atrás) | las fotos de líneas solo existen si estuvieron corriendo; reanudar con `prop_snapshots.py` y `line_snapshots.py` |
| `scripts/kronos/`, `integrations/` (clones externos) | Sí | volver a clonarlos |
| Memoria y agentes de Claude en `~/.claude` | No | las reglas del proyecto sí están en `.claude/rules/` |

## 4. Tareas programadas que murieron con la Mac
`refresh_all.py` corría con **launchd** en la laptop (cada 6 h). También los jobs de fotos de líneas y props y
`ENABLE_CLV_CAPTURE`. Sin ellos no hay refresco automático ni captura de precios de cierre. Hay que reprogramarlos en la
máquina nueva (launchd/cron) o moverlos a un servicio en la nube. Esta guía no lo hace por sí sola.

## 5. Regla para que esto no vuelva a pasar
- Todo cambio de código se commitea y se pushea el mismo día. El último push antes de perder la laptop fue el 29 nov; lo hecho entre el 29 nov y el 7 dic sin commitear se perdió.
- Los datos personales (tickets, historial de apuestas) no van a un repositorio público. El repo debe ser privado.
- Las ramas viejas (`claude/*`, `data/*`) no comparten historia con `main`: no borrarlas, contienen trabajo que `main` no tiene.
