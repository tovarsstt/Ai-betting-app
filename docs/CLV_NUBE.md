# CLV en la nube (2026-12-07)

Reemplaza al LaunchAgent de la Mac. Corre en GitHub Actions, **cuesta $0** y no usa llaves ni la cuota de Odds API.

## Qué hace
| Workflow | Cuándo | Qué hace |
|---|---|---|
| `clv-snapshots` | cada hora (minuto 7) y a mano | Guarda una foto de todas las líneas de ESPN (NFL, CFB, NBA, WNBA, MLB, NHL, fútbol) con `scripts/line_snapshots.py`. Luego recalcula `scripts/clv_report.py` con las piernas registradas. |
| `clv-log-leg` | a mano, desde el teléfono | Registra una pierna que apostaste. **Se niega a correr si el repo es público.** |

Todo se guarda en la rama **`clv-data`** (no en `main`):
`line_snapshots.jsonl`, `prop_lines*.jsonl` y `prop_prices_linemate.jsonl` (lineas de props de DraftKings via ESPN y precios de Linemate, que junta el `prop_snapshots.py --near` ya existente; las compara `props_vs_lines_report.py`), `stake_price_log.jsonl` (tus piernas), `clv_report.txt` y `clv_report.csv`. Cada corrida sube ~14 KB; al pasar 20 MB el archivo se comprime en `archive/`.

## Cómo usarlo
1. **Una sola vez:** el repo debe ser privado (Settings → General → Danger Zone → Change visibility) y este cambio debe estar en `main`, porque GitHub solo ejecuta los workflows programados desde la rama por defecto.
2. **Cada vez que apuestes una pierna de spread NFL:** app de GitHub → Actions → `clv-log-leg` → Run workflow.
   - `leg`: equipo y handicap, `DEN -2.5`
   - `game`: `VISITANTE @ LOCAL` con siglas de ESPN, `PHI @ DEN`
   - `odds`: cuota decimal de Stake, `1.43`
   - `p_fair`: opcional, probabilidad justa 0-1
3. **Ver el resultado:** rama `clv-data`, archivo `clv_report.txt`. Se actualiza solo cada hora, después de que pasa el kickoff.

## Qué mide y qué no (límites reales)
- **El "cierre" es la última línea de DraftKings en ESPN antes del kickoff**, con hasta 1 hora de retraso, no el cierre exacto ni el de una casa sharp como Pinnacle. Sirve para ver si compras mejor o peor que el mercado, pero es una aproximación.
- **El CLV está en puntos de spread, solo NFL.** Comprar puntos da CLV positivo pero baja la cuota; el número que cuenta es el `EV_por_$1`, y solo existe si pones `p_fair`.
- **Hacen falta cientos de piernas** para concluir algo. Con 4 piernas de un día (las únicas que quedaban en `data/clv_report.csv`, del 11 oct: CLV medio +1.62 pts, EV medio -6.9 %) no se puede decir nada.
- La captura es tan buena como tu disciplina de registrar cada pierna **antes** del kickoff.
- GitHub desactiva los workflows programados de un repo **público** tras 60 días sin actividad en el repo.

## Uso de minutos
Una corrida dura ~30 s y se factura como 1 min: unos 720 min/mes. Repo público: ilimitado. Repo privado: caben en los 2,000 min gratis.
