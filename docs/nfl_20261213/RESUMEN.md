# NFL domingo 2026-12-13 + Army-Navy 2026-12-12 — resumen

Sim: 200,000 juegos por partido, drive/play-level (`nfl_slate_box.py`), 13 juegos. Reportes completos con box score, props y un juego simulado
representativo jugada por jugada: un `.md` por partido en esta carpeta. Líneas de referencia: DraftKings via ESPN (no hay precios Stake de hoy).

## Limitaciones (honestas)
- Inactivos del domingo **no estaban publicados** (404) y el clima está bloqueado: el sim corre con alineación "usual", sin bajas. Re-correr ~90 min antes del kickoff.
- Walk-forward 2024-25 (388 juegos): cualquier peso del sim contra el cierre de mercado empeora el log-loss. El mercado es el mejor centro.
  Por eso la tarjeta oficial (`nfl_slate_final.py`) usa W_SIM=0 para el moneyline.
- `P(cubre)` y `Over` de la tarjeta salen de re-ponderar juegos del sim para igualar ML y total; **no ancla el spread**, así que % raros (ej. DET cubre 66%) son
  artefactos de forma de la distribución, no ventaja real.

## Ganador: sim puro vs mercado (de-vig)
| Juego | Local | Sim | Mercado | Diferencia |
|---|---|---|---|---|
| KC @ CIN | CIN | 36% | 44% | sim más a favor de KC |
| ATL @ CLE | CLE | 52% | 61% | sim más a favor de ATL |
| TEN @ DET | DET | 93% | 82% | sim más a favor de DET |
| CHI @ MIA | MIA | 13% | 10% | = |
| DEN @ NYJ | NYJ | 26% | 41% | sim más a favor de DEN (mayor brecha) |
| IND @ PHI | PHI | 42% | 58% | sim más a favor de IND |
| HOU @ WAS | WAS | 41% | 41% | = |
| NO @ CAR | CAR | 70% | 68% | = |
| TB @ BAL | BAL | 56% | 56% | = |
| LAC @ LV | LV | 43% | 61% | sim más a favor de LAC (mayor brecha) |
| LA @ SF | SF | 68% | 69% | = |
| NYG @ SEA | SEA | 82% | 79% | = |
| BUF @ GB | GB | 37% | 43% | sim más a favor de BUF |

## Total: sim crudo vs línea DK
ATL@CLE 41.9 vs 35.5 · NYG@SEA 45.0 vs 39.5 · LA@SF 51.9 vs 46.5 · TB@BAL 46.3 vs 43.5 · CHI@MIA 43.2 vs 40.5 (sim arriba);
TEN@DET 49.1 vs 53.5 · LAC@LV 40.9 vs 43.5 (sim abajo). El resto dentro de 2 pts. El sim tiende a regresar los totales extremos hacia ~44,
así que ATL@CLE y NYG@SEA (totales muy bajos) son los menos creíbles.

## Lectura
No hay ventaja demostrada. Donde el sim discrepa más del mercado (DEN, LAC, IND, ATL) son los spots a revisar **después** de que salgan los inactivos:
si el mercado se mueve hacia el sim, la discrepancia era información; si no, era ruido del modelo. Stake chico o ninguno.

## Army-Navy (único FBS de hoy, MetLife, neutral, NAVY -3, total 38.5)
`cfb_box_sim.py` 200k: Army 64% / total 64 pts. **No es confiable**: sin ajuste de calendario (11 juegos por equipo), anota ~3 pts por drive. El mercado
(Navy -3, total 38.5) es el centro. FCS de hoy (SDSU, SFA, Tarleton, SC State) no están cubiertos por las herramientas CFB del repo.
