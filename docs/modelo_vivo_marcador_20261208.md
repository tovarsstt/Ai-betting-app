# Modo en vivo: ajuste de pases por marcador (2026-12-08)

## Que paso
DAL @ SEA, SGM de 5 piernas (Darnold >244.5 pases, Smith-Njigba >114.5 rec, Charbonnet >63.5 acarreo, Lamb >81.5 rec, SEA -5.5). Perdio: Darnold termino ~140 (esperado 237) y Smith-Njigba ~35 (esperado 117).
Al medio tiempo (SEA 30-10) el modo en vivo daba Darnold 38% y Smith-Njigba 6% (P conjunta 5.0%); en el Q2 con SEA 20-10 daba +17% de EV. Ambos numeros eran optimistas.

## Causa
`nfl_sgp_ticket.analyze(live=...)` escalaba lo que falta como `f * mu` (solo tiempo restante). El que va ganando pasa menos y corre mas; eso no entraba en la media.

## Medicion (nflverse pbp 2015-2026, 4,638 partidos de equipo, temporada regular)
Yardas por pase de la 2da mitad / esperado (promedio de la temporada del equipo / 2), segun margen al medio tiempo:

| Margen del equipo | Pases | Acarreos |
|---|---|---|
| +14 o mas | 0.70x | 1.15x |
| +7 a +13 | 0.79x | 1.13x |
| -14 o menos | 1.19x | 0.84x |

Ajuste lineal (entrenado 2015-2022, validado 2023-2026, n=1504): pases = 0.978 - 0.0169*margen.
Error absoluto medio por equipo-partido: **42.2 -> 38.9** yardas. Con +14 o mas la prediccion pasa de 119 a 81 vs 85 reales.
Acarreos: 26.0 -> 26.2 (sin mejora) => **no se aplica**.

## Cambio
`pass_script_mult(lead, f_rem)` en `scripts/nfl_sgp_ticket.py`: multiplicador = 0.99 - 0.0164 * ventaja * sqrt(0.5/f_rem), margen recortado a +-24 (rango medido), limites [0.5, 1.5]. Solo `passing_yards` y `receiving_yards`. Pruebas: `scripts/test_pass_script_mult.py`. Suite completa: 1278 passed.

Efecto en esta apuesta:
- Medio tiempo SEA 30-10: Darnold 38% -> 9%, Smith-Njigba 6% -> 0.5%, P conjunta 5.0% -> 0.4%.
- Q2 10:12 SEA 20-10: Darnold 61% -> 40%, P conjunta 10.6% -> 5.3% (EV +17% -> -41%).

## Limites
- Un solo partido perdido no valida el modelo; lo valida la medicion historica (n=4,638), que usa el promedio de temporada del equipo, no del jugador.
- El multiplicador de equipo se aplica igual a QB y receptores; el reparto de yardas entre receptores no se midio.
- Sigue siendo un modelo de volumen; el mercado ya incluye el marcador y no lo bate.
- Sin ESPN en este entorno: el estado en vivo se pasa a mano (marcador, reloj, yardas).

## Segunda medicion: receptores y corredores individuales (mismo dia)
Mismo metodo (promedio de temporada del jugador / 2, margen al medio tiempo; ajuste 2015-22, holdout 2023-26):
- **Receptores** (13,944 receptor-partidos, holdout 4,226): el multiplicador de equipo sirve (MAE 18.5 -> 18.0) y un ajuste propio sirve un poco mas (17.7; sesgo -0.87 -> +0.21): `0.935 - 0.0153*margen`. Se aplica con `pass_script_mult(..., kind="rec")`.
- **Corredores** (8,183, holdout 2,741): el ajuste de equipo NO transfiere. Con +14 o mas predice 30.3 yardas contra 24.1 reales; el error no mejora (16.6 -> 16.7). **No se aplica**: un RB individual comparte acarreos con relevos y no sube con la ventaja.

## Resultado real del partido (ESPN, final SEA 36 - DAL 10)
Darnold 137 pases (esperado 237; linea 244.5), Smith-Njigba 32 (linea 114.5), Charbonnet 111 por tierra (63.5, cumplida), Lamb 99 (81.5, cumplida), SEA -5.5 cumplida. Fallaron las dos piernas de pases.

## Datos para medir ventaja (limite 1)
ESPN core API expone las lineas de props de DraftKings (apertura y actual, sin cuotas): 735 props en este partido. El modulo ya existente `scripts/prop_snapshots.py --near` las guarda (y precios de dos lados de Linemate); ahora corre cada hora en el job de la nube (`clv-snapshots.yml`). `props_vs_lines_report.py` compara la ultima linea antes del kickoff contra el resultado.
