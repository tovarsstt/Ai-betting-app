#!/usr/bin/env python3
"""season_review.py: revision jugada por jugada de la temporada en curso (nflverse) contra las 3 temporadas anteriores.
  1) ENTORNO DE LA LIGA: puntos, ritmo, % de pase, EPA, sacks, perdidas, castigos, jugadas explosivas, 4a oportunidad, goles de campo/XP, patadas, zona roja, 3a oportunidad
     -> 2026 vs 2023-25 con z (binomial/t) para ver si el entorno CAMBIO (el simulador se entrena en 2023-26 con peso a la temporada actual)
  2) MERCADO: total real vs total de cierre y cobertura del spread por semana (schedules de nflverse)
  3) EQUIPOS: perfil ofensivo/defensivo de un par de equipos (para el juego de la semana)
Uso: python3 scripts/season_review.py [LA BUF]"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parent.parent / "data"
NV = Path("/tmp/kg/nflverse")
COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team", "play_type", "epa", "success", "pass", "rush", "sack", "interception", "fumble_lost", "penalty",
        "yards_gained", "air_yards", "yards_after_catch", "down", "ydstogo", "yardline_100", "qtr", "wp", "qb_hit", "touchdown", "field_goal_result", "extra_point_result", "kick_distance",
        "two_point_attempt", "two_point_conv_result", "game_seconds_remaining", "score_differential", "posteam_score", "defteam_score", "total_home_score", "total_away_score", "return_yards", "touchback",
        "complete_pass", "first_down", "punt_blocked", "third_down_converted", "third_down_failed", "fourth_down_converted", "fourth_down_failed", "pass_location", "run_location", "no_huddle", "shotgun", "qb_scramble"]


def load(years=(2023, 2024, 2025, 2026)):
    fr = []
    for y in years:
        f = NV / f"pbp_{y}.csv.gz"
        if not f.exists(): continue
        d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS); d = d[d.season_type == "REG"]; fr.append(d)
    return pd.concat(fr, ignore_index=True)


def z_prop(k1, n1, k0, n0):
    p = (k1 + k0) / max(n1 + n0, 1); se = np.sqrt(max(p * (1 - p) * (1 / max(n1, 1) + 1 / max(n0, 1)), 1e-12)); return (k1 / max(n1, 1) - k0 / max(n0, 1)) / se


def league(d):
    rows = {}
    for lab, g in (("2026", d[d.season == 2026]), ("2023-25", d[d.season < 2026])):
        gm = g.groupby("game_id").agg(h=("total_home_score", "max"), a=("total_away_score", "max")); n_g = len(gm)
        scrim = g[(g["pass"] == 1) | (g["rush"] == 1)]; db = scrim[(scrim["pass"] == 1)]; neut = scrim[(scrim.wp.between(.2, .8)) & (scrim.down.isin([1, 2])) & (scrim.qtr.isin([1, 2, 3]))]
        fg = g[g.play_type == "field_goal"]; xp = g[g.play_type == "extra_point"]; pu = g[g.play_type == "punt"]; ko = g[g.play_type == "kickoff"]
        rz = g[(g.yardline_100 <= 20) & ((g["pass"] == 1) | (g["rush"] == 1))]; f4 = g[(g.down == 4) & (g.play_type.isin(["pass", "run", "punt", "field_goal"])) & (g.ydstogo <= 5) & (g.yardline_100.between(35, 70))]
        t3 = scrim[scrim.down == 3]
        rows[lab] = {"juegos": n_g, "puntos_por_juego_equipo": float(((gm.h + gm.a) / 2).mean()), "total_por_juego": float((gm.h + gm.a).mean()), "jugadas_por_juego": len(scrim) / n_g,
                     "pase_neutral_pct": float(100 * neut["pass"].mean()), "epa_por_jugada": float(scrim.epa.mean()), "epa_pase": float(db.epa.mean()), "epa_carrera": float(scrim[scrim["rush"] == 1].epa.mean()),
                     "exito_pct": float(100 * scrim.success.mean()), "sack_pct_dropbacks": float(100 * db.sack.mean()), "int_pct_pases": float(100 * db.interception.mean()), "fumble_perdido_pct": float(100 * scrim.fumble_lost.mean()),
                     "castigos_por_juego": float(g.penalty.sum() / n_g), "explosivas_pase_pct": float(100 * (db.yards_gained >= 20).mean()), "explosivas_carrera_pct": float(100 * (scrim[scrim["rush"] == 1].yards_gained >= 10).mean()),
                     "completos_pct": float(100 * db[db.sack != 1].complete_pass.mean()), "aire_yds_por_pase": float(db.air_yards.mean()), "yac_por_recepcion": float(db[db.complete_pass == 1].yards_after_catch.mean()),
                     "FG_pct": float(100 * (fg.field_goal_result == "made").mean()), "FG_intentos_por_juego": len(fg) / n_g, "XP_pct": float(100 * (xp.extra_point_result == "good").mean()),
                     "2pt_intentos_por_juego": float(g.two_point_attempt.sum() / n_g), "2pt_conv_pct": float(100 * (g[g.two_point_attempt == 1].two_point_conv_result == "success").mean()) if (g.two_point_attempt == 1).any() else None,
                     "punts_por_juego": len(pu) / n_g, "kickoff_touchback_pct": float(100 * ko.touchback.mean()) if len(ko) else None, "kickoff_largo_prom": float(ko.kick_distance.mean()) if len(ko) else None,
                     "zona_roja_TD_pct": float(100 * (rz.touchdown == 1).mean()), "3a_conv_pct": float(100 * (t3.third_down_converted.sum() / max(len(t3), 1))),
                     "4a_ir_por_pct": float(100 * (f4.play_type.isin(["pass", "run"])).mean()), "qb_hit_pct": float(100 * db.qb_hit.mean()), "n_dropbacks": int(len(db)), "n_fg": int(len(fg)), "n_4a": int(len(f4)), "n_scrim": int(len(scrim))}
    return rows


def compare(L):
    a, b = L["2026"], L["2023-25"]; out = []
    prop = {"sack_pct_dropbacks": "n_dropbacks", "int_pct_pases": "n_dropbacks", "FG_pct": "n_fg", "4a_ir_por_pct": "n_4a", "fumble_perdido_pct": "n_scrim", "explosivas_pase_pct": "n_dropbacks", "exito_pct": "n_scrim", "qb_hit_pct": "n_dropbacks"}
    for k, v in a.items():
        if k in ("n_dropbacks", "n_fg", "n_4a", "n_scrim", "juegos") or v is None or b.get(k) is None: continue
        z = None
        if k in prop:
            n1, n0 = a[prop[k]], b[prop[k]]; z = z_prop(v / 100 * n1, n1, b[k] / 100 * n0, n0)
        out.append({"metrica": k, "2026": round(v, 2), "2023-25": round(b[k], 2), "dif": round(v - b[k], 2), "z": None if z is None else round(float(z), 2)})
    return out


def market(week_max=None):
    s = pd.read_parquet(Path(__file__).resolve().parent.parent / "nfl-lesiones-modelo" / "data_cache" / "schedules.parquet"); s = s[(s.season == 2026) & s.home_score.notna() & (s.game_type == "REG")].copy()
    s["total"] = s.home_score + s.away_score; s["res_tot"] = s.total - s.total_line; s["home_margin"] = s.home_score - s.away_score; s["res_ats"] = s.home_margin + s.spread_line * 0 - s.spread_line   # spread_line nflverse: positivo = local favorito
    s["res_ats"] = s.home_margin - s.spread_line
    g = s.groupby("week").agg(juegos=("game_id", "count"), total_medio=("total", "mean"), linea_media=("total_line", "mean"), res_total=("res_tot", "mean"), overs=("res_tot", lambda v: int((v > 0).sum())), unders=("res_tot", lambda v: int((v < 0).sum())), local_cubre=("res_ats", lambda v: int((v > 0).sum())), visita_cubre=("res_ats", lambda v: int((v < 0).sum())))
    return s, g.round(2)


def team_profile(d, team):
    o = d[(d.season == 2026) & (d.posteam == team) & ((d["pass"] == 1) | (d["rush"] == 1))]; df = d[(d.season == 2026) & (d.defteam == team) & ((d["pass"] == 1) | (d["rush"] == 1))]
    ng = o.game_id.nunique(); op, dp = o[o["pass"] == 1], df[df["pass"] == 1]
    r = lambda x: None if x != x else round(float(x), 3)
    return {"juegos": int(ng), "ATAQUE": {"epa_jugada": r(o.epa.mean()), "epa_pase": r(op.epa.mean()), "epa_carrera": r(o[o["rush"] == 1].epa.mean()), "exito_pct": r(100 * o.success.mean()), "pase_neutral_pct": r(100 * o[(o.wp.between(.2, .8)) & (o.down.isin([1, 2]))]["pass"].mean()),
                                         "sack_pct": r(100 * op.sack.mean()), "qb_hit_pct": r(100 * op.qb_hit.mean()), "aire_yds": r(op.air_yards.mean()), "yac": r(op[op.complete_pass == 1].yards_after_catch.mean()), "explosivas_pase_pct": r(100 * (op.yards_gained >= 20).mean()),
                                         "jugadas_por_juego": r(len(o) / ng), "castigos_por_juego": r(d[(d.season == 2026) & (d.posteam == team)].penalty.sum() / ng), "zona_roja_TD_pct": r(100 * (o[o.yardline_100 <= 20].touchdown == 1).mean()),
                                         "3a_conv_pct": r(100 * o[o.down == 3].third_down_converted.sum() / max((o.down == 3).sum(), 1))},
            "DEFENSA": {"epa_jugada": r(df.epa.mean()), "epa_pase": r(dp.epa.mean()), "epa_carrera": r(df[df["rush"] == 1].epa.mean()), "sack_pct": r(100 * dp.sack.mean()), "qb_hit_pct": r(100 * dp.qb_hit.mean()), "int_pct": r(100 * dp.interception.mean()),
                        "explosivas_pase_permitidas_pct": r(100 * (dp.yards_gained >= 20).mean()), "zona_roja_TD_pct_permitido": r(100 * (df[df.yardline_100 <= 20].touchdown == 1).mean()), "3a_conv_permitida_pct": r(100 * df[df.down == 3].third_down_converted.sum() / max((df.down == 3).sum(), 1))}}


if __name__ == "__main__":
    d = load(); L = league(d); C = compare(L); s, g = market()
    teams = sys.argv[1:3] or ["LA", "BUF"]
    out = {"liga": C, "mercado_por_semana": g.reset_index().to_dict("records"), "equipos": {t: team_profile(d, t) for t in teams}}
    (D / "season_review_2026.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print("juegos 2026:", L["2026"]["juegos"], "| 2023-25:", L["2023-25"]["juegos"])
    for c in sorted(C, key=lambda x: -abs(x["z"]) if x["z"] is not None else 0)[:40]: print(f'  {c["metrica"]:30} 2026 {c["2026"]:8}  2023-25 {c["2023-25"]:8}  dif {c["dif"]:7}  z {c["z"]}')
    print("\nMERCADO 2026 (por semana):"); print(g.to_string())
    tot = s.res_tot; print("TOTAL: real - linea media %.2f (n=%d, sd %.1f, se %.2f) | overs %d unders %d | local cubre %d visita cubre %d" % (tot.mean(), len(s), tot.std(), tot.std() / np.sqrt(len(s)), (tot > 0).sum(), (tot < 0).sum(), (s.res_ats > 0).sum(), (s.res_ats < 0).sum()))
