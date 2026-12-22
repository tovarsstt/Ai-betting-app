#!/usr/bin/env python3
"""
nfl_sgp_ticket.py — "Multi apuesta del mismo partido" de Stake (NFL): handicap + total + props de jugador, evaluada con UNA simulacion conjunta.

  guion del partido  = simulador drive por drive (margen y total por partido simulado, lesiones/QB incluidos)
  jugadores          = bitacora nflverse (data/nfl_player_logs.parquet) + regresion de rol sobre el guion (nfl_sgp.py) + residuos de un mismo equipo-partido real
  resultado          = P conjunta exacta (mismos partidos simulados), P por pierna, producto ingenuo, pierna que mas pesa, mejores sub-combinaciones y EV vs la cuota del ticket.
Soporta: handicap, total del partido, yardas de pase (QB), yardas por acarreo (RB), yardas de recepcion y recepciones (WR/TE). Lo demas se marca "no modelado" (no se inventa).
"""
from __future__ import annotations
import itertools, json, os, re, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import ticket_parser as tp
import nfl_sgp as S
from nfl_slate_props import _recal_binary
import nfl_sim_service as ns

LOGS = Path(__file__).parent.parent / "data" / "nfl_player_logs.parquet"
NUM = r"[-+]?\d+(?:[.,]\d+)?"
PROP = re.compile(rf"^(?P<side>Sobre|Bajo|Más de|Menos de)\s+(?P<line>{NUM})\s+(?P<mk>.+)$", re.I)
TOTL = re.compile(rf"^(?P<side>Sobre|Bajo|Más de|Menos de)\s+(?P<line>{NUM})\s*$", re.I)
HC = re.compile(rf"^(?P<team>.+?)\s*\((?P<line>{NUM})\)\s*$")
STAT_MAP = [(k, ("rush_rec", "RB", "val")) for k in ("carrera y recepci", "acarreo y recepci", "carrera + recepci", "acarreo + recepci", "rushing + receiving", "rushing and receiving")] + [("recepción más larga", ("long", "WR", "long")), ("recepcion mas larga", ("long", "WR", "long")), ("longest reception", ("long", "WR", "long")),
            ("touchdown en cualquier momento", ("anytime_td", "RB", "td")), ("intentos de acarreo", ("carries", "RB", "car")), ("yardas de recepci", ("receiving_yards", "WR", "val")), ("recepciones", ("receptions", "WR", "rec")), ("yardas por pases", ("passing_yards", "QB", "val")),
            ("yardas por pase", ("passing_yards", "QB", "val")), ("yardas por acarreo", ("rushing_yards", "RB", "val")), ("yardas de carrera", ("rushing_yards", "RB", "val"))]


def _f(x): return float(str(x).replace(",", "."))


_PROPS_CAL = None
_CAL_STAT = {"receiving_yards": "recY", "rushing_yards": "rushY", "passing_yards": "passY"}


def _props_cal() -> dict:
    """data/nfl_props_calibration.json (walk-forward 2026): yardage k/s and anytime-TD logit a/b fitted against real box scores. NFL_PROPS_CAL=0 disables."""
    global _PROPS_CAL
    if _PROPS_CAL is None:
        f = Path(__file__).parent.parent / "data" / "nfl_props_calibration.json"
        _PROPS_CAL = json.loads(f.read_text())["stats"] if f.exists() else {}
    return _PROPS_CAL


def _absence_cfg() -> dict:
    f = Path(__file__).parent.parent / "data" / "nfl_props_calibration.json"
    return json.loads(f.read_text()).get("absence", {}) if f.exists() else {}


def absence_factor(stat: str, missing: float) -> float:
    """1 + slope * volume missing (targets or carries per game of Out/Doubtful teammates), capped. Measured 2022-26: +1.1% receiving yards per missing target, +1.6% rushing yards per missing carry."""
    c = _absence_cfg().get(stat)
    return 1.0 if not c or missing <= 0 else min(1.0 + c["per_unit"] * missing, c["cap"])


def missing_volume(injuries: list, team: str, logs: pd.DataFrame, col: str, min_vol: float | None = None) -> float:
    """Sum of the recent per-game targets/carries (last 6 games) of this team's Out/Doubtful players."""
    thr = min_vol if min_vol is not None else (2.0 if col == "targets" else 5.0)
    names = {_norm(i["player"]) for i in injuries if i.get("team") == team and str(i.get("status", "")).lower() in ("out", "doubtful")}
    tot = 0.0
    for pid, g in logs[logs.player_display_name.map(_norm).isin(names)].groupby("player_id"):
        g = g.sort_values(["season", "week"]).tail(6)
        v = float(g[col].fillna(0).mean()) if len(g) >= 2 else 0.0
        tot += v if v >= thr else 0.0
    return tot


def apply_absence(st: dict, pmap: dict, injuries: list, logs: pd.DataFrame) -> tuple[dict, dict]:
    """Scale yardage of players whose teammates are Out/Doubtful. Returns (new st, {player: factor})."""
    out, info = dict(st), {}
    out_names = {_norm(i["player"]) for i in injuries if str(i.get("status", "")).lower() in ("out", "doubtful")}
    col_of = {"receiving_yards": ("recY", "targets"), "rushing_yards": ("rushY", "carries")}
    for key, x in st.items():
        pl = pmap.get(key)
        if pl is None or pl["stat"] != "val" or _norm(pl["_label"]) in out_names:
            continue
        stat, col = col_of.get(key.split("|")[1], (None, None))
        if stat is None:
            continue
        f = absence_factor(stat, missing_volume(injuries, pl["team"], logs, col))
        if f > 1.0:
            out[key], info[key] = np.asarray(x, float) * f, round(f, 3)
    return out, info


def calibrate_stats(st: dict, pmap: dict) -> dict:
    """Same calibration as nfl_slate_props.calibrate_props applied to this ticket's simulated player stats (the raw logs-based means ran 10-17% over real results)."""
    if os.environ.get("NFL_PROPS_CAL", "1") == "0":
        return st
    cal, out = _props_cal(), dict(st)
    for key, x in st.items():
        pl = pmap.get(key)
        if pl is None:
            continue
        if pl["stat"] in ("td", "wrte_td"):
            stat = "ATD"
        elif pl["stat"] == "val":
            stat = _CAL_STAT.get(key.split("|")[1])
        else:
            continue
        c = cal.get(stat)
        if not c:
            continue
        a = np.asarray(x, float)
        if "a" in c:
            out[key] = _recal_binary(a, c["a"], c["b"], zlib.crc32(key.encode()))
        else:
            med = float(np.median(a))
            out[key] = np.maximum(c["k"] * (med + c["s"] * (a - med)), 0.0)
    return out


def _quantile_map(x: np.ndarray, grid: np.ndarray, pmf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace x by the value of the same rank under the target pmf (keeps the ordering, so correlation with other legs survives)."""
    order = np.argsort(x + rng.random(len(x)) * 1e-6, kind="stable")
    u = np.empty(len(x)); u[order] = (np.arange(len(x)) + 0.5) / len(x)
    cdf = np.cumsum(pmf) / np.sum(pmf)
    return grid[np.minimum(np.searchsorted(cdf, u), len(grid) - 1)].astype(float)


def anchor_to_market(M: np.ndarray, T: np.ndarray, home_spread: float, total: float, q_cover: float = 0.5, q_over: float = 0.5, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Give the simulated script the MARKET's margin and total distribution (nfl_fair: key numbers, price-aware) keeping each game's rank, so the player legs keep their dependence on the script.
    Backtest 2024-25: the raw sim carries zero weight over the close, so the margin/total marginals come from the market and the simulator only supplies the dependence."""
    import nfl_fair
    if not nfl_fair.PARAMS.exists():
        return M, T
    mp, tp = nfl_fair.distributions(json.loads(nfl_fair.PARAMS.read_text()), -float(home_spread), float(total), q_cover, q_over)
    rng = np.random.default_rng(seed)
    return _quantile_map(M, nfl_fair.MARGINS, mp[0], rng), _quantile_map(T, nfl_fair.TOTALS, tp[0], rng)


def _usage_kw(D, logs: pd.DataFrame | None, pid: str | None) -> dict:
    """`usage=` for nfl_prop_direct (snap share, share of team targets / carries of his last games) when the logs carry it; empty otherwise, which means the average player."""
    u = D.player_usage(logs, pid) if logs is not None and pid else None
    return {"usage": u} if u else {}


def _live_pred(pl: dict, stat_name: str, live: dict, home: str, logs: pd.DataFrame) -> float | None:
    """Pregame per-player prediction (nfl_prop_direct) for a live yardage leg; None when the stat is not modelled, the player is not a regular, or there is no pregame line."""
    import nfl_prop_direct as D
    stat, pre = D.stat_for(stat_name, pl.get("pos")), live.get("pregame")
    if not stat or not pre or not pl.get("pid"):
        return None
    vals, vol6 = D.player_history(logs, pl["pid"], stat)
    if not D.is_regular(stat, vol6):
        return None
    mu_home, total = pre
    mu = mu_home if pl["team"] == home else -mu_home
    return D.predict(D.load(), stat, vals, total / 2 + mu / 2, total, **_usage_kw(D, logs, pl["pid"]))


def anchor_live_margin(M: np.ndarray, mean: float, sd: float, seed: int = 13, sample: np.ndarray | None = None) -> np.ndarray:
    """EN VIVO: give the simulated final margins the calibrated state distribution N(mean, sd) (nfl_live.state_mean_sd: score, clock, ball, field position) keeping each row's rank,
    so player legs keep their dependence on the script. Rounded to whole points; a rounded 0 keeps the sign of the unrounded value (ties are ~0.3% in the NFL).
    sample (ultimos 18 min, nfl_live.late_final_margins): margenes finales empiricos; se usan sus cuantiles en vez de la normal."""
    from scipy.stats import norm
    M = np.asarray(M, float)
    order = np.argsort(M + np.random.default_rng(seed).random(len(M)) * 1e-6, kind="stable")
    u = np.empty(len(M)); u[order] = (np.arange(len(M)) + 0.5) / len(M)
    if sample is not None and len(sample):
        s = np.sort(np.asarray(sample, float))
        return s[np.minimum((u * len(s)).astype(int), len(s) - 1)]
    x = mean + sd * norm.ppf(u)
    r = np.round(x)
    return np.where(r == 0, np.sign(x) + (x == 0), r)


_LIVE_PROPS = None
_LIVE_STAT = {"receiving_yards": "recY", "rushing_yards": "rushY", "passing_yards": "passY"}


def td_time_factor(f: float) -> float:
    """a(f) of the live TD rule 1-(1-p)^(f*a): measured on nflverse play by play 2022-26 (data/nfl_live_props.json 'td_time'); 1.0 without data."""
    global _LIVE_PROPS
    if _LIVE_PROPS is None:
        _LIVE_PROPS = json.loads((Path(__file__).resolve().parent.parent / "data" / "nfl_live_props.json").read_text())
    tab = _LIVE_PROPS.get("td_time")
    if not tab:
        return 1.0
    ks = sorted(float(k) for k in tab)
    return float(np.interp(min(max(f, ks[0]), ks[-1]), ks, [tab[str(k)] for k in ks]))


def lead_bucket(lead: float) -> int:
    """Cubeta de ventaja del equipo del jugador: <=-9, -8..-4, -3..-1, 0, 1..3, 4..8, >=9 -> 0..6 (edges en data/nfl_live_props.json)."""
    global _LIVE_PROPS
    if _LIVE_PROPS is None:
        _LIVE_PROPS = json.loads((Path(__file__).resolve().parent.parent / "data" / "nfl_live_props.json").read_text())
    return int(np.searchsorted(np.array(_LIVE_PROPS["lead_edges"]) + 0.5, lead))


def live_remaining(rem_sim: np.ndarray, f: float, pred: float, cur: float, stat: str, lead: float | None = None) -> np.ndarray:
    """EN VIVO: map the simulated remaining yards (their ranks carry the script) onto the remaining-yards distribution fitted on nflverse play by play
    (data/nfl_live_props.json): mean a*f*pred + c*cur, spread = empirical quantiles of remaining/mean, interpolated between f = 0.125, 0.25, 0.5, 0.75.
    lead (ventaja actual del equipo del jugador): multiplica la media por lead_mult de su cubeta (el que gana por 9+ al final recibe y lanza mucho menos, el RB que gana por poco corre mas)."""
    global _LIVE_PROPS
    if _LIVE_PROPS is None:
        _LIVE_PROPS = json.loads((Path(__file__).resolve().parent.parent / "data" / "nfl_live_props.json").read_text())
    P = _LIVE_PROPS[stat]
    ks = sorted(float(k) for k in P)
    fc = min(max(f, ks[0]), ks[-1])
    hi = next(k for k in ks if k >= fc); lo = max(k for k in ks if k <= fc)
    w = 0.0 if hi == lo else (fc - lo) / (hi - lo)
    pick = lambda name: (1 - w) * np.array(P[str(lo)][name]) + w * np.array(P[str(hi)][name])
    a, c = pick("coef")
    m = max(a * f * pred + c * cur, 0.5)
    z = pick("z")
    if lead is not None and "lead_mult" in P[str(lo)]:
        m = max(m * float(pick("lead_mult")[lead_bucket(lead)]), 0.5)
        z = pick("z_lead")
    x = np.asarray(rem_sim, float)
    order = np.argsort(x + np.random.default_rng(17).random(len(x)) * 1e-6, kind="stable")
    u = np.empty(len(x)); u[order] = (np.arange(len(x)) + 0.5) / len(x)
    return m * np.interp(u, np.linspace(0.005, 0.995, len(z)), z)


def scale_to_prob(x: np.ndarray, line: float, p_over: float, side: str) -> np.ndarray:
    """Multiply x by c so that P(x > line) = p_over (side over) or P(x < line) = 1 - p_over (under); keeps the rank order. c is searched in [0.3, 3]."""
    x = np.asarray(x, float)
    over = side == "over"
    target = p_over if over else 1.0 - p_over
    f = (lambda c: float((x * c > line).mean())) if over else (lambda c: float((x * c < line).mean()))
    lo, hi = 0.3, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if (f(mid) < target) == over:
            lo = mid
        else:
            hi = mid
    return x * (lo + hi) / 2


def anchor_marginals(st: dict, pmap: dict, legs: list, margin_mean: float, total_mean: float, home: str, logs: pd.DataFrame, factors: dict | None = None) -> tuple[dict, dict]:
    """Yardage legs get the per-player P(over) of nfl_prop_direct (validated out of sample) as marginal; the simulated rows only supply the dependence. NFL_PROP_DIRECT=0 disables."""
    import nfl_prop_direct as D
    if os.environ.get("NFL_PROP_DIRECT", "1") == "0":
        return st, {}
    model, out, info = D.load(), dict(st), {}
    for lg in legs:
        key = lg.get("_key")
        pl = pmap.get(key) if key else None
        if lg["kind"] != "prop" or pl is None or pl["stat"] != "val" or lg.get("_skip"):
            continue
        stat = D.stat_for(key.split("|")[1], pl.get("pos"))
        mu = margin_mean if pl["team"] == home else -margin_mean
        f = (factors or {}).get(key, 1.0)                                  # teammates Out/Doubtful: P(f * yards > line)
        vals, vol6 = D.player_history(logs, pl["pid"], stat) if stat else ([], 0.0)
        p = D.p_over(model, stat, vals, lg["line"] / f, total_mean / 2 + mu / 2, total_mean, **_usage_kw(D, logs, pl["pid"])) if stat and D.is_regular(stat, vol6) else None
        if p is None:
            continue
        out[key] = scale_to_prob(out[key], lg["line"], p, lg["side"])
        info[key] = round(p, 4)
    return out, info


def _wrte_games() -> pd.DataFrame:
    return pd.read_parquet(Path(__file__).resolve().parent.parent / "data" / "nfl_wrte_games.parquet")


def set_binary_mean(a: np.ndarray, q: float, seed: int = 0) -> np.ndarray:
    """Move the mean of a 0/1 array to q by thinning ones or adding ones, so rows stay binary and the dependence with other legs survives."""
    a = (np.asarray(a, float) >= 1).astype(float)                    # TD counts (0, 1, 2) -> scored or not
    p = float(np.clip(a.mean(), 1e-3, 1 - 1e-3))
    u = np.random.default_rng(seed).random(a.shape)
    if q < p:
        return np.where(a > 0, (u < q / p).astype(float), 0.0)
    return np.where(a > 0, 1.0, (u < (q - p) / (1 - p)).astype(float))


def _rb_games() -> pd.DataFrame | None:
    f = Path(__file__).resolve().parent.parent / "data" / "nfl_rb_games.parquet"
    return pd.read_parquet(f) if f.exists() else None


def anchor_td(st: dict, pmap: dict, margin_mean: float, total_mean: float, home: str, wrte: pd.DataFrame, rb: pd.DataFrame | None = None, logs: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """WR/TE anytime-TD legs get the per-player P(receiving TD) of nfl_prop_direct.p_td as marginal (own TD-game rate, targets, team implied points; validated out of sample).
    RB anytime-TD legs (stat 'td') get nfl_prop_direct.p_rb_td (own TD-game rate, carries, targets, implied points) when the RB game table is given."""
    import nfl_prop_direct as D
    if os.environ.get("NFL_PROP_DIRECT", "1") == "0":
        return st, {}
    models, out, info = D.load(), dict(st), {}
    for key, pl in pmap.items():
        if pl["stat"] not in ("wrte_td", "td") or key not in out or (pl["stat"] == "td" and rb is None):
            continue
        mu = margin_mean if pl["team"] == home else -margin_mean
        imp = total_mean / 2 + mu / 2
        if pl["stat"] == "td":
            pid = (pmap.get(pl.get("car_key")) or {}).get("pid")
            flags, car6, tgt6 = D.rb_td_history(rb, pid) if pid else ([], 0.0, 0.0)
            p = D.p_rb_td(models.get("tdRB", {}), flags, car6, tgt6, imp, **_usage_kw(D, logs, pid))
        else:
            pid = (pmap.get(pl.get("yds_key")) or {}).get("pid")
            flags, tgt6 = D.td_history(wrte, pid) if pid else ([], 0.0)
            p = D.p_td(models.get("tdWR", {}), flags, tgt6, imp, **_usage_kw(D, logs, pid))
        if p is None:
            continue
        out[key] = set_binary_mean(out[key], p, zlib.crc32((key + "|direct").encode()))    # other seed than calibrate_stats: the same uniforms would pick the same rows
        info[key] = round(p, 4)
    return out, info


def parse_sgp(text: str) -> dict | None:
    lines = [l.strip() for l in text.replace("\r", "").split("\n")]
    if not any(l.lower().startswith("multi apuesta del mismo partido") for l in lines):
        return None
    teams = next(((m.group(1).strip(), m.group(2).strip()) for l in lines for m in [re.match(r"^(.+?)\s+-\s+(.+?)$", l)] if m and not re.search(r"\d{1,2}:\d{2}", l) and "oct" not in l.lower()), None)
    legs, i, n = [], 0, len(lines)
    while i < n:
        l = lines[i]
        nxt = [t for t in lines[i + 1:i + 4] if t]
        m = PROP.match(l)
        if m and nxt:
            legs.append({"kind": "prop", "side": "over" if m.group("side").lower() in ("sobre", "más de") else "under", "line": _f(m.group("line")), "market": m.group("mk"), "player": nxt[0]})
            i += 2; continue
        m = TOTL.match(l)
        if m and nxt and nxt[0].lower().startswith("total"):
            legs.append({"kind": "total", "side": "over" if m.group("side").lower() in ("sobre", "más de") else "under", "line": _f(m.group("line"))}); i += 2; continue
        if nxt and nxt[0].lower().startswith("ganador (") and not PROP.match(l) and not TOTL.match(l) and " - " not in l:       # "Atlanta Falcons / Ganador (incl. tiempo adicional)" = moneyline
            legs.append({"kind": "ml", "team": l}); i += 2; continue
        m = HC.match(l)
        if m and nxt and nxt[0].lower().startswith(("hándicap", "handicap")):
            legs.append({"kind": "spread", "team": m.group("team"), "line": _f(m.group("line"))}); i += 2; continue
        i += 1
    def after(key):
        for k, l in enumerate(lines):
            if l.lower() == key:
                nx = next((t for t in lines[k + 1:] if t), "")
                try: return _f(nx)
                except Exception: return None
    odds, stake, pay, cash = after("cuotas"), after("apuesta"), after("pago"), after("retirarse")
    est = next((l for l in lines if l in ("Perdida", "Ganador", "Ganada", "Retirado")), None)
    mdecl = next((re.search(r"\((\d+)\s*$", l) for l in lines if l.lower().startswith("multi apuesta del mismo partido") and re.search(r"\((\d+)\s*$", l)), None)
    return {"declared_legs": int(mdecl.group(1)) if mdecl else None, "teams": teams, "legs": legs, "odds": odds, "stake": stake, "payout": pay, "cashout": cash, "estado": est}


def pass_script_mult(lead: float, f_rem: float) -> float:
    """Multiplicador de yardas por pase restantes segun el marcador (lead = ventaja del equipo del jugador). Medido en nflverse 2015-2026 (4,638 partidos de equipo; ajuste 2015-22, validado 2023-26: MAE 42.2 -> 38.9):
    pases 2da mitad / esperado = 0.99 - 0.0164*ventaja_al_medio_tiempo (arriba por 14+ => 0.70x; abajo por 14+ => 1.19x). La ventaja se normaliza al medio tiempo con lead*sqrt(0.5/f_rem): misma ventaja pesa menos con mas tiempo.
    Solo pases/recepciones: el equivalente de acarreos no mejoro el error fuera de muestra (26.0 -> 26.2) y no se aplica."""
    z = float(lead) * (0.5 / max(float(f_rem), 0.02)) ** 0.5
    return float(min(1.5, max(0.5, 0.99 - 0.0164 * max(-24.0, min(24.0, z)))))


def _norm(s): return re.sub(r"[^a-z]", "", str(s).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", ""))


_SNAPS = {}


def _snaps():
    if "d" not in _SNAPS:
        f = Path(__file__).resolve().parent.parent / "nfl-lesiones-modelo" / "data_cache" / "snap_counts.parquet"
        if not f.exists():
            f = Path(__file__).resolve().parent.parent.parent.parent.parent / "nfl-lesiones-modelo" / "data_cache" / "snap_counts.parquet"
        d = pd.read_parquet(f, columns=["player", "season", "week", "offense_pct"]) if f.exists() else None
        if d is not None: d["_n"] = d.player.map(lambda x: re.sub(r"[^a-z]", "", str(x).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", "")))
        _SNAPS["d"] = d
    return _SNAPS["d"]


def starter_games(full: pd.DataFrame, role_hint: str, default: pd.DataFrame) -> pd.DataFrame:
    """Un QB que abre el juego se mide solo con partidos en que JUGO como titular. El criterio es el ROL (>=50% de snaps ofensivos, nflverse snap_counts), NUNCA el resultado:
    filtrar por 'acarreos >= 8' para predecir acarreos infla a los RB de rotacion (Corum salia con 10.9 acarreos contra una linea de 7.5). Sin snaps o con menos de 4 partidos asi, se usa
    el criterio de volumen del QB (>=15 intentos) y, para el resto de roles, la bitacora tal cual. Los cameos de relevo hunden el promedio de un titular (Huntley salia con 106 yds vs linea 180.5)."""
    if role_hint != "QB":
        return default
    sn = _snaps()
    if sn is not None and "player_display_name" in full.columns:
        f = full.assign(_n=full.player_display_name.map(lambda x: re.sub(r"[^a-z]", "", str(x).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", "")))).merge(sn[["_n", "season", "week", "offense_pct"]], on=["_n", "season", "week"], how="left")
        st = f[f.offense_pct.fillna(0) >= 0.5].head(17)
        if len(st) >= 4:
            return st.drop(columns=["_n", "offense_pct"])
    st = full[full["attempts"].fillna(0) >= 15].head(17)
    return st if len(st) >= 4 else default


def build_player(name: str, stat_col: str, role_hint: str, home: str, away: str, logs: pd.DataFrame):
    nm = _norm(name)
    cand = logs[logs.player_display_name.map(_norm) == nm]
    if cand.empty:
        cand = logs[logs.player_display_name.map(_norm).str.contains(nm[:8], na=False) & logs.player_display_name.map(lambda x: _norm(x)[-5:] == nm[-5:])]
    if cand.empty:
        return None, f"jugador '{name}' sin bitacora"
    cand = cand[cand.team.isin([home, away])] if cand.team.isin([home, away]).any() else cand
    pid = cand.sort_values(["season", "week"]).iloc[-1].player_id
    g = logs[logs.player_id == pid].sort_values(["season", "week"], ascending=False).head(17)
    pos = g.iloc[0].position; team = g.iloc[0].team
    try:
        import roster_moves as _rm
        team = _rm.effective_team(name, team)               # traspasos recientes que nflverse aun no refleja (p. ej. M. Harrison Jr. ARI -> HOU)
    except Exception:
        pass
    # Volumen de TITULAR: un QB que abre el juego se mide solo con partidos de titular (>=15 intentos); un RB con >=8 acarreos. Los cameos de relevo (0, 9, 10 intentos) hunden el promedio
    # (Huntley salia con 106 yardas de media contra una linea de 180.5 por mezclar relevos con aperturas). Si hay menos de 4 partidos asi, se deja la bitacora completa.
    g = starter_games(logs[logs.player_id == pid].sort_values(["season", "week"], ascending=False), role_hint, g)
    if team not in (home, away):
        return None, f"{name} no juega en este partido segun su ultimo equipo ({team})"
    role = role_hint
    if role_hint == "WR":
        pos_ok = pos in ("WR", "TE")
        if not pos_ok:
            return None, f"{name} es {pos}: recepciones/yardas de recepcion de {pos} no estan modeladas"
        tm = logs[(logs.team == team) & (logs.position == "WR") & (logs.season == logs.season.max())].sort_values(["season", "week"], ascending=False)
        recent = tm.groupby("player_id").targets.apply(lambda s: s.head(6).sum()).sort_values(ascending=False)
        order = list(recent.index)
        role = "WR1" if (pid in order[:1]) else "WR2"
        if pos == "TE":
            role = "WR2"
    elif role_hint == "QB" and pos != "QB":
        return None, f"{name} no es QB"
    elif role_hint == "RB" and pos not in ("RB", "FB"):
        return None, f"{name} es {pos}: yardas por acarreo solo modeladas para RB"
    vals = g[stat_col].fillna(0).astype(float).tolist()
    le = float(g.exp_own.dropna().mean()) if g.exp_own.notna().any() else 0.0
    lo = float(g.total_line.dropna().mean()) if g.total_line.notna().any() else 45.0
    return {"name": name, "team": team, "role": role, "stat": "rec" if stat_col == "receptions" else "car" if stat_col == "carries" else "val", "log": vals, "log_exp": (le, lo), "pos": pos, "n_log": len(vals), "pid": pid}, None


def analyze(text: str, n_sim: int = 12000, live: dict | None = None, market: dict | None = None, injuries: list | None = None) -> dict:
    """market = {"home_spread": -3.0, "total": 44.5} (sportsbook sign: negative = home favoured) re-centres the simulated script on the market number.
    injuries = [{"team", "player", "status"}] (nfl_sim_service.espn_context(h, a)["injuries"]) scales teammates' yardage when key WR/TE/RB are Out or Doubtful."""
    P = parse_sgp(text)
    if P is None or not P["teams"]:
        return {"status": "NO_SGP"}
    home, away = ns.team_code(P["teams"][0]), ns.team_code(P["teams"][1])
    if not (home and away):
        return {"status": "EQUIPOS_NO_NFL", "teams": P["teams"]}
    sim = ns.simulate_matchup(home, away, n=n_sim, return_arrays=True, start=(live or {}).get("start"))
    if sim.get("status") != "OK":
        return {"status": "SIM_ERROR", "detalle": sim}
    M, T = np.asarray(sim["_arrays"][0], float), np.asarray(sim["_arrays"][1], float)
    if market:
        M, T = anchor_to_market(M, T, float(market["home_spread"]), float(market["total"]), float(market.get("q_cover", 0.5)), float(market.get("q_over", 0.5)))
    if live and live.get("margin_dist"):
        M = anchor_live_margin(M, *live["margin_dist"], sample=live.get("margin_sample"))
    logs = pd.read_parquet(LOGS)
    players, notes, masks, rows = [], [], {}, []
    pmap = {}

    def get_player(name, stat):
        key = f"{name}|{stat[0]}"
        if key not in pmap:
            pl, err = build_player(name, "rushing_yards" if stat[0] == "rush_rec" else stat[0], stat[1], home, away, logs)
            if err:
                return None, err
            if stat[0] == "rush_rec":                                                  # carrera + recepcion: la bitacora suma las dos cargas de trabajo del mismo partido
                g = logs[logs.player_id == pl["pid"]].sort_values(["season", "week"], ascending=False).head(17)
                pl["log"] = (g.rushing_yards.fillna(0) + g.receiving_yards.fillna(0)).astype(float).tolist(); pl["n_log"] = len(pl["log"])
            pl["name"] = key; pl["_label"] = name; pl["_k"] = []
            pmap[key] = pl; players.append(pl)
        return pmap[key], None

    for k, lg in enumerate(P["legs"]):
        if lg["kind"] != "prop":
            continue
        mk = lg["market"].lower()
        stat = next((v for key, v in STAT_MAP if key in mk), None)
        if not stat:
            notes.append(f"'{lg['market']}' ({lg['player']}): mercado no modelado (se excluye de la conjunta)"); lg["_skip"] = True; continue
        if stat[0] == "long":
            if live:
                notes.append(f"'{lg['market']}' ({lg['player']}): recepcion mas larga no se ajusta en vivo (se excluye)"); lg["_skip"] = True; continue
            yp, err = get_player(lg["player"], ("receiving_yards", "WR", "val"))         # la larga depende de las yardas simuladas del mismo jugador
            if err:
                notes.append(err); lg["_skip"] = True; continue
            L = int(np.floor(lg["line"])) + 1                                           # "Sobre 22.5" = larga >= 23
            key = f"{lg['player']}|long{L}"
            if key not in pmap:
                lp = {"name": key, "_label": lg["player"], "team": yp["team"], "role": yp["role"], "stat": "long", "yds_key": yp["name"], "L": L, "pid": yp.get("pid"), "log": [], "log_exp": (0, 0), "n_log": yp["n_log"], "pos": yp["pos"], "_k": []}
                pmap[key] = lp; players.append(lp)
            pmap[key]["_k"].append(k); lg["_key"] = key
            continue
        if stat[0] == "anytime_td" and build_player(lg["player"], "receiving_yards", "WR", home, away, logs)[0] is not None:     # WR/TE: TD de recepcion (nfl_wrte_props)
            yp, err = get_player(lg["player"], ("receiving_yards", "WR", "val"))
            key = f"{lg['player']}|td"
            if key not in pmap:
                td = {"name": key, "_label": lg["player"], "team": yp["team"], "role": yp["role"], "stat": "wrte_td", "yds_key": yp["name"], "log": [], "log_exp": (0, 0), "n_log": yp["n_log"], "pos": yp["pos"], "_k": []}
                pmap[key] = td; players.append(td)
            pmap[key]["_k"].append(k); lg["_key"] = key
            continue
        if stat[0] == "anytime_td":
            carr, err = get_player(lg["player"], ("carries", "RB", "car"))            # el TD depende de los acarreos simulados del mismo jugador
            if err:
                notes.append(err); lg["_skip"] = True; continue
            key = f"{lg['player']}|td"
            if key not in pmap:
                td = {"name": key, "_label": lg["player"], "team": carr["team"], "role": "RB", "stat": "td", "car_key": carr["name"], "log": [], "log_exp": (0, 0), "n_log": carr["n_log"], "pos": "RB", "_k": []}
                pmap[key] = td; players.append(td)
            pmap[key]["_k"].append(k); lg["_key"] = key
            continue
        pl, err = get_player(lg["player"], stat)
        if err:
            notes.append(err); lg["_skip"] = True; continue
        pl["_k"].append(k); lg["_key"] = pl["name"]
    r = S.simulate(players, script=(M, T), seed=5, home_team=home) if players else {"margin": M, "total": T, "stats": {}}
    mg, tt, st = r["margin"], r["total"], r["stats"]
    absent, direct = {}, {}
    if not live:
        st = calibrate_stats(st, pmap)
        if injuries:
            st, absent = apply_absence(st, pmap, injuries, logs)
        st, direct = anchor_marginals(st, pmap, P["legs"], float(M.mean()), float(T.mean()), home, logs, absent)
        st, direct_td = anchor_td(st, pmap, float(M.mean()), float(T.mean()), home, _wrte_games(), _rb_games(), logs)
        direct = {**direct, **direct_td}
    if live:                                                   # EN VIVO: final = lo que ya llevan + lo que falta (escala la media por la fraccion restante y la dispersion por su raiz)
        f0 = float(live["f_rem"]); now = live.get("now", {}); rng_l = np.random.default_rng(3)
        # TIEMPO EXTRA: con P(OT) del simulador (desde este estado) cada partido simulado suma f_ot de juego extra a lo que falta (OT promedio ~9% del volumen de un partido); las piernas de jugador pueden reabrirse
        ot_flag = rng_l.random(len(mg)) < float(sim.get("ot_rate") or 0.0)
        f = f0 + float(live.get("f_ot", 0.09)) * ot_flag
        for key, x in list(st.items()):
            pl = pmap.get(key)
            if pl is None:
                continue
            nm = pl["_label"]
            if pl["stat"] in ("td", "wrte_td"):
                done = float(now.get(nm, {}).get("tds", 0))
                p_full = float(x.mean())                         # P(TD en el juego completo) segun guion vivo
                if done >= 1:
                    st[key] = np.ones_like(x)
                else:
                    # tasa restante (hazard): 1-(1-p)^f ; ademas, si su equipo tiene la bola en zona roja AHORA, se suma la probabilidad de esa serie (supuesto de tasas de la liga)
                    p_rem = 1 - (1 - p_full) ** (f * td_time_factor(f0))      # reloj efectivo: los TD se concentran al final (pbp 2022-26)
                    sit = live.get("sit") or {}
                    if sit.get("team") == pl["team"] and sit.get("yl") is not None and sit["yl"] <= 10:
                        p_drive = {1: .80, 2: .62, 3: .48, 4: .36}.get(int(sit.get("down") or 1), .6) if sit["yl"] <= 4 else .5
                        share = float(live.get("rb_share", {}).get(nm, 0.5))
                        p_rem = 1 - (1 - p_rem) * (1 - p_drive * share)
                    st[key] = (rng_l.random(len(x)) < p_rem).astype(float)
            else:
                col = {"val": None}.get(pl["stat"])
                stat_name = key.split("|")[1]
                cur = float(now.get(nm, {}).get(stat_name, 0.0))
                mu = float(x.mean())
                m_pass = 1.0
                sc = (live.get("start") or {}).get("score")
                if sc and stat_name in ("passing_yards", "receiving_yards"):      # ritmo por marcador: el que va ganando pasa menos (ver pass_script_mult)
                    m_pass = pass_script_mult((sc[0] - sc[1]) if pl["team"] == home else (sc[1] - sc[0]), f0)
                rem = np.maximum(f * mu * m_pass + np.sqrt(f) * (x - mu), 0.0)
                pred = _live_pred(pl, stat_name, live, home, logs)
                if pred is not None and os.environ.get("NFL_LIVE_PROPS", "1") != "0":     # calibrado con play by play (ver live_remaining); el simulador solo ordena las filas
                    lead = None if not sc else float((sc[0] - sc[1]) if pl["team"] == home else (sc[1] - sc[0]))
                    rem = live_remaining(rem, f0, pred, cur, _LIVE_STAT[stat_name], lead=lead)
                elif "yards" in stat_name:                      # las yardas netas pueden BAJAR (carreras con perdida, sacks): ~2% de que lo que falta sea negativo (1 a 6 yardas)
                    neg = rng_l.random(len(x)) < 0.02
                    rem = np.where(neg, -rng_l.uniform(1, 6, len(x)), rem)
                st[key] = cur + rem
    legs_mask, labels = [], []
    for k, lg in enumerate(P["legs"]):
        if lg["kind"] == "spread":
            tc = ns.team_code(lg["team"]); mine = mg if tc == home else -mg
            m = mine + lg["line"] > 0; lab = f"{tc} {lg['line']:+g}"
        elif lg["kind"] == "ml":
            tc = ns.team_code(lg["team"]); mine = mg if tc == home else -mg
            m = mine > 0; lab = f"{tc} gana (incl. tiempo extra)"
        elif lg["kind"] == "total":
            m = tt > lg["line"] if lg["side"] == "over" else tt < lg["line"]; lab = f"{'Sobre' if lg['side']=='over' else 'Bajo'} {lg['line']:g} total"
        else:
            if lg.get("_skip") or "_key" not in lg:
                continue
            x = st[lg["_key"]]; pl = pmap[lg["_key"]]
            if pl["stat"] in ("td", "wrte_td"):
                m = (x >= 1) if lg["side"] == "over" else (x < 1); lab = f"{pl['_label']} anota TD"
            elif pl["stat"] == "long":
                m = (x >= 1) if lg["side"] == "over" else (x < 1); lab = f"{pl['_label']} recepcion mas larga {'>=' if lg['side']=='over' else '<'}{pl['L']}"
            else:
                m = x > lg["line"] if lg["side"] == "over" else x < lg["line"]; lab = f"{pl['_label']} {'>' if lg['side']=='over' else '<'}{lg['line']:g} ({lg['market']})"
        legs_mask.append(m); labels.append(lab)
        rows.append({"leg": lab, "p": round(float(m.mean()), 4), "cuota_justa": round(1 / max(float(m.mean()), 1e-9), 2)})
    if not legs_mask:
        return {"status": "SIN_PIERNAS_MODELABLES", "avisos": notes}
    joint = np.logical_and.reduce(legs_mask); naive = float(np.prod([m.mean() for m in legs_mask]))
    odds = P["odds"] or (P["payout"] / P["stake"] if P["payout"] and P["stake"] else None)
    out = {"status": "OK", "partido": f"{away} @ {home}", "n_sim": int(len(mg)), "piernas": rows, "P_conjunta": round(float(joint.mean()), 4), "P_producto_ingenuo": round(naive, 4),
           "cuota_justa_conjunta": round(1 / max(float(joint.mean()), 1e-9), 1), "cuota_ticket": odds, "stake": P["stake"], "estado_real": P["estado"], "avisos": notes,
           "jugadores": [{"nombre": p["_label"] + ("|" + p["stat"]), "rol": p["role"], "juegos_en_bitacora": p["n_log"], "media_sim": round(float(st[p['name']].mean()), 1), "p10_p90": [round(float(np.percentile(st[p['name']], 10)), 1), round(float(np.percentile(st[p['name']], 90)), 1)]} for p in players],
           "sim": {"margen_local_medio": round(float(M.mean()), 2), "total_medio": round(float(T.mean()), 1), "p_local_gana": round(float((M > 0).mean()), 3)}}
    if absent:
        out["ajuste_por_ausencias"] = {pmap[k]["_label"]: v for k, v in absent.items()}
    if direct:
        out["p_directo_por_jugador"] = direct
    if market:
        out["mercado"] = {"home_spread": float(market["home_spread"]), "total": float(market["total"])}
    declared = P.get("declared_legs") or len(P["legs"])
    completo = len(legs_mask) == declared and not notes
    out["completo"] = completo
    if odds and completo:
        out["EV_por_$1"] = round(float(joint.mean()) * odds - 1, 3)
    elif odds:
        out["EV_por_$1"] = None
        out["aviso_EV"] = f"EV NO calculado: el ticket tiene {declared} piernas y solo {len(legs_mask)} se modelan; comparar una probabilidad parcial con la cuota completa da un EV falso."
    # quitar una pierna / mejores sub-combinaciones / condicionales
    names = labels
    drop = {}
    for i, nm in enumerate(names):
        rest = [m for j, m in enumerate(legs_mask) if j != i]
        if rest: drop[nm] = round(float(np.logical_and.reduce(rest).mean()), 4)
    out["sin_esta_pierna_P_de_las_demas"] = drop
    best = {}
    for k in (2, 3):
        if len(names) >= k:
            L = sorted(((float(np.logical_and.reduce([legs_mask[i] for i in c]).mean()), [names[i] for i in c]) for c in itertools.combinations(range(len(names)), k)), reverse=True)[:3]
            best[f"mejores_{k}_piernas"] = [{"P": round(p, 4), "cuota_justa": round(1 / max(p, 1e-9), 2), "piernas": c} for p, c in L]
    out.update(best)
    if len(names) > 1:
        corr = np.corrcoef(np.array(legs_mask, dtype=float))
        out["correlacion_entre_piernas"] = {names[i]: {names[j]: round(float(corr[i, j]), 2) for j in range(len(names)) if j != i} for i in range(len(names))}
    return out
