#!/usr/bin/env python3
"""tipster_track.py: seguimiento hacia adelante de las picks de un tipster (sin sesgo de seleccion).

Registra cada pick ANTES del partido (jugador, mercado, lado, linea, cuota, P del simulador), la califica con el dato real y reporta
aciertos, ROI plano de 1 unidad y aciertos esperados por el simulador. Las picks que el tipster omite de su story entran con --omitted.
Las picks cargadas despues del hecho (--retro) se reportan aparte: no cuentan para la decision.

  python3 scripts/tipster_track.py add --player "A. St. Brown" --stat recY --side over --line 80 --odds 1.9 --p-sim 0.44 --date 2026-12-20 [--omitted] [--retro]   (--american -155 en lugar de --odds para cuota americana)
  python3 scripts/tipster_track.py grade ID ACTUAL
  python3 scripts/tipster_track.py autograde YYYYMMDD     (box scores de ESPN de juegos terminados; lo que no resuelve con certeza queda pendiente)
  python3 scripts/tipster_track.py report

Datos: data/weiss_picks_history.jsonl (ignorado por git: `data/*_history.jsonl`). No subir al repo publico."""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "data" / "weiss_picks_history.jsonl"
TARGET_PROSPECTIVE = 30          # picks prospectivas antes de sacar una conclusion
Z95 = 1.96


def load(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def save_all(path: Path, picks: list[dict]) -> None:
    Path(path).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in picks))


def append(path: Path, pick: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(pick, ensure_ascii=False) + "\n")


def grade(pick: dict, actual: float) -> dict:
    """copia de la pick con el dato real y el resultado (win / loss / push); no muta la original"""
    if actual == pick["line"]:
        res = "push"
    elif (actual > pick["line"]) == (pick["side"] == "over"):
        res = "win"
    else:
        res = "loss"
    return {**pick, "actual": actual, "result": res}


def wilson(wins: int, n: int) -> tuple[float, float]:
    """intervalo de Wilson 95% para una proporcion"""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / d
    return max(0.0, c - h), min(1.0, c + h)


_SUFFIX = {"jr", "sr", "ii", "iii", "iv"}
_STATS = {"passY": ("passY",), "rushY": ("rushY",), "recY": ("recY",), "rush+recY": ("rushY", "recY"), "atd": ("td",)}


def _name_parts(name: str) -> tuple[str, str]:
    """'A. St. Brown' / 'Amon-Ra St. Brown' -> (primer nombre o inicial, apellido) en minusculas, sin puntos ni sufijos"""
    toks = [t for t in re.sub(r"\.", "", name.lower()).split() if t not in _SUFFIX]
    return (toks[0], " ".join(toks[1:])) if len(toks) > 1 else ("", " ".join(toks))


def actual_for(pick: dict, full: dict) -> float | None:
    """dato real de la pick desde el box score de ESPN {(equipo, nombre completo): {passY, rushY, recY, td}}; None si el mercado no esta
    soportado, el jugador no aparece o hay mas de un candidato (nunca se adivina)"""
    keys = _STATS.get(pick["stat"])
    if not keys:
        return None
    first, last = _name_parts(pick["player"])
    teams = set(re.findall(r"[A-Za-z]+", pick.get("game") or "")) if pick.get("game") else set()
    hits = [v for (tm, nm), v in full.items()
            if _name_parts(nm)[1] == last and _name_parts(nm)[0].startswith(first) and (not teams or tm in teams)]
    if len(hits) != 1:
        return None
    return float(sum(hits[0][k] for k in keys))


def autograde(picks: list[dict], full: dict) -> tuple[list[dict], list[int]]:
    """califica solo las pendientes que se resuelven con certeza; devuelve (lista nueva, ids calificados)"""
    out, done = [], []
    for p in picks:
        a = None if p.get("result") else actual_for(p, full)
        if a is None:
            out.append(p)
        else:
            out.append(grade(p, a))
            done.append(p["id"])
    return out, done


def _stats(picks: list[dict]) -> dict:
    done = [p for p in picks if p.get("result")]
    decided = [p for p in done if p["result"] in ("win", "loss")]
    wins = sum(p["result"] == "win" for p in decided)
    priced = [p for p in decided if p.get("odds")]
    units = sum((p["odds"] - 1) if p["result"] == "win" else -1.0 for p in priced)
    sim = [p for p in decided if p.get("p_sim") is not None]
    return {
        "n": len(done), "pending": len(picks) - len(done), "wins": wins, "losses": len(decided) - wins,
        "pushes": len(done) - len(decided), "omitted": sum(not p.get("posted", True) for p in done),
        "roi": units / len(priced) if priced else None, "n_roi": len(priced),
        "expected_wins": sum(p["p_sim"] for p in sim), "n_sim": len(sim),
    }


def summary(picks: list[dict]) -> dict:
    pro = [p for p in picks if p.get("prospective", True)]
    return {"prospective": _stats(pro), "retro": _stats([p for p in picks if not p.get("prospective", True)])}


def _fmt(label: str, s: dict) -> str:
    dec = s["wins"] + s["losses"]
    lo, hi = wilson(s["wins"], dec)
    rate = f"{s['wins'] / dec:.0%} (IC95 {lo:.0%} a {hi:.0%})" if dec else "sin picks calificadas"
    roi = f"{s['roi']:+.1%} sobre {s['n_roi']} con cuota" if s["roi"] is not None else "sin cuotas"
    exp = f"{s['expected_wins']:.1f} de {s['n_sim']}" if s["n_sim"] else "sin P del simulador"
    return (f"{label}: {s['wins']} ganadas, {s['losses']} perdidas, {s['pushes']} push, {s['pending']} pendientes, {s['omitted']} omitidas por el tipster\n"
            f"  acierto {rate}\n  ROI plano {roi}\n  aciertos esperados por el simulador: {exp}")


def report(picks: list[dict]) -> str:
    s = summary(picks)
    dec = s["prospective"]["wins"] + s["prospective"]["losses"]
    out = [_fmt("PROSPECTIVAS (cuentan)", s["prospective"]), _fmt("RETRO (no cuentan, cargadas despues del hecho)", s["retro"]),
           f"avance: {dec} de {TARGET_PROSPECTIVE} picks prospectivas calificadas"]
    if dec < TARGET_PROSPECTIVE:
        out.append("todavia es muy poco para concluir nada")
    return "\n".join(out)


def american_to_decimal(price: float) -> float:
    """Cuota americana (+380, -155) a decimal. |precio| < 100 no existe en el formato americano."""
    if abs(price) < 100:
        raise ValueError(f"cuota americana invalida: {price}")
    return round(1 + price / 100, 4) if price > 0 else round(1 + 100 / -price, 4)


def _add(a: argparse.Namespace) -> None:
    if a.american is not None:
        a.odds = american_to_decimal(a.american)
    picks = load(a.file)
    pick = {"id": max((p["id"] for p in picks), default=0) + 1, "tipster": a.tipster, "date": a.date, "game": a.game, "player": a.player,
            "stat": a.stat, "side": a.side, "line": a.line, "odds": a.odds, "p_sim": a.p_sim, "posted": not a.omitted,
            "prospective": not a.retro, "actual": None, "result": None}
    append(a.file, pick)
    print(f"pick {pick['id']} guardada")


def _grade(a: argparse.Namespace) -> None:
    picks = load(a.file)
    if not any(p["id"] == a.id for p in picks):
        sys.exit(f"no existe la pick {a.id}")
    save_all(a.file, [grade(p, a.actual) if p["id"] == a.id else p for p in picks])
    print(f"pick {a.id} calificada")


def _autograde(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import prop_ledger                      # reutiliza el lector de box scores de ESPN (juegos terminados)
    full, _ = prop_ledger.espn_box(a.date)
    picks, done = autograde(load(a.file), full)
    save_all(a.file, picks)
    pending = [p["id"] for p in picks if not p.get("result")]
    print(f"calificadas: {done or 'ninguna'}; siguen pendientes (a mano con grade): {pending or 'ninguna'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, default=DEFAULT_FILE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--tipster", default="Weiss")
    add.add_argument("--date", required=True)
    add.add_argument("--game", default="")
    add.add_argument("--player", required=True)
    add.add_argument("--stat", required=True)
    add.add_argument("--side", choices=["over", "under"], required=True)
    add.add_argument("--line", type=float, required=True)
    add.add_argument("--odds", type=float, default=None, help="cuota decimal")
    add.add_argument("--american", type=float, default=None, help="cuota americana (+380, -155); se convierte a decimal")
    add.add_argument("--p-sim", dest="p_sim", type=float, default=None)
    add.add_argument("--omitted", action="store_true", help="el tipster NO la publico en su story")
    add.add_argument("--retro", action="store_true", help="cargada despues del partido")
    add.set_defaults(fn=_add)
    g = sub.add_parser("grade")
    g.add_argument("id", type=int)
    g.add_argument("actual", type=float)
    g.set_defaults(fn=_grade)
    ag = sub.add_parser("autograde")
    ag.add_argument("date", help="YYYYMMDD en hora del Este de EE.UU. (la fecha que usa ESPN)")
    ag.set_defaults(fn=_autograde)
    r = sub.add_parser("report")
    r.set_defaults(fn=lambda a: print(report(load(a.file))))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
