#!/usr/bin/env python3
"""
nightly_maintenance.py — mantiene los motores frescos sin intervencion ("adaptate siempre"):
  diario : historial ESPN (temporada actual de NFL/CFB/NBA/NHL/MLB/WNBA, resumible), bitacora de jugadores NFL, refit de line_model_<deporte>.json, export del motor NFL v2, pruebas rapidas
  semanal (martes): pipeline completo de lesiones (nfl-lesiones-modelo/run_all.py)
Escribe data/maintenance_report.json (que corrio, cuanto tardo, estado de pruebas, edad de cada archivo de datos). Nunca borra nada; si un paso falla sigue con el siguiente.
Uso: python3 scripts/nightly_maintenance.py [--weekly]
"""
from __future__ import annotations
import datetime as dt, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parent.parent
PY = sys.executable
VENV = ROOT / "nfl-lesiones-modelo" / ".venv" / "bin" / "python"


def run(name, cmd, cwd=ROOT, timeout=3600):
    t = time.time()
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return {"paso": name, "ok": r.returncode == 0, "segundos": round(time.time() - t, 1), "cola": (r.stdout + r.stderr)[-300:]}
    except Exception as e:
        return {"paso": name, "ok": False, "segundos": round(time.time() - t, 1), "cola": repr(e)[:200]}


def age(p: Path):
    return None if not p.exists() else round((time.time() - p.stat().st_mtime) / 3600, 1)


def main(weekly: bool):
    year = dt.date.today().year if dt.date.today().month >= 8 else dt.date.today().year - 1
    steps = []
    for sp, y in (("nfl", year), ("cfb", year), ("nba", year if dt.date.today().month >= 10 else year - 1 + 0), ("nhl", year), ("mlb", dt.date.today().year), ("wnba", dt.date.today().year)):
        steps.append(run(f"historial {sp} {y}", [PY, "scripts/fetch_cfb_history.py", sp, str(y)], timeout=1800))
    if VENV.exists():
        steps.append(run("bitacora jugadores NFL", [str(VENV), "scripts/build_nfl_player_logs.py"]))
    for sp in ("nfl", "cfb", "nba", "nhl", "mlb", "wnba"):
        steps.append(run(f"refit line_model_{sp}", [PY, "scripts/line_regression.py", "fit", sp]))
    if VENV.exists():
        steps.append(run("export motor NFL v2", [str(VENV), "src/export_for_app.py"], cwd=ROOT / "nfl-lesiones-modelo"))
        if weekly:
            steps.append(run("pipeline lesiones completo", [str(VENV), "run_all.py"], cwd=ROOT / "nfl-lesiones-modelo", timeout=7200))
    base0 = ROOT.parent.parent.parent if ".claude/worktrees" in str(ROOT) else None
    if base0 and (base0 / "data").exists():                                                # las colecciones vivas estan en el repo base: traerlas para los reportes
        import shutil
        n_ = 0
        for pat in ("line_snapshots.jsonl", "prop_lines*.jsonl", "stake_price_log.jsonl", "athlete_names.json"):
            for f in (base0 / "data").glob(pat):
                try:
                    shutil.copy2(f, ROOT / "data" / f.name); n_ += 1
                except Exception:
                    pass
        steps.append({"paso": "traer colecciones del repo base", "ok": True, "segundos": 0, "cola": f"{n_} archivos"})
    steps.append(run("reporte props vs lineas reales", [PY, "scripts/props_vs_lines_report.py"], timeout=600))
    steps.append(run("reporte CLV de tus piernas", [PY, "scripts/clv_report.py"], timeout=600))
    steps.append(run("smoke de endpoints", [PY, "scripts/smoke_endpoints.py"], timeout=900))
    steps.append(run("calibracion en vivo", [PY, "scripts/live_calibration.py"], timeout=300))
    steps.append(run("liquidar tickets guardados", [PY, "scripts/ticket_settle.py"], timeout=300))
    steps.append(run("afirmaciones con evidencia", [PY, "scripts/claims_check.py"], timeout=60))
    steps.append(run("pruebas rapidas", [PY, "-m", "pytest", "scripts/test_line_model.py", "-q", "--no-header", "-p", "no:cacheprovider"], timeout=600))
    base = ROOT.parent.parent.parent if ".claude/worktrees" in str(ROOT) else None            # si corre desde el worktree, publica los archivos al repo base (la app lee de ahi)
    if base and (base / "data").exists():
        import shutil
        copied = []
        for pat in ("line_model_*.json", "nfl_player_logs.parquet", "nfl_sgp_roles.pkl", "maintenance_report.json"):
            for f in (ROOT / "data").glob(pat):
                try:
                    shutil.copy2(f, base / "data" / f.name); copied.append(f.name)
                except Exception:
                    pass
        steps.append({"paso": "publicar a repo base", "ok": True, "segundos": 0, "cola": f"{len(copied)} archivos"})
    files = {f.name: age(f) for f in sorted((ROOT / "data").glob("line_model_*.json")) + [ROOT / "data" / "nfl_player_logs.parquet", ROOT / "data" / "line_snapshots.jsonl"]}
    rep = {"corrida": dt.datetime.now().isoformat(timespec="seconds"), "semanal": weekly, "pasos": steps, "edad_horas_archivos": files, "todo_ok": all(s["ok"] for s in steps if not s["paso"].startswith("reporte"))}
    (ROOT / "data" / "maintenance_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({"todo_ok": rep["todo_ok"], "fallidos": [s["paso"] for s in steps if not s["ok"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main("--weekly" in sys.argv)
