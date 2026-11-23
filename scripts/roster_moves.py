#!/usr/bin/env python3
"""roster_moves.py: traspasos/altas que las bitacoras (nflverse) todavia no reflejan. data/roster_moves.json: [{"player","from","to","date","source"}].
effective_team(nombre, equipo_por_defecto) -> equipo vigente; moved_in(team) / moved_out(team) -> nombres. Se usa en build_player (props/SGP) y en la lista de jugadores clave de cada equipo,
para que un jugador traspasado no siga contando como del equipo anterior. SIEMPRE con fuente. El efecto de un fichaje en el SIMULADOR de equipo no esta modelado (solo cambia a quien se le arma prop)."""
import json, re
from pathlib import Path

_F = Path(__file__).resolve().parent.parent / "data" / "roster_moves.json"
_C = {}


def _n(s): return re.sub(r"[^a-z]", "", str(s).lower().replace(" jr.", "").replace(" sr.", "").replace(" iii", "").replace(" ii", ""))


def moves():
    if "m" not in _C:
        f = _F if _F.exists() else Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "roster_moves.json"
        _C["m"] = json.loads(f.read_text()) if f.exists() else []
    return _C["m"]


def effective_team(player: str, default: str) -> str:
    for m in moves():
        if _n(m["player"]) == _n(player): return m["to"]
    return default


def moved_in(team: str) -> list[str]: return [m["player"] for m in moves() if m["to"] == team]
def moved_out(team: str) -> list[str]: return [m["player"] for m in moves() if m["from"] == team]
