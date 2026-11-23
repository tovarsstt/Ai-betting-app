#!/usr/bin/env python3
"""claims_check.py: registro de afirmaciones con evidencia (idea tomada de Hindsight: 'observations' = creencias respaldadas por evidencia).
Cada afirmacion apunta a un JSON de resultados y una condicion. Estados: OK, ROTA (la condicion ya no se cumple), VIEJA (archivo mas viejo que max_age_days), FALTA.
Uso: python3 scripts/claims_check.py   (sale con codigo 1 si hay ROTA)."""
from __future__ import annotations
import json, operator, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}


def _get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def check(claims_path: Path | None = None) -> list[dict]:
    claims = json.load(open(claims_path or ROOT / "data" / "claims.json"))
    out = []
    for c in claims:
        f = ROOT / c["file"]
        r = {"id": c["id"], "claim": c["claim"], "evidence": c.get("evidence", "")}
        if not f.exists():
            r["estado"] = "FALTA"
        else:
            try:
                v = _get(json.load(open(f)), c["path"])
                ok = OPS[c["op"]](v, c["value"])
                age = (time.time() - f.stat().st_mtime) / 86400
                r.update(valor=v, edad_dias=round(age, 1))
                r["estado"] = "ROTA" if not ok else ("VIEJA" if age > c.get("max_age_days", 9999) else "OK")
            except (KeyError, TypeError):
                r["estado"] = "FALTA"
        out.append(r)
    return out


if __name__ == "__main__":
    res = check()
    for r in res:
        print(f"[{r['estado']:5}] {r['id']}: {r['claim']} (valor={r.get('valor')}, edad={r.get('edad_dias')}d)")
    sys.exit(1 if any(r["estado"] == "ROTA" for r in res) else 0)
