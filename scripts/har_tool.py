#!/usr/bin/env python3
"""har_tool.py: procesa un HAR exportado desde Safari/Chrome SIN guardar secretos.
  python3 scripts/har_tool.py limpiar  archivo.har            -> data/har/<nombre>.clean.json (quita cookies, Authorization, tokens, x-access-token, set-cookie, query tokens; deja URL, metodo, estado y cuerpo JSON)
  python3 scripts/har_tool.py resumen  archivo.har            -> lista endpoints con cuerpo JSON (tamano) para ubicar donde viven las cuotas
Nunca imprime ni guarda valores de cabeceras sensibles. Los cuerpos de respuesta se conservan solo si son JSON."""
import base64, json, re, sys
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl, urlencode
OUT = Path(__file__).resolve().parent.parent / "data" / "har"
SENS = re.compile(r"(token|auth|cookie|session|secret|key|password|jwt|bearer|signature|csrf)", re.I)


def entries(path):
    return json.loads(Path(path).read_text())["log"]["entries"]


def clean_url(u):
    s = urlsplit(u); q = [(k, "REDACTED" if SENS.search(k) else v) for k, v in parse_qsl(s.query)]
    return f"{s.scheme}://{s.netloc}{s.path}" + (("?" + urlencode(q)) if q else "")


def body(e):
    c = e["response"].get("content", {}); t = c.get("text")
    if not t: return None
    if c.get("encoding") == "base64":
        try: t = base64.b64decode(t).decode("utf-8", "ignore")
        except Exception: return None
    try: return json.loads(t)
    except Exception: return None


def redact(o):
    if isinstance(o, dict): return {k: ("REDACTED" if SENS.search(k) and isinstance(v, str) else redact(v)) for k, v in o.items()}
    if isinstance(o, list): return [redact(x) for x in o]
    return o


def limpiar(path):
    OUT.mkdir(parents=True, exist_ok=True); res = []
    for e in entries(path):
        b = body(e)
        if b is None: continue
        req = e["request"]; pd_ = req.get("postData", {}).get("text")
        try: pd_ = redact(json.loads(pd_)) if pd_ else None
        except Exception: pd_ = None        # cuerpos no JSON del request se descartan (pueden traer credenciales)
        res.append({"method": req["method"], "url": clean_url(req["url"]), "status": e["response"]["status"], "request_json": pd_, "response": redact(b)})
    out = OUT / (Path(path).stem + ".clean.json"); out.write_text(json.dumps(res)); print(f"{len(res)} respuestas JSON -> {out} ({out.stat().st_size//1024} KB)")


def resumen(path):
    rows = []
    for e in entries(path):
        b = body(e)
        if b is None: continue
        rows.append((len(json.dumps(b)), e["request"]["method"], clean_url(e["request"]["url"])[:140]))
    for n, m, u in sorted(rows, reverse=True)[:40]: print(f"{n:>9}  {m:<5} {u}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("limpiar", "resumen"): sys.exit(__doc__)
    {"limpiar": limpiar, "resumen": resumen}[sys.argv[1]](sys.argv[2])
