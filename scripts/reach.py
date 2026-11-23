#!/usr/bin/env python3
"""reach.py: envoltorio de Agent-Reach (instalado en ~/.agent-reach) para la app.
  search(q)   busqueda web semantica via Exa (mcporter). Solo se envia el texto de la consulta (equipos/jugadores), nunca datos tuyos.
  read(url)   pagina publica a texto (Jina Reader)
  yt(url)     info/subtitulos de YouTube via yt-dlp del venv
  rss(url)    titulos de un feed
Todo es CONTEXTO (noticias, lesiones): no mueve probabilidades. Falla en silencio devolviendo [] / ''."""
from __future__ import annotations
import json, os, re, subprocess, sys
from pathlib import Path

HOME = Path.home() / ".agent-reach"
ENV = {**os.environ, "PATH": f"{HOME/'npm'/'bin'}:{HOME/'venv'/'bin'}:{os.environ.get('PATH','')}"}


def search(q: str, n: int = 3, objective: str = "", timeout: int = 40) -> list[dict]:
    q = q.replace("'", " ").replace('"', " ")[:300]
    obj = (objective or "latest news, injury status, who is out").replace("'", " ").replace('"', " ")
    try:
        r = subprocess.run(["mcporter", "call", f"exa.web_search_exa(query: \"{q}\", numResults: {n}, objective: \"{obj}\")"],
                           capture_output=True, text=True, timeout=timeout, env=ENV)
    except Exception:
        return []
    out = []
    for blk in r.stdout.split("\n---\n"):
        g = lambda k: (re.search(rf"^{k}: (.*)$", blk, re.M) or [None, ""])[1].strip()
        if g("Title"):
            hl = blk.split("Highlights:", 1)[-1].strip() if "Highlights:" in blk else ""
            out.append({"titulo": g("Title"), "url": g("URL"), "fecha": g("Published"), "texto": hl[:900]})
    return out


def read(url: str, max_chars: int = 6000) -> str:
    sys.path.insert(0, str(Path(__file__).parent))
    import web_read
    try:
        return web_read.page(url, max_chars)
    except Exception:
        return ""


def yt(url: str) -> dict:
    try:
        r = subprocess.run(["yt-dlp", "--skip-download", "--dump-json", "--no-warnings", url], capture_output=True, text=True, timeout=60, env=ENV)
        d = json.loads(r.stdout)
        return {"titulo": d.get("title"), "canal": d.get("uploader"), "duracion": d.get("duration"), "descripcion": (d.get("description") or "")[:800]}
    except Exception:
        return {}


if __name__ == "__main__":
    for r in search(" ".join(sys.argv[1:]) or "NFL injuries today"):
        print(r["fecha"][:16], r["titulo"], "\n   ", r["texto"][:200].replace("\n", " "))
