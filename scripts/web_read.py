#!/usr/bin/env python3
"""web_read.py: lector web/RSS gratis (idea de Agent-Reach, sin instalar su paquete ni CLIs de terceros).
  python3 scripts/web_read.py rss <url-feed> [n]     titulos + fecha de un RSS/Atom
  python3 scripts/web_read.py page <url>             pagina publica como texto via Jina Reader (r.jina.ai recibe la URL; solo paginas publicas)
Datos de noticias = contexto, nunca mueven probabilidades."""
import re, sys, urllib.request, xml.etree.ElementTree as ET

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def _get(u, t=30):
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": UA}), timeout=t).read()


def rss(url, n=10):
    root = ET.fromstring(_get(url))
    items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
    out = []
    for it in items[:n]:
        g = lambda tag: (it.findtext(tag) or it.findtext("{http://www.w3.org/2005/Atom}" + tag) or "").strip()
        out.append({"titulo": g("title"), "fecha": g("pubDate") or g("updated"), "link": g("link")})
    return out


def page(url, max_chars=6000):
    if not re.match(r"^https?://", url):
        raise ValueError("solo http(s)")
    return _get("https://r.jina.ai/" + url, 45).decode("utf-8", "ignore")[:max_chars]


if __name__ == "__main__":
    if sys.argv[1] == "rss":
        for r in rss(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10):
            print(f"{r['fecha'][:22]:22} {r['titulo']}")
    else:
        print(page(sys.argv[2]))
