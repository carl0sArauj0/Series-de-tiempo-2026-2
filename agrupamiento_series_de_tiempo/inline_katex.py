#!/usr/bin/env python3
"""
Incrusta KaTeX (JS + CSS + fuentes woff2) dentro de un HTML ya renderizado por
Quarto/Pandoc, para que la presentación sea 100 % autocontenida y funcione sin
conexión. Reemplaza el cargador CDN que inserta Pandoc cuando se usa
`html-math-method: katex`.

Uso:
    python3 inline_katex.py presentacion_clustering_series.html

Los recursos se descargan una sola vez en .katex_cache/ (jsdelivr).
"""
from __future__ import annotations

import base64
import re
import sys
import urllib.request
from pathlib import Path

VERSION = "0.16.11"
BASE = f"https://cdn.jsdelivr.net/npm/katex@{VERSION}/dist/"
CACHE = Path(".katex_cache")
FONT_DIR = CACHE / "fonts"


def descargar(url: str, destino: Path) -> bytes:
    if destino.exists() and destino.stat().st_size > 0:
        return destino.read_bytes()
    destino.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    destino.write_bytes(data)
    return data


def main(html_path: str) -> None:
    html_file = Path(html_path)
    html = html_file.read_text(encoding="utf-8")

    css = descargar(BASE + "katex.min.css", CACHE / "katex.min.css").decode("utf-8")
    js = descargar(BASE + "katex.min.js", CACHE / "katex.min.js").decode("utf-8")

    fuentes = sorted(set(re.findall(r"fonts/([^)\"']+?\.woff2)", css)))
    if not fuentes:
        raise SystemExit("No se encontraron fuentes woff2 en katex.min.css")

    b64_fuentes: dict[str, str] = {}
    for f in fuentes:
        data = descargar(BASE + "fonts/" + f, FONT_DIR / f)
        b64_fuentes[f] = base64.b64encode(data).decode("ascii")

    def reemplazar_src(m: re.Match) -> str:
        bloque = m.group(0)
        w2 = re.search(r"fonts/([^)\"']+?\.woff2)", bloque)
        if not w2:
            return bloque
        f = w2.group(1)
        return (
            'src:url(data:font/woff2;base64,'
            + b64_fuentes[f]
            + ') format("woff2")'
        )

    css = re.sub(r"src:[^;}]+", reemplazar_src, css)
    if "url(fonts/" in css:
        raise SystemExit("Quedaron referencias a fuentes externas en el CSS")

    # El JavaScript minificado no debe contener una etiqueta de cierre literal.
    js_seguro = js.replace("</script", "<\\/script")

    nuevo_bloque = (
        '<style id="katex-css">\n' + css + "\n</style>\n"
        '<script id="katex-js">\n' + js_seguro + "\n</script>\n"
        """<script id="katex-render">
document.addEventListener("DOMContentLoaded", function () {
  var mathElements = document.getElementsByClassName("math");
  for (var i = 0; i < mathElements.length; i++) {
    var el = mathElements[i];
    if (el.tagName !== "SPAN" || el.querySelector(".katex")) continue;
    var texText = el.firstChild;
    if (!texText || texText.nodeType !== 3) continue;
    try {
      katex.render(texText.data, el, {
        displayMode: el.classList.contains("display"),
        throwOnError: false,
        fleqn: false,
        strict: false
      });
    } catch (err) {
      console.error("KaTeX:", err);
    }
  }
  function reajustar() {
    if (window.Reveal && typeof window.Reveal.layout === "function") {
      window.Reveal.layout();
    }
  }
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(reajustar);
  } else {
    setTimeout(reajustar, 60);
  }
});
</script>"""
    )

    patron = re.compile(
        r"<script>\s*document\.addEventListener\(\"DOMContentLoaded\", function \(\) \{"
        r".*?katex\.min\.css.*?</script>",
        re.S,
    )
    html_nuevo, n = patron.subn(lambda _m: nuevo_bloque, html, count=1)
    if n != 1:
        raise SystemExit(f"No se encontró el cargador KaTeX de Pandoc (coincidencias: {n})")

    html_file.write_text(html_nuevo, encoding="utf-8")

    print(f"KaTeX {VERSION} incrustado en {html_file}")
    print(f"  fuentes woff2: {len(fuentes)}")
    print(f"  CSS: {len(css)/1024:.1f} KB · JS: {len(js)/1024:.1f} KB")
    print(f"  HTML final: {html_file.stat().st_size/1024/1024:.2f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python3 inline_katex.py <archivo.html>")
    main(sys.argv[1])
