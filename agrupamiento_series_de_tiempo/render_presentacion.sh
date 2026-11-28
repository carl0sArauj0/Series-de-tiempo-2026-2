#!/usr/bin/env bash
# Renderiza la presentación y incrusta KaTeX para que el HTML sea autocontenido.
set -euo pipefail
cd "$(dirname "$0")"

quarto render presentacion_clustering_series.qmd
python3 inline_katex.py presentacion_clustering_series.html

echo "Listo: presentacion_clustering_series.html"
