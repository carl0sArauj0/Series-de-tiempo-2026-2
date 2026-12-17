#!/usr/bin/env bash
# Genera Guia_parte1_ML.pdf con las gráficas incrustadas.
set -euo pipefail
cd "$(dirname "$0")"

if command -v pandoc >/dev/null 2>&1; then
  PANDOC="pandoc"
elif [ -x "/opt/quarto/bin/tools/x86_64/pandoc" ]; then
  PANDOC="/opt/quarto/bin/tools/x86_64/pandoc"
else
  echo "No se encontró pandoc." >&2
  exit 1
fi

"$PANDOC" Guia_parte1_ML.md \
  -o Guia_parte1_ML.pdf \
  --pdf-engine=xelatex \
  -V mainfont="DejaVu Sans" \
  -V monofont="DejaVu Sans Mono" \
  -V geometry:margin=2cm \
  -V fontsize=10pt \
  -V colorlinks=true \
  -V lang=es \
  --toc --toc-depth=2
