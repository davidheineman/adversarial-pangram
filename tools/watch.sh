#!/usr/bin/env bash
# Rebuilds site/index.html whenever paper/ or the site templates change. Pass --pdf to also rebuild the PDF.
set -euo pipefail
cd "$(dirname "$0")/.."

build() {
  python3 tools/tex2html.py || true
  if [[ "${1:-}" == "--pdf" ]]; then
    (cd paper && latexmk -pdf -interaction=nonstopmode -silent main.tex >/dev/null 2>&1 \
      && echo "watch: rebuilt paper/main.pdf" || echo "watch: PDF build failed, see paper/main.log")
  fi
}

build "${1:-}"
echo "watch: watching paper/ (Ctrl-C to stop)"
fswatch -o -l 0.3 -e '\.(aux|log|out|pdf|bbl|blg|fls|fdb_latexmk|synctex\.gz|toc|lof)$' paper tools/template.html \
  | while read -r _; do build "${1:-}"; done
