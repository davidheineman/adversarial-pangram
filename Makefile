# Site source lives in Overleaf: `make pull` (Overleaf -> paper/ -> docs/index.html), `make push` (paper/ -> Overleaf).
# Set OVERLEAF_PROJECT (project ID) and OVERLEAF_TOKEN (git token) in the environment.

.PHONY: site pdf figures watch clean pull push

site:
	python3 tools/tex2html.py

# Overleaf -> paper/ -> docs/index.html
pull:
	tools/sync_paper.sh pull
	python3 tools/tex2html.py

# paper/ -> Overleaf
push:
	tools/sync_paper.sh push

pdf:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

# Refresh the PDF's figure screenshots (paper/figures/) from docs/index.html.
figures: site
	uv run --no-project --with playwright python tools/screenshot_figures.py

watch:
	tools/watch.sh

clean:
	cd paper && latexmk -C main.tex && rm -f main.bbl main.bcf main.run.xml
