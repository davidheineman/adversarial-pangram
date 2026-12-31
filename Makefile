# Site source lives in Overleaf: `make pull` (Overleaf -> paper/ -> docs/index.html), `make push` (paper/ -> Overleaf).
# Overleaf project: https://www.overleaf.com/project/6b36ad6c75e6ed117c31a51d (OVERLEAF_TOKEN in the environment skips the password prompt).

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
