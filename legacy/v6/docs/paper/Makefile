SHELL := /bin/bash
.PHONY: all figures analysis verify

all: figures verify
figures: figures/teaser.pdf figures/teaser_two.pdf figures/method.pdf
figures/%.pdf: figures/src/%.tex figures/src/ocd_style.tex
	cd ../.. && source scripts/env.sh && cd docs/paper/figures/src && tectonic -X compile -C --outdir .. $*.tex

# This optional target requires the local experiment archive. The standalone
# submission bundle needs only LaTeX, BibTeX and the included vector graphics.
analysis:
	cd ../.. && bash scripts/acl_report.sh

verify: figures
	bash ../../scripts/package_paper.sh
