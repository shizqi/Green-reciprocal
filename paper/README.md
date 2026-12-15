# Manuscript

The current version is **Green Reciprocity for Normal Orientation**, by
Zuoqiang Shi, prepared for arXiv submission.

- [Current PDF (20 pages)](arxiv/GR_arXiv.pdf)
- [arXiv upload source ZIP](arxiv/GR_arXiv_source.zip)
- [Single-file LaTeX source](arxiv/GR_arXiv/main.tex)
- [Build instructions and validation](arxiv/README.md)

## Earlier SIIMS snapshot

The files below preserve the December 11, 2026 snapshot. Its metadata and
table-checking scripts describe that archived version.

[GR_SIIMS.pdf](GR_SIIMS.pdf) is the earlier 24-page English manuscript,
**Green Reciprocity for Normal Orientation: Modeling, Identifiability, and
Stability**, by Zuoqiang Shi. It contains 37 cited references, two tables and
three figures. It is an unpublished manuscript.

The analytic-surface comparison comes first. Both tables compare G3R and GR
using PCO, CD and the sampled Hausdorff estimate HD_K. Table 1 also reports
mean angular error. In Table 1, CD and HD_K use a 10^4 scale with two decimal
places, and exact 100% PCO is displayed as 100. Table 2 uses the labeled 10^3
scales. The archived manuscript prose has no visible semicolons.

## Build the earlier snapshot

Install a TeX distribution with pdfLaTeX, BibTeX and latexmk, then run:

```bash
cd paper/latex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The result is `paper/latex/build/main.pdf`. To use Overleaf, upload the contents
of `latex/` as a project, choose `main.tex` as the main file and pdfLaTeX as the
compiler. Figures, bibliography, SIAM class and bibliography style are included.
The SIAM template source archives and distribution terms are retained under
`latex/template-support/`.

From the repository root, check both tables against archived measurements:

```bash
python scripts/summarize_benchmark.py --check
python scripts/build_paper_tables.py --check
```

`build_paper_tables.py --write` regenerates the numerical cells and bolding
while retaining the supplied captions and layout. These commands need only
Python's standard library and the packaged CSV files.

`provenance.json` records the source revision and hashes of the synchronized
PDF and LaTeX files. Large experimental meshes, point arrays and historical
working drafts remain outside this compact release.
