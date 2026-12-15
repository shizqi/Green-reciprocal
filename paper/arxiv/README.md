# arXiv-ready manuscript

[PDF (20 pages)](GR_arXiv.pdf) · [Source ZIP](GR_arXiv_source.zip) ·
[Editable main.tex](GR_arXiv/main.tex) · [中文说明](README_CN.md)

**Green Reciprocity for Normal Orientation**, Zuoqiang Shi.

This is the current manuscript, prepared for arXiv submission. It contains
37 references, two tables and three figures. The experiments use clean inputs
and compare original GR with G3R. Review line numbers and the review footer
have been removed. No arXiv identifier has been assigned to this version.

## Build

Install a TeX distribution with pdfLaTeX, then run:

```bash
cd paper/arxiv/GR_arXiv
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

The supplied `main.bbl` supports compilation without running BibTeX. If you
change citations, regenerate it with `bibtex main`, then run pdfLaTeX twice.
All article text and tables are in `GR_arXiv/main.tex`. Figures, bibliography,
and SIAM template files are separate. SIAM template distribution records
are preserved under [`../latex/template-support/`](../latex/template-support/).

`GR_arXiv_source.zip` has `main.tex` at its root and contains the same eight
source files as `GR_arXiv/`. It was compiled in an isolated directory using
the supplied bibliography without shell escape. The resulting PDF has 20
pages and matches the supplied PDF text.

`ARXIV_MANIFEST.json` records source hashes and validation results. Verify the
PDF, ZIP and manifest with `sha256sum -c SHA256SUMS` in this directory.
`submission_metadata.txt` contains the title, author and abstract for submission.
