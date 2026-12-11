# External projects

The GR kernels were implemented in this workspace. Original development notes
record consultation of fixed-geometry tree/operator architectures in WNNC and
CAGR. Source provenance for the released files is in `source_provenance.json`.

External projects relevant to installation and comparisons:

- PyTorch: https://pytorch.org/
- Triton: https://github.com/triton-lang/triton
- Numba: https://numba.pydata.org/
- Screened Poisson reconstruction: https://github.com/mkazhdan/PoissonRecon
- WNNC: https://github.com/jsnln/WNNC (archived checkout
  `175b116580c9c49e8f8d421fb17eee10fcddc198`)
- G3R: https://github.com/ne0-wu/G3R
- CAGR: https://github.com/mayueji/CAGR
- Points2Surf datasets: https://github.com/ErlerPhilipp/points2surf

The local G3R comparison snapshot is identified by the SHA256 of `main_g3r.py`:
`ae0f8b2eda0d3fa337c2251ad22c58221c74176a6c162376575b1241bcfb5877`.
The repository link is recorded in the G3R paper and project page; this release
does not redistribute that snapshot.

PoissonRecon versions have different build requirements. Follow the selected
upstream version's instructions, retain its commit identifier and supply its
executable through `--poisson`. The wrapper records the executable SHA256.
This package does not download, build or execute any external project during
installation. Each external project keeps its own license and citation terms.

The manuscript folder includes the SIAM class and bibliography style required
to compile the paper. Their source archives and original distribution terms
are retained in `paper/latex/template-support/`. The repository's MIT license
for the original GR code does not replace those third-party terms.
