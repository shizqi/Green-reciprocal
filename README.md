# Green Reciprocity (GR)

[中文使用说明](docs/usage_zh.md)

[GitHub repository](https://github.com/shizqi/Green-reciprocal) ·
[CPU checks](https://github.com/shizqi/Green-reciprocal/actions/workflows/tests.yml)

Point-cloud normal orientation from positions using the Gauss formula and Green
reciprocity. The solver fits density-weighted vectors, normalizes their directions,
and exports oriented points for surface reconstruction.

Companion implementation for **Green Reciprocity for Normal Orientation**,
Zuoqiang Shi, manuscript (2026).

[Current paper PDF (20 pages)](paper/arxiv/GR_arXiv.pdf) ·
[arXiv source ZIP](paper/arxiv/GR_arXiv_source.zip) ·
[LaTeX source and build instructions](paper/arxiv/README.md)

This package contains the original GR method, a hierarchical CUDA backend,
CPU reference backends, and the archived data needed to recompute the manuscript's
quality summaries and analytic-surface tables. The current 20-page manuscript
is available in `paper/arxiv/`. The code remains at version 0.1.1, with the
G3R/GR comparison and sampled Hausdorff metric.
The discrete algorithm approximates the continuous model.
The continuous uniqueness and stability results do not establish convergence of
the sampled solver.

## Installation

Python 3.10 or later is required; the installation recipes below target Python
3.10–3.12. Create an isolated environment in the repository:

```bash
git clone https://github.com/shizqi/Green-reciprocal.git
cd Green-reciprocal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For the CPU example:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

For the hierarchical GPU backend, use Linux with an NVIDIA GPU and a compatible
driver. Install a CUDA build of PyTorch first; its matching Triton version should
be retained. One release-check configuration is:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install ".[gpu]"
```

Choose a newer compatible PyTorch/CUDA build for newer GPU architectures. The
historical paper environment and the separate release-check environment are
recorded in [docs/validation.md](docs/validation.md).
Optional PLY input support: `python -m pip install ".[ply]"`.

## Quick start: CPU

The deterministic sphere example needs no download:

```bash
python examples/make_sphere.py outputs/sphere.npy --points 512
gr-orient outputs/sphere.npy outputs/sphere_gr.npz --preset demo --checkpoint --ply
python scripts/evaluate_orientation.py outputs/sphere_gr.npz outputs/sphere_reference.npz
```

The `demo` preset uses small-cloud settings. The sphere reference normals are
stored in a separate evaluation file. The orientation command reads positions
only, including when extra normal columns are present.

## Orient a point cloud with the paper settings

```bash
gr-orient data/model.npy outputs/model_gr.npz --preset paper --device cuda:0 --checkpoint --ply
```

Inputs: NPY arrays, NPZ archives with a `points` array, whitespace-delimited
XYZ/TXT/XYZN, or PLY with the optional dependency. Arrays have shape N x 3 or
N x 6; only the first three columns are used. All points must be finite, with
at least eight points and positive RMS radius. Input row order is preserved.

Outputs:

| File | Contents |
| --- | --- |
| `model_gr.npz` | `points`, unit `normals`, `weighted_vectors`, Boolean `valid` |
| `model_gr.json` | Configuration, input/output hashes, versions, timing and solver residual history |
| `model_gr.ply` | Positions and normal directions, when `--ply` is used |
| `model_gr.checkpoint.npz` and `.json` | Latest diagnostic checkpoint, when requested |

Checkpoints are atomically replaced every 20 iterations and at the final solver
check. Each prediction write is atomic; the JSON stores its hash to detect an
interrupted two-file update. A checkpoint contains vectors, not the complete
Krylov state. The API can use these vectors as `initial_q` for a warm start.

`valid=False` denotes a zero, very small or nonfinite prediction; these normals
are stored as zeros. `converged` and `stop_reason` in JSON describe the finite
residual stopping test. Reaching 60 iterations can return useful directions
without meeting that tolerance.

The `paper` preset fixes 64 anchors, `c=0.03`, `alpha=1`, `beta=5`, `k=4`,
ridge `1e-8`, 60 LSQR iterations and tolerance `2e-6`. It uses the hierarchical
backend with leaf size 32, `theta=0.4`, float32 and IEEE near-field products.
Use `--threads N` for CPU work and `--maxiter N` to change the iteration budget.
These overrides are recorded in output metadata.

For a small CPU comparison with the same weights:

```bash
gr-orient data/small.npy outputs/small_gr.npz --preset paper --device cpu --backend cached
```

| Backend | Device | Intended use |
| --- | --- | --- |
| `hierarchical` | CUDA float32, Triton and Numba | Large clouds; approximates far interactions |
| `cached` | CPU or CUDA | Small clouds; exact softened kernels, about 16 N² bytes for float32 kernels alone |
| `tiled` | CPU or CUDA | Exact softened kernels with bounded pair-kernel workspace; quadratic arithmetic |

At 50,000 points, use `hierarchical`. The CLI guards cached allocations above
8,192 points; `--allow-large-dense` explicitly overrides this guard. Tiled
evaluation reduces kernel storage but can be slow on large clouds.

## Surface reconstruction

Build or install [PoissonRecon](https://github.com/mkazhdan/PoissonRecon)
separately, then run:

```bash
gr-reconstruct outputs/model_gr.npz outputs/model_mesh.ply \
  --poisson /path/to/PoissonRecon --depth 10 --point-weight 2 --threads 8
```

The adapter passes positions and unit normals to Screened Poisson with the
paper's depth and point-weight settings. It saves a mesh, process log and JSON
record containing the executable hash. Predictions containing invalid normals
are rejected. Output meshes are stored without cleanup; the paper's surface
metric protocol is described separately in [docs/benchmark.md](docs/benchmark.md).

## Python API

```python
import numpy as np
from green_reciprocity import orient
from green_reciprocity.io import unit_normals

points = np.load("data/model.npy")
q, diagnostics = orient(
    points, device="cuda", backend="hierarchical", precision="ieee",
    m=64, c=0.03, alpha=1, beta=5, k=4, ridge=1e-8, maxiter=60,
)
normals, valid = unit_normals(q)
```

`orient(points)` defaults to the cached CPU backend with the paper weights.
Weighted vectors use RMS-normalized coordinates. Multiply `q` by
`diagnostics["scale"] ** 2` to obtain quadrature vectors in the input coordinate
frame. Unit normal directions are unchanged by this scaling.

## Archived results and checks

```bash
python scripts/summarize_benchmark.py --check
python scripts/build_paper_tables.py --check
python -m unittest discover -s tests -v
# Optional, after installing CUDA dependencies:
python scripts/check_gpu.py
```

The summary script verifies data hashes and recomputes 16 dataset/condition/method
groups from 748 archived observations covering 187 models, clean and noisy inputs,
and G3R/GR. It reports PCO, CD and sampled Hausdorff distance HD_K. The table
builder also verifies all 18 analytic results and the values, scales and bolding
in the archived table sources under `paper/latex/tables/`. Use `--write` to
regenerate those numerical cells. The current arXiv manuscript contains its
tables directly in `paper/arxiv/GR_arXiv/main.tex`.
Raw meshes and point arrays are external to this package.
[docs/benchmark.md](docs/benchmark.md) gives the data sources, input identities,
metric definitions and limits of this reproduction step.

## Files and documentation

```text
src/green_reciprocity/   Solver, kernels, CLI, I/O and reconstruction adapter
examples/               Deterministic point-cloud example
scripts/                Orientation evaluation, aggregation and paper table checks
benchmarks/             Main and analytic metrics, input identities and summaries
paper/arxiv/            Current 20-page PDF, single-file LaTeX and arXiv source ZIP
paper/                  Earlier SIIMS snapshot and template distribution records
tests/                  CPU operator and integration checks
docs/                   Algorithm, benchmark protocol, provenance and validation
.github/workflows/      CPU continuous-integration workflow
```

See [docs/algorithm.md](docs/algorithm.md) for the finite objective,
[docs/source_provenance.json](docs/source_provenance.json) for source hashes and
release adaptations, and [CITATION.cff](CITATION.cff) for citation metadata.
The manuscript has no publication DOI recorded in this package.
See [CHANGELOG.md](CHANGELOG.md) for the manuscript and code updates.

## License

The original GR code is licensed under the [MIT License](LICENSE),
Copyright (c) 2026 Zuoqiang Shi. External solvers, datasets and libraries
retain their own licenses.
