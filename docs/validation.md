# Release validation

Version 0.1.1 was checked locally on 2026-12-11. Results are recorded in
[validation.json](validation.json).

## Current release checks

1. All seven CPU operator and integration tests passed. They cover explicit
   operator formulas, adjoint consistency, cached/tiled equivalence,
   orientation/checkpoint output, normalization, input validation and I/O.
2. The summary script verified 748 main observations, 16 groups, all 48
   PCO/CD/HD_K means, input identities and model/rejection counts.
3. Both manuscript tables were rebuilt from the packaged records. Their 96
   numerical cells and bolding matched the supplied tables byte for byte.
   This includes 18 analytic results and the current 10^4, two-decimal display
   for Table 1 CD and HD_K.
4. A wheel was built and installed into an isolated target. Imports and both
   command-line interfaces worked outside the workspace source tree. Version
   metadata is 0.1.1. The wheel contains the paper preset and MIT license.
5. A source distribution was built and checked for the paper, analytic data,
   verification scripts and license.
6. An isolated copy of the packaged LaTeX project compiled successfully. Its
   PDF text exactly matched the supplied current 24-page PDF. No undefined
   references, overflowing boxes or visible semicolons were found.
7. The solver, kernels, presets, I/O and reconstruction adapter retain their
   0.1.0 hashes. The package version marker is the only change under `src/`.

The checks used Linux, Python 3.10.12, NumPy 1.26.4, SciPy 1.15.2 and
PyTorch 2.7.0+cu126. `constraints-tested.txt` retains the established dependency
pins. Existing dependencies supplied the isolated wheel check.

## Retained solver validation

[validation_0_1_0.json](validation_0_1_0.json) preserves the original release
checks for the unchanged implementation. These include CPU/GPU source
regression, a hierarchical GPU fixture with near/far interactions, the CLI
sphere example and an invocation of an external PoissonRecon executable.
Those GPU and reconstruction checks were performed for 0.1.0. This update
checks the new data, table tools, packaging and manuscript without rerunning
the full experiments or GPU timing.

The historical multi-dataset orientation environment used Python 3.11.14,
PyTorch 2.9.1+cu130, Triton 3.5.1, Numba 0.61.2 and H100 hardware. It differs
from the local release-check environment. Optional PLY input, other operating
systems and additional GPU models retain the original untested status.

The supplied GitHub Actions workflow runs CPU tests, the small example,
benchmark aggregation and both table checks when the repository is uploaded.
No hosted workflow run is claimed for this local package.
