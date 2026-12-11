# Manuscript benchmark records

The current comparison contains G3R and original GR. Analytic surfaces are
presented first, followed by the retrospective multi-dataset comparison.
The bundled records support reconstruction of the paper's numerical tables.

## Analytic surfaces

`benchmarks/analytic_per_configuration.csv` contains 18 results for nine
configurations, with 50,000 clean points per configuration and seed 1606:
sphere, nonuniform sphere, torus, separated spheres, toroidal cavity, nested
spheres, close sphere layers, ellipsoid and close ellipsoid layers.
Each configuration uses fixed method settings. Point-normal truth is analytic,
while surface distances use the fixed parametric reference triangle meshes.

The records include PCO, sign-sensitive mean angular error, CD/D, HD_K/D and
hashes of the saved orientation/reconstruction records. Raw arrays and meshes
remain outside the package. Table 1 displays `10^4 CD/D` and `10^4 HD_K/D`,
each with two decimal places. Exact 100% PCO is printed as `100`, while
`99.998` is retained. Bold compares the displayed values within each method
pair and includes ties.

## Multi-dataset cohort

The primary cohort contains 187 models: ABC 86, FAMOUS 10 and Thingi10K 91.
It was selected from 222 historical models by reference compatibility and
development-model exclusion. Each model has 50,000 clean points and a paired
Gaussian-noisy cloud with standard deviation 0.005 D, where D is the reference
mesh bounding-box diagonal. There are 374 clouds and 748 method/cloud records.
Per-model tuning and enhanced-method outputs are excluded.

- `benchmarks/main_per_model.csv`: all 748 PCO/CD/HD_K observations, identities,
  and original strict and minimally cleaned evaluation statuses.
- `benchmarks/archived_summary.csv`: 16 dataset/condition/method groups,
  including the overall model-weighted group.
- `benchmarks/input_manifest.csv`: 374 input identities, original model names,
  seeds and historical input hashes.
- `benchmarks/provenance.json`: source identities, hashes and field mappings.

Run `python scripts/summarize_benchmark.py --check` to verify source hashes,
all 48 metric means and group counts. Run
`python scripts/build_paper_tables.py --check` to compare every numerical
cell and bolded comparison in Tables 1 and 2 with the records. `--write`
rebuilds these cells. No solver, sampling or mesh-distance calculation is
performed by these commands.

Table 2 presents clean results using `10^3 CD/D` and `10^3 HD_K/D`.
Noisy records support the comparison in the text. Dataset means weight
models equally, and the overall mean pools all 187 models.

## Metrics

PCO is the percentage of predictions with a strictly positive dot product
with the corresponding reference normal. Invalid vectors count as incorrect.
Reference normals do not determine a global sign correction.

For reconstructed mesh A, reference mesh B, and distance d to the complete
triangle mesh, independent area-uniform samples x_i on A and y_i on B give:

```text
CD(A,B) = 0.5 * (mean_i d(x_i,B) + mean_i d(y_i,A))
HD_K(A,B) = max(max_i d(x_i,B), max_i d(y_i,A))
K = 200000 samples per direction
```

Both metrics are unsquared and use the same saved samples. CD estimates an
area-averaged surface distance. HD_K is the finite-sample maximum and a lower
bound on the exact continuous mesh Hausdorff distance. It is not an exact
continuous Hausdorff computation. The released column `HD_K_over_D` comes from
the archived `v2_sample_max_distance_over_D` field for the main comparison.
The analytical and sampled definitions appear in equations (8.1)–(8.4) of
the included paper.

The strict evaluator rejected 303 of the current 748 reconstructions. Minimal
cleanup removes only triangles with repeated vertex indices or exactly zero
float64 cross products, using scaled area evaluation to retain positive-area
faces. It preserves vertices and normals and makes all 748 meshes evaluable.
Strict-status fields retain the original failures. The summary script uses
the complete minimally cleaned cohort.

## Running new inputs

Use `gr-orient ... --preset paper` and
`gr-reconstruct ... --depth 10 --point-weight 2`. The adapter exports the raw
mesh. A full surface evaluator and third-party solver builds are separate
from this release. `scripts/evaluate_orientation.py` evaluates reference
normals with matching row order.

Historical point arrays and meshes are not bundled. The processed multi-dataset
meshes came from the [Points2Surf distribution](https://github.com/ErlerPhilipp/points2surf),
drawing on [ABC](https://deep-geometry.github.io/abc-dataset/), FAMOUS and
[Thingi10K](https://ten-thousand-models.appspot.com/). Follow their download
instructions and data licenses. Names in `input_manifest.csv` give the mapping.
Seeds alone do not reconstruct byte-identical clouds without the processed
meshes and original sampling pipeline.

## Comparison settings

| Method | Archived settings |
| --- | --- |
| GR | `src/green_reciprocity/configs/paper.json`, mean/RMS normalization |
| G3R | Degree-two polynomial tests, epsilon 0.04, 10 steepest-descent and 20 conjugate-gradient steps, Morton ordering |

G3R normalizes coordinates as `2 (p-b)/(1.1 L)`, with bounding-box center b
and maximum extent L. Both methods start from zero. Reconstruction uses
Screened Poisson depth 10 and point weight 2. Official comparison code remains
external, with links in [third_party.md](third_party.md). Software versions and
execution environments can affect results. The package does not treat the
historical single-run timings as controlled performance measurements.
