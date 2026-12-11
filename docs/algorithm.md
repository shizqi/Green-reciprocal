# Finite GR algorithm

The input contains point positions. Center the cloud at its mean and divide by
its RMS radius R. The unknown q has three coefficients per normalized point.
For positive sampling density p relative to surface area, the formal quadrature
target is q = nu / p. The implementation estimates its direction directly.

With N points, define the softened kernels

```text
G(x,y) = 1 / (4 pi sqrt(|x-y|² + epsilon²))
D(x,y) = (x-y) / (4 pi (|x-y|² + epsilon²)^(3/2))
epsilon = c N^(-1/4)
```

For anchor z_l, let p_jl = G(z_l,x_j) and d_jl = D(z_l,x_j). The blocks are

```text
(B q)_i   = sum_j D(x_i,x_j) . q_j / N
(C_l q)_i = sum_j [G(x_i,x_j) d_jl - p_jl D(x_i,x_j)] . q_j / N
```

Anchors use deterministic farthest-point sampling. The graph is the undirected,
deduplicated union of k-nearest-neighbor edges. With h the median edge length,
its incidence operator H has edge rows `sqrt(exp(-length²/h²)) (q_i-q_j)`.

The numerical fit is

```text
min_q ||B q + 1/2||² + w_R sum_l ||C_l q||² + lambda ||H q||² + mu ||q||²
w_R    = alpha T_B / max(T_C, 1e-30)
T_P    = T_B + w_R T_C
lambda = beta T_P / max(3 sum_i degree_i, 1e-30)
mu     = ridge T_P / (3 N)
```

Here T_B and T_C are the backend's column-moment estimates of squared Frobenius
norms. Reciprocity diagonal estimates are clamped to zero before scaling.
The diagonal of the complete normal matrix defines right Jacobi scaling.
LSQR applies the stacked operator and its matched transpose. It recomputes the
relative scaled normal residual every 20 iterations and at the final iterate,
using tolerance 2e-6 and at most 60 iterations by default.

The cached and tiled backends evaluate the same softened point kernels directly.
The hierarchical backend builds a fixed spatial tree, evaluates near blocks
directly, and approximates far blocks with first-order expansions. All geometry
and expansion coefficients stay fixed during a solve. Tree construction uses
Numba on CPU; operator actions use PyTorch and Triton on GPU.

The software samples both arguments of reciprocity and softens the kernels.
It does not implement the continuous function-valued probe families exactly.
The continuum existence, uniqueness and geometry-dependent stability results
therefore remain distinct from discrete convergence or finite-sample accuracy.

## API details

`orient(points, **config)` returns `(weighted_vectors, diagnostics)`. Core options:

| Option | Default in Python API | Meaning |
| --- | --- | --- |
| `device`, `backend` | `cpu`, `cached` | Computation target |
| `dtype` | `torch.float32` | Operator arithmetic; float64 supported by direct backends |
| `m`, `probe_kind` | 64, `anchors` | Anchor count and probe type |
| `c` | 0.03 | Softening multiplier in normalized coordinates |
| `eps` | unset | Explicit normalized softening width, overriding `c` |
| `alpha`, `beta`, `ridge` | 1, 5, 1e-8 | Trace-balanced penalty multipliers |
| `k` | 4 | Neighborhood size |
| `maxiter`, `tol` | 60, 2e-6 | Stopping limits |
| `initial_q` | unset | Weighted vectors in the normalized input frame |
| `progress` | unset | Callback receiving residual diagnostics |
| `iterate_callback` | unset | Callback receiving diagnostics and current GPU/CPU vector tensor |
| `time_budget` | unset | Soft seconds limit for construction plus iterations |

Hierarchical options are `leaf_size=32`, `theta=0.4`, `precision="ieee"`.
Direct backends accept `block=256`. Advanced probe types `all`, `smooth`,
and `sketch` are retained for operator studies; the released paper preset uses
`anchors`. All-probe and dense variants require substantially more resources.

The API preserves the caller's global PyTorch thread and precision settings.
For matching the CLI on CUDA, set `torch.backends.cuda.matmul.allow_tf32=False`.
The solver constructs tensors without autograd. LSQR stores its accumulated
solution in float64 even when operator actions use float32.

Warm starts must use exactly the same point order and normalization. They restart
LSQR from the supplied vectors and are not bitwise continuation of an interrupted
Krylov sequence. A soft time budget can overrun during construction or final
diagnostics. `construction_s` and `solve_s` describe internal solver phases;
CLI `call_wall_s` includes transfer and checkpoint overhead.
