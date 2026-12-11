"""Small optional CUDA validation: hierarchical adjoint and sphere orientation."""
import json

import numpy as np
import torch

from green_reciprocity import orient
from green_reciprocity.io import unit_normals
from green_reciprocity.solver import GRSystem


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run the CPU tests instead")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    i = np.arange(512, dtype=float) + .5
    z = 1 - 2*i/512
    phi = np.pi*(3-np.sqrt(5))*i
    x = np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))
    operator_points = x.copy()
    operator_points[:256, 0] -= 8
    operator_points[256:, 0] += 8
    system = GRSystem(operator_points, .2, m=8, device="cuda", backend="hierarchical", precision="ieee")
    rng = np.random.default_rng(71)
    v = torch.tensor(rng.normal(size=system.col_count), device="cuda", dtype=torch.float32)
    u = torch.tensor(rng.normal(size=system.row_count), device="cuda", dtype=torch.float32)
    lhs = torch.dot(system.forward(v), u).double()
    rhs = torch.dot(v, system.adjoint(u)).double()
    relative = float(abs(lhs-rhs) / torch.maximum(abs(lhs), abs(rhs)).clamp_min(1e-12))
    if relative > 2e-4:
        raise AssertionError(f"Hierarchical adjoint relative error: {relative}")
    if system.kernel.stats["far_node_pairs"] == 0:
        raise AssertionError("Fixture did not exercise far-field interactions")
    q, info = orient(x, device="cuda", backend="hierarchical", precision="ieee")
    n, valid = unit_normals(q)
    pco = float(np.mean(valid & (np.einsum("ij,ij->i", n, x) > 0)))
    if not valid.all() or pco < .99 or not np.isfinite(info["normal_residual"]):
        raise AssertionError("Hierarchical sphere orientation failed")
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "points": len(x),
                      "hierarchical_adjoint_relative_error": relative,
                      "far_node_pairs": system.kernel.stats["far_node_pairs"],
                      "pco_percent": 100*pco, "iterations": info["iterations"],
                      "normal_residual": info["normal_residual"]}, indent=2))


if __name__ == "__main__":
    main()
