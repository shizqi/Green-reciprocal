"""Command-line orientation with named presets and optional checkpoints."""
import argparse
from importlib.resources import files
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch

from . import __version__
from .io import read_points, sha256, unit_normals, write_json, write_ply, write_prediction
from .solver import orient, validate_config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path, help="Output .npz (plus diagnostics .json)")
    p.add_argument("--preset", choices=("paper", "demo"), default="paper")
    p.add_argument("--device", help="cpu, cuda or cuda:INDEX")
    p.add_argument("--backend", choices=("cached", "tiled", "hierarchical"))
    p.add_argument("--probes", dest="m", type=int)
    for name in ("k", "maxiter", "leaf-size"):
        p.add_argument("--" + name, type=int)
    for name in ("c", "alpha", "beta", "ridge", "tol", "theta", "time-budget"):
        p.add_argument("--" + name, type=float)
    p.add_argument("--precision", choices=("ieee", "tf32x3"))
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--checkpoint", action="store_true",
                   help="Save latest weighted vectors every 20 iterations")
    p.add_argument("--ply", action="store_true", help="Also export oriented points as PLY")
    p.add_argument("--force", action="store_true", help="Replace existing output files")
    p.add_argument("--allow-large-dense", action="store_true",
                   help="Allow cached backend above 8192 points; O(N^2) memory")
    return p


def run(a):
    if a.output.suffix.lower() != ".npz":
        raise ValueError("Output must have the .npz suffix")
    if a.threads < 1:
        raise ValueError("threads must be positive")
    targets = [a.output, a.output.with_suffix(".json")]
    checkpoint = a.output.with_name(a.output.stem + ".checkpoint.npz")
    if a.checkpoint:
        targets += [checkpoint, checkpoint.with_suffix(".json")]
    if a.ply:
        targets.append(a.output.with_suffix(".ply"))
    if any(p.resolve() == a.input.resolve() for p in targets):
        raise ValueError("Input and output paths must differ")
    for target in targets:
        if target.exists() and not a.force:
            raise FileExistsError(str(target) + " exists; use a new path or --force")
    config = json.loads(files("green_reciprocity").joinpath("configs", a.preset + ".json").read_text())
    for key in ("backend", "device", "m", "c", "alpha", "beta", "k", "ridge",
                "maxiter", "tol", "leaf_size", "theta", "precision", "time_budget"):
        value = getattr(a, key, None)
        if value is not None:
            config[key] = value
    if config["backend"] != "hierarchical":
        for key in ("leaf_size", "theta", "precision"):
            if getattr(a, key, None) is not None:
                raise ValueError(key + " requires --backend hierarchical")
            config.pop(key, None)
    validate_config(config)
    points = read_points(a.input)
    if config["backend"] == "cached" and len(points) > 8192 and not a.allow_large_dense:
        raise ValueError("Large dense allocation blocked; use hierarchical on CUDA or --allow-large-dense")
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = {
        "package_version": __version__, "preset": a.preset, "config": config,
        "input_sha256": sha256(a.input), "n_points": len(points),
        "threads": a.threads,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "torch": torch.__version__,
                        "cuda": torch.version.cuda},
    }
    if config["device"].startswith("cuda"):
        metadata["environment"]["gpu"] = torch.cuda.get_device_name(torch.device(config["device"]))
    if config["backend"] == "hierarchical":
        import numba
        import triton
        metadata["environment"].update(numba=numba.__version__, triton=triton.__version__)

    def observe(info, q):
        invalid = write_prediction(checkpoint, points, q.detach().cpu().numpy())
        write_json(checkpoint.with_suffix(".json"),
                   dict(metadata, status="checkpoint", invalid=invalid, solver=info,
                        prediction_sha256=sha256(checkpoint)))

    def progress(info):
        print(f"iteration {info['iteration']}: normal residual {info['normal_residual']:.3e}",
              file=sys.stderr, flush=True)

    started = time.perf_counter()
    q, info = orient(points, **config, progress=progress,
                     iterate_callback=observe if a.checkpoint else None)
    elapsed = time.perf_counter() - started
    invalid = write_prediction(a.output, points, q)
    if a.ply:
        normals, _ = unit_normals(q)
        write_ply(a.output.with_suffix(".ply"), points, normals)
    write_json(a.output.with_suffix(".json"),
               dict(metadata, status="complete", invalid=invalid, solver=info,
                    call_wall_s=elapsed, prediction_sha256=sha256(a.output),
                    timing_scope="One call including checkpoint I/O; not a benchmark measurement"))
    print(json.dumps({"output": str(a.output), "invalid": invalid,
                      "iterations": info["iterations"], "stop_reason": info["stop_reason"],
                      "normal_residual": info["normal_residual"]}, indent=2))


def main(argv=None):
    p = parser()
    try:
        run(p.parse_args(argv))
    except (ValueError, OSError, KeyError, ImportError, RuntimeError, MemoryError) as error:
        p.exit(2, f"gr-orient: {error}\n")


if __name__ == "__main__":
    main()
