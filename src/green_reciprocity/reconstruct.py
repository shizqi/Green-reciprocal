"""Run the external PoissonRecon executable on GR oriented points."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .io import sha256, unit_normals, write_json, write_ply


def run(a):
    if a.input.suffix.lower() != ".npz":
        raise ValueError("Prediction input must have the .npz suffix")
    if a.output.suffix.lower() != ".ply":
        raise ValueError("Mesh output must have the .ply suffix")
    if a.depth < 1 or a.threads < 1:
        raise ValueError("depth and threads must be positive")
    if not math.isfinite(a.point_weight) or a.point_weight < 0:
        raise ValueError("point-weight must be finite and nonnegative")
    if a.timeout is not None and (not math.isfinite(a.timeout) or a.timeout <= 0):
        raise ValueError("timeout must be positive and finite")
    log_path = a.output.with_suffix(".poisson.log")
    metadata_path = a.output.with_suffix(".reconstruction.json")
    for target in (a.output, log_path, metadata_path):
        if target.resolve() == a.input.resolve():
            raise ValueError("Input and output paths must differ")
        if target.exists():
            raise FileExistsError(str(target) + " exists; choose a new output path")
    executable = shutil.which(a.poisson)
    if executable is None:
        raise ValueError("PoissonRecon not found; provide --poisson /path/to/PoissonRecon")
    with np.load(a.input, allow_pickle=False) as data:
        points = np.asarray(data["points"], dtype=np.float64)
        vectors = np.asarray(data["normals"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8:
            raise ValueError("Expected at least 8 points of shape N x 3")
        if vectors.shape != points.shape or not np.isfinite(points).all():
            raise ValueError("Invalid point or normal arrays")
        normals, valid = unit_normals(vectors)
        if "valid" in data and (data["valid"].shape != (len(points),) or not data["valid"].all()):
            raise ValueError("Prediction contains invalid normals")
        if not valid.all():
            raise ValueError("Prediction contains zero or nonfinite normals")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "input_sha256": sha256(a.input), "poisson_sha256": sha256(executable),
        "depth": a.depth, "point_weight": a.point_weight, "threads": a.threads,
        "n_points": len(points), "normal_sign_adjustment": False, "mesh_cleanup": False,
    }
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix=".gr-poisson-", dir=a.output.parent) as directory:
            temporary = Path(directory)
            oriented = temporary / "oriented.ply"
            candidate = temporary / "mesh.ply"
            write_ply(oriented, points, normals)
            command = [executable, "--in", str(oriented), "--out", str(candidate),
                       "--depth", str(a.depth), "--pointWeight", str(a.point_weight),
                       "--threads", str(a.threads)]
            with log_path.open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=a.timeout, check=False)
            if result.returncode:
                raise RuntimeError(f"PoissonRecon exited {result.returncode}; see {log_path}")
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise RuntimeError("PoissonRecon produced no mesh")
            with candidate.open("rb") as stream:
                header = stream.read(16384).split(b"end_header")[0].decode("ascii", errors="replace")
            counts = {}
            for line in header.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] == "element":
                    counts[parts[1]] = int(parts[2])
            if min(counts.get("vertex", 0), counts.get("face", 0)) < 1:
                raise RuntimeError("PoissonRecon produced an empty or malformed PLY header")
            with candidate.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(candidate, a.output)
            record.update(status="complete", mesh_sha256=sha256(a.output),
                          vertices=counts["vertex"], faces=counts["face"],
                          validation="Nonempty PLY header; surface quality is not evaluated here")
    except Exception as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["wall_s"] = time.perf_counter() - started
        write_json(metadata_path, record)
    print(str(a.output))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="GR prediction .npz")
    p.add_argument("output", type=Path, help="Reconstructed mesh .ply")
    p.add_argument("--poisson", default="PoissonRecon", help="Executable path or command name")
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--point-weight", type=float, default=2.0)
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--timeout", type=float, help="Optional timeout in seconds")
    try:
        run(p.parse_args(argv))
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
        p.exit(2, f"gr-reconstruct: {error}\n")


if __name__ == "__main__":
    main()
