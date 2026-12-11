"""Point-cloud formats and atomic result writes."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_points(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            values = data["points"]
    elif suffix == ".ply":
        try:
            from plyfile import PlyData
        except ImportError as error:
            raise ValueError('PLY input needs: pip install ".[ply]"') from error
        vertex = PlyData.read(str(path))["vertex"]
        values = np.column_stack([vertex[axis] for axis in ("x", "y", "z")])
    elif suffix in (".xyz", ".txt", ".xyzn"):
        values = np.loadtxt(path, ndmin=2)
    else:
        raise ValueError("Input must be .npy, .npz, .xyz, .xyzn, .txt or .ply")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] not in (3, 6):
        raise ValueError("Expected N x 3 positions, or N x 6 positions and normals")
    points = np.ascontiguousarray(values[:, :3])
    if len(points) < 8 or not np.isfinite(points).all():
        raise ValueError("Expected at least 8 finite points")
    return points


def unit_normals(vectors):
    q = np.asarray(vectors, dtype=np.float64)
    scale = np.max(np.abs(q), axis=1)
    valid = np.isfinite(q).all(axis=1) & (scale > 0)
    scaled = np.zeros_like(q)
    scaled[valid] = q[valid] / scale[valid, None]
    length = np.linalg.norm(scaled, axis=1)
    valid &= scale > 1e-12 / np.maximum(length, 1e-300)
    normals = np.zeros_like(q)
    normals[valid] = scaled[valid] / length[valid, None]
    return normals, valid


@contextmanager
def atomic_file(path, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, mode) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    with atomic_file(path, "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_prediction(path, points, vectors):
    normals, valid = unit_normals(vectors)
    with atomic_file(path) as stream:
        np.savez_compressed(stream, points=points, normals=normals,
                            weighted_vectors=vectors, valid=valid)
    return int((~valid).sum())


def write_ply(path, points, normals):
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex "
              + str(len(points)) + "\n"
              + "".join("property double " + name + "\n"
                        for name in ("x", "y", "z", "nx", "ny", "nz"))
              + "end_header\n").encode("ascii")
    with atomic_file(path) as stream:
        stream.write(header)
        stream.write(np.column_stack((points, normals)).astype("<f8").tobytes())
