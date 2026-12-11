"""Create a deterministic Fibonacci sphere, with evaluation normals kept separately."""
import argparse
from pathlib import Path

import numpy as np


def sphere(n):
    index = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * index / n
    phi = np.pi * (3.0 - np.sqrt(5.0)) * index
    r = np.sqrt(1.0 - z * z)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--points", type=int, default=512)
    a = p.parse_args()
    if a.points < 8 or a.output.suffix != ".npy":
        p.error("Use at least 8 points and an output with .npy suffix")
    reference = a.output.with_name(a.output.stem + "_reference.npz")
    if a.output.exists() or reference.exists():
        p.error("Example outputs already exist; choose a new path")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    points = sphere(a.points)
    np.save(a.output, points)
    np.savez_compressed(reference, points=points, normals=points)
    print(a.output)


if __name__ == "__main__":
    main()
