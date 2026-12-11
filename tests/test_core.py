"""Numerical contracts for the packaged GR operator (CPU only)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from green_reciprocity import orient
from green_reciprocity.io import read_points, unit_normals, write_prediction
from green_reciprocity.kernels import DenseKernel, TiledKernel
from green_reciprocity.solver import GRSystem


def sphere(n):
    i = np.arange(n, dtype=float) + .5
    z = 1 - 2 * i / n
    phi = np.pi * (3 - np.sqrt(5)) * i
    return np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_forward_matches_explicit_objective(self):
        x = sphere(24)
        system = GRSystem(x, .2, m=4, dtype=torch.float64)
        q = torch.tensor(np.random.default_rng(10).normal(size=(24, 3)))
        g, d = system.kernel.g, system.kernel.d
        b = torch.einsum("aij,ja->i", d, q)
        c = []
        for r in range(system.m):
            matrix = g[:, :, None]*system.dp[None, :, r, :] - d.permute(1, 2, 0)*system.gp[None, :, r, None]
            c.append(torch.einsum("ija,ja->i", matrix, q))
        expected = torch.cat((b, system.sr*torch.stack(c, dim=1).flatten()))
        torch.testing.assert_close(system.physical_forward(q)[:len(expected)], expected, atol=1e-12, rtol=1e-12)

    def test_adjoint_identity(self):
        system = GRSystem(sphere(31), .15, m=5, dtype=torch.float64)
        rng = np.random.default_rng(11)
        z = torch.tensor(rng.normal(size=system.col_count))
        u = torch.tensor(rng.normal(size=system.row_count))
        lhs = torch.dot(system.forward(z), u)
        rhs = torch.dot(z, system.adjoint(u))
        torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)

    def test_cached_tiled_actions_and_moments(self):
        x = torch.tensor(sphere(33))
        dense, tiled = DenseKernel(x, .2), TiledKernel(x, .2, block=7)
        rng = np.random.default_rng(12)
        f = torch.tensor(rng.normal(size=(33, 4)))
        v = torch.tensor(rng.normal(size=(33, 4, 3)))
        for method, arg in (("scalar", f), ("gradient", f), ("dipole", v)):
            torch.testing.assert_close(getattr(dense, method)(arg), getattr(tiled, method)(arg), atol=1e-12, rtol=1e-12)
        for a, b in zip(dense.column_moments(), tiled.column_moments()):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_sphere_orientation_and_checkpoint(self):
        points = sphere(256)
        saved = []
        q, info = orient(points, m=16, c=.35, beta=.1,
                         iterate_callback=lambda state, vectors: saved.append(state["iteration"]))
        n, valid = unit_normals(q)
        self.assertTrue(valid.all())
        self.assertGreater(np.mean(np.sum(n*points, axis=1) > 0), .99)
        self.assertTrue(np.isfinite(info["normal_residual"]))
        self.assertEqual(saved[-1], info["iterations"])
        self.assertIn(info["stop_reason"], ("residual", "iteration_limit"))

    def test_coordinate_normalization(self):
        points = sphere(32)
        cfg = dict(m=4, c=.35, maxiter=20, dtype=torch.float64)
        q, info = orient(points, **cfg)
        shifted, meta = orient(7*points + [1, 2, 3], **cfg)
        np.testing.assert_allclose(q, shifted, atol=1e-7, rtol=1e-7)
        self.assertAlmostEqual(meta["scale"], 7*info["scale"])

    def test_invalid_inputs_and_options(self):
        for x, cfg in ((np.zeros((8, 3)), {}), (sphere(7), {}),
                       (sphere(16), {"beta": -1}), (sphere(16), {"m": 0}),
                       (sphere(16), {"maxiter": 0}), (sphere(16), {"g3r_degree": 2}),
                       (sphere(16), {"c": float("nan")})):
            with self.assertRaises(ValueError):
                orient(x, **cfg)

    def test_prediction_roundtrip(self):
        points = sphere(16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.npz"
            invalid = write_prediction(path, points, 2*points)
            self.assertEqual(invalid, 0)
            np.testing.assert_array_equal(read_points(path), points)
            with np.load(path) as data:
                np.testing.assert_allclose(data["normals"], points, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
