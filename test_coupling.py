"""Numerical checks for the three MNIST pairing methods."""

import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from coupling import hungarian_assignment, pair_images, sinkhorn_plan


class CouplingTests(unittest.TestCase):
    def test_hungarian_matches_scipy(self):
        rng = np.random.default_rng(42)
        for n in (1, 8, 128):
            cost = rng.random((n, n))
            rows, optimal = linear_sum_assignment(cost)
            chosen = hungarian_assignment(cost)
            np.testing.assert_array_equal(np.sort(chosen), rows)
            self.assertAlmostEqual(cost[rows, chosen].sum(), cost[rows, optimal].sum())

    def test_uniform_sinkhorn_marginals(self):
        cost = np.random.default_rng(42).random((128, 128))
        plan = sinkhorn_plan(cost)
        self.assertTrue((plan >= 0).all())
        for axis in (0, 1):
            np.testing.assert_allclose(plan.sum(axis=axis), 1 / len(cost), rtol=1e-8)

    def test_target_order(self):
        images = np.array([0.0, 0.1, 0.2]).reshape(3, 1, 1, 1)
        noise = images[[2, 0, 1]]
        paired = pair_images(noise, images, "Hungarian", np.random.default_rng(42))
        np.testing.assert_array_equal(noise, paired)

    def test_seeded_draws(self):
        rng = np.random.default_rng(42)
        images = rng.uniform(-1, 1, (128, 1, 28, 28))
        noise = rng.standard_normal(images.shape)
        for method in ("Random", "Sinkhorn"):
            first = pair_images(noise, images, method, np.random.default_rng(44))
            second = pair_images(noise, images, method, np.random.default_rng(44))
            np.testing.assert_array_equal(first, second)
            self.assertTrue(np.isin(first[:, 0, 0, 0], images[:, 0, 0, 0]).all())


if __name__ == "__main__":
    unittest.main()
