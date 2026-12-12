import unittest

import numpy as np

from experiments.practical_impossibility.keyed_world import _key_params, warped_world, world


class TestKeyedWorld(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.random(1000)
        self.y = rng.random(1000)

    def test_deterministic(self):
        h1, b1 = world(self.x, self.y, 12345, 4)
        h2, b2 = world(self.x, self.y, 12345, 4)
        np.testing.assert_array_equal(h1, h2)
        np.testing.assert_array_equal(b1, b2)

    def test_key_sensitivity(self):
        h1, _ = world(self.x, self.y, 1, 4)
        h2, _ = world(self.x, self.y, 2, 4)
        self.assertGreater(float(np.mean(np.abs(h1 - h2))), 0.05)

    def test_range_and_biomes(self):
        h, b = world(self.x, self.y, 999, 4)
        self.assertTrue(np.all(h >= 0.0))
        self.assertTrue(np.all(h <= 1.0))
        self.assertTrue(set(np.unique(b)).issubset({0, 1, 2, 3}))

    def test_scalar_shapes(self):
        h, b = world(0.25, 0.75, 7, 2)
        self.assertEqual(np.ndim(h), 0)
        self.assertEqual(np.ndim(b), 0)

    def test_same_family_across_calls(self):
        h1, _ = world(self.x, self.y, 42, 2)
        h2, _ = world(self.x, self.y, 42, 2)
        self.assertLess(float(np.max(np.abs(h1 - h2))), 1e-12)

    def test_warped_world_key_sensitivity(self):
        h1, _ = warped_world(self.x, self.y, 1, 2)
        h2, _ = warped_world(self.x, self.y, 2, 2)
        self.assertGreater(float(np.mean(np.abs(h1 - h2))), 0.05)
        self.assertTrue(np.all(h1 >= 0.0) and np.all(h1 <= 1.0))

    def test_warp_params_are_bounded(self):
        for key in (0, 1, 12345, (1 << 64) - 1):
            theta, scale, tx, ty = _key_params(key)
            self.assertTrue(0.0 <= theta < 2.0 * np.pi)
            self.assertTrue(0.8 <= scale <= 1.2)
            self.assertTrue(-0.1 <= tx <= 0.1)
            self.assertTrue(-0.1 <= ty <= 0.1)


if __name__ == "__main__":
    unittest.main()
