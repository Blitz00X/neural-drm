import unittest

import numpy as np

from experiments.practical_impossibility.student import RFFStudent, r2_score


class TestStudent(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.random((1500, 2)).astype(np.float32)
        self.y = (
            np.sin(2.0 * np.pi * self.x[:, 0]) * np.cos(2.0 * np.pi * self.x[:, 1])
        ).astype(np.float32)
        self.b = np.zeros(1500, dtype=np.int64)

    def test_smooth_fit(self):
        student = RFFStudent(n_features=512, seed=0).fit(self.x, self.y, self.b)
        pred, biome = student.predict(self.x)
        self.assertGreater(r2_score(self.y, pred), 0.90)
        self.assertEqual(pred.shape, (1500,))
        self.assertEqual(biome.shape, (1500,))
        self.assertTrue(set(np.unique(biome)).issubset({0, 1, 2, 3}))
        self.assertGreater(student.fit_seconds, 0.0)

    def test_deterministic(self):
        s1 = RFFStudent(n_features=256, seed=3).fit(self.x, self.y, self.b)
        s2 = RFFStudent(n_features=256, seed=3).fit(self.x, self.y, self.b)
        p1, b1 = s1.predict(self.x)
        p2, b2 = s2.predict(self.x)
        np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(b1, b2)

    def test_r2_edges(self):
        y = np.linspace(0.0, 1.0, 101)
        self.assertAlmostEqual(r2_score(y, y), 1.0, places=6)
        self.assertLessEqual(r2_score(y, np.full_like(y, y.mean())), 0.0)


if __name__ == "__main__":
    unittest.main()
