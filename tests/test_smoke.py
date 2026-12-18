"""Smoke tests for the desensitized demo modules."""
import unittest

import numpy as np

from src.two_pool_model import Params, metrics, simulate
from src.topology_scan import classify


class SmokeTest(unittest.TestCase):
    def test_two_pool_step_is_finite(self):
        t, S, sol = simulate("step", Params(), 96.0, 600)
        self.assertEqual(sol.shape, (600, 5))
        self.assertTrue(np.isfinite(sol).all())
        self.assertGreater(sol[:, 1].max(), 0.0)
        self.assertGreater(sol[:, 2][-1], 0.0)

    def test_two_pool_metrics(self):
        t, S, sol = simulate("step", Params(), 96.0, 600)
        m = metrics(t, sol)
        self.assertGreater(m["A_peak"], 0.0)
        self.assertGreater(m["t_peak"], 0.0)
        self.assertTrue(0.0 <= m["A_retention"] <= 1.0)

    def test_classify_shapes(self):
        ones = np.ones(200)
        self.assertEqual(classify(ones)[0], 0)                # sustained
        decay = np.linspace(1.0, 0.0, 200)
        self.assertEqual(classify(decay)[0], 2)               # transient
        adapt = np.linspace(1.0, 0.4, 200)
        self.assertEqual(classify(adapt)[0], 1)               # adapting


if __name__ == "__main__":
    unittest.main()
