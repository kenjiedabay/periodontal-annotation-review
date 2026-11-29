"""Contract tests for BRAR classical comparison helpers."""
import unittest

import numpy as np

import compare_classical as subject


class ClassicalComparisonTests(unittest.TestCase):
    def test_balanced_weights_equalize_class_mass(self):
        labels = np.array([0, 1, 1, 2, 2, 2])
        weights = subject.balanced_weights(labels)
        masses = [weights[labels == level].sum() for level in range(3)]
        self.assertTrue(np.allclose(masses, masses[0]))

    def test_metrics_use_ordered_error(self):
        row = subject.metric_row("test", 1, np.array([0, 1, 2]), np.array([0, 2, 0]), 1.0)
        self.assertAlmostEqual(row["ordinal_mae"], 1.0)
        self.assertEqual(len(row["recall_per_level"]), 3)


if __name__ == "__main__":
    unittest.main()
