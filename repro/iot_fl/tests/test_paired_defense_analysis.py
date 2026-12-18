"""Unit tests for paired_defense_analysis.py (cluster-aware hierarchical bootstrap vs flat i.i.d. bootstrap)."""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import paired_defense_analysis as pda


class TestPairedDefenseBootstrap(unittest.TestCase):
    def test_cluster_bootstrap_wider_under_positive_icc(self):
        # 10 clusters x 5 seeds with zero within-cluster variance and strong between-cluster variance
        cluster_means = np.linspace(-5.0, 5.0, 10)
        mat = np.repeat(cluster_means[:, None], 5, axis=1)
        iid_lo, iid_hi = pda.iid_bootstrap_ci(mat.ravel(), n_boot=4000, seed=42)
        cls_lo, cls_hi = pda.cluster_bootstrap_ci(mat, n_boot=4000, seed=42)
        self.assertGreater(cls_hi - cls_lo, 1.5 * (iid_hi - iid_lo))

    def test_cluster_bootstrap_deterministic_and_bounds(self):
        mat = np.array([
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 2.5, 3.0, 3.5, 4.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        ])
        ci1 = pda.cluster_bootstrap_ci(mat, n_boot=2000, seed=7)
        ci2 = pda.cluster_bootstrap_ci(mat, n_boot=2000, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertGreaterEqual(ci1[0], 0.0)
        self.assertLessEqual(ci1[1], 5.0)
        self.assertLess(ci1[0], ci1[1])


if __name__ == '__main__':
    unittest.main()
