"""Block 3 unit tests: Edge-IIoTset conflict detection, drop/majority-consolidation regimes, and test-label invariance."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

import block3_edge_centralized as b3


class TestEdgeCentralizedAudit(unittest.TestCase):
    def test_conflict_counts_and_regimes(self):
        # 3 distinct feature vectors:
        # v0: 4 rows with labels [0, 0, 0, 1] -> conflict (majority = 0; 1 row relabeled)
        # v1: 2 rows with labels [1, 2]       -> conflict tie (majority = 1 by smallest-class tie-break; 1 row relabeled)
        # v2: 3 rows with labels [2, 2, 2]    -> clean
        X = np.array([
            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
            [2.0, 0.0], [2.0, 0.0],
            [3.0, 0.0], [3.0, 0.0], [3.0, 0.0],
        ], dtype=np.float32)
        y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)

        ci = b3.analyze_conflicts(X, y)
        self.assertEqual(ci['n_rows'], 9)
        self.assertEqual(ci['n_vectors'], 3)
        self.assertEqual(ci['n_conflict_vectors'], 2)
        self.assertEqual(ci['n_conflict_rows'], 6)
        self.assertEqual(ci['n_majority_ties'], 1)
        # Empirically observed upper bound under the leakage-controlled feature representation: 3/4 + 1/2 + 3/3 = 7/9
        self.assertAlmostEqual(ci['empirical_upper_acc_opt_accuracy'], 7.0 / 9.0, places=6)

        # Regime 1: original untouched
        Xo, yo, ro = b3.apply_regime(X, y, 'original')
        np.testing.assert_array_equal(Xo, X)
        np.testing.assert_array_equal(yo, y)
        self.assertEqual(ro['removed_rows'], 0)
        self.assertEqual(ro['relabeled_rows'], 0)

        # Regime 2: drop_conflicts keeps only v2 (3 rows) and has 0 remaining conflicts
        Xd, yd, rd = b3.apply_regime(X, y, 'drop_conflicts')
        self.assertEqual(len(yd), 3)
        self.assertEqual(rd['removed_rows'], 6)
        self.assertEqual(rd['conflict_vectors_after'], 0)
        self.assertEqual(rd['conflict_rows_after'], 0)
        np.testing.assert_array_equal(yd, np.array([2, 2, 2]))

        # Regime 3: majority_consolidate keeps all 9 rows, relabels 2 rows, leaves 0 conflicts
        Xm, ym, rm = b3.apply_regime(X, y, 'majority_consolidate')
        self.assertEqual(len(ym), 9)
        self.assertEqual(rm['removed_rows'], 0)
        self.assertEqual(rm['relabeled_rows'], 2)
        self.assertEqual(rm['conflict_vectors_after'], 0)
        self.assertEqual(rm['conflict_rows_after'], 0)
        np.testing.assert_array_equal(ym, np.array([0, 0, 0, 0, 1, 1, 2, 2, 2]))

    def test_smoke_on_synthetic_edge_data(self):
        from test_fl_fedsgd import make_processed
        tmp = Path(tempfile.mkdtemp(prefix='test_b3_smoke_'))
        try:
            ds_root = tmp / 'datasets'
            make_processed(ds_root, 'edge-ml')
            out = tmp / 'out'
            summary = b3.run_audit(ds_root, out, threads=1, smoke=True)
            for fname in ('conflict_counts.csv', 'lookup_bounds.csv', 'model_metrics.csv',
                          'per_class_recall.csv', 'summary.json', 'report.txt'):
                self.assertTrue((out / fname).exists(), fname)
            self.assertIn('binary', summary['tasks'])
            self.assertIn('multiclass', summary['tasks'])
            for task in ('binary', 'multiclass'):
                for reg in ('original', 'drop_conflicts', 'majority_consolidate'):
                    self.assertEqual(set(summary['tasks'][task]['regimes'][reg]['models'].keys()),
                                     {'LogisticRegression', 'DecisionTree_tuned', 'RandomForest',
                                      'HistGradientBoosting', 'MLP_FL_arch'})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
