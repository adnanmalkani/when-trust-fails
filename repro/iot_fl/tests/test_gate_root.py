"""Unit tests for the leakage gate, the root carve-out, the NNPACK guard, and the real dataset headers."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import iot_fl
from iot_fl.gate import check_gate, run_gate
from iot_fl.preprocess import check_coverage
from iot_fl.root import carve_root, root_quota
from iot_fl.specs import SPECS

DATASETS = Path(__file__).resolve().parents[2] / 'datasets'


def write_processed(d, leaky=True, seed=0):
    """Synthetic processed folder: 3 classes; feature 0 = the class id plus tiny noise when leaky; others noise."""
    r = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    for s, n in (('train', 900), ('val', 100), ('test', 300)):
        y = r.integers(0, 3, size=n)
        X = r.normal(size=(n, 4)).astype(np.float32)
        if leaky:
            X[:, 0] = y + r.normal(scale=0.01, size=n)
        X[:, 2] = (r.random(n) < 0.5)  # one-hot pair, uninformative
        X[:, 3] = 1 - X[:, 2]
        np.save(d / f'X_{s}.npy', X)
        np.save(d / f'y_mc_{s}.npy', y.astype(np.int64))
        np.save(d / f'y_bin_{s}.npy', (y != 0).astype(np.int64))
        np.save(d / f'idx_{s}.npy', np.arange(n))
    (d / 'feature_names.json').write_text(json.dumps(['leak', 'noise', 'cat=a', 'cat=b']))
    (d / 'class_names.json').write_text(json.dumps(['Normal', 'A', 'B']))
    (d / 'feature_groups.json').write_text(json.dumps({'leak': [0], 'noise': [1], 'cat': [2, 3]}))


class TestGate(unittest.TestCase):
    def test_leaky_feature_flagged_and_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_processed(d, leaky=True)
            rep, st = run_gate(d, reference=False, log=lambda *a: None)
            self.assertEqual(st['flagged'], ['leak'])
            self.assertFalse(st['passed'])
            self.assertIn('cat', set(rep['unit']))  # group unit tested
            with self.assertRaisesRegex(RuntimeError, 'without review'):
                check_gate(d)
            st['reviewed'] = {'leak': 'reviewed: synthetic test'}
            (d / 'gate_status.json').write_text(json.dumps(st))
            check_gate(d)
            _, st2 = run_gate(d, reference=False, log=lambda *a: None)  # same data: review kept
            self.assertTrue(st2['passed'])
            np.save(d / 'X_test.npy', np.load(d / 'X_test.npy') + 1)
            with self.assertRaisesRegex(RuntimeError, 'changed since the gate ran'):
                check_gate(d)

    def test_clean_data_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_processed(d, leaky=False)
            _, st = run_gate(d, reference=True, log=lambda *a: None)
            self.assertEqual(st['flagged'], [])
            self.assertTrue(st['passed'])
            check_gate(d)
            self.assertIn('logreg_all_features', json.loads((d / 'gate_reference.json').read_text())['mc'])

    def test_missing_status_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_processed(Path(tmp))
            with self.assertRaisesRegex(RuntimeError, 'no gate_status'):
                check_gate(tmp)


class TestRoot(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(np.arange(15), [300] * 13 + [50, 40])

    def test_disjoint_complete_quota_deterministic(self):
        root, pool = carve_root(self.y, 15, seed=1, size=100)
        self.assertEqual(len(root), 100)
        self.assertEqual(len(np.intersect1d(root, pool)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([root, pool])), np.arange(len(self.y)))
        counts = np.bincount(self.y[root], minlength=15)
        self.assertTrue(set(counts) <= {6, 7})
        self.assertEqual((counts == 7).sum(), 10)
        np.testing.assert_array_equal(root, carve_root(self.y, 15, seed=1, size=100)[0])
        self.assertFalse(np.array_equal(root, carve_root(self.y, 15, seed=2, size=100)[0]))

    def test_bias_and_too_small_class(self):
        q = root_quota(15, 100, np.random.default_rng(0), bias_class=0, p=0.6)
        self.assertEqual(q[0], 60)
        self.assertEqual(q.sum(), 100)
        with self.assertRaisesRegex(ValueError, 'root quota'):
            carve_root(self.y, 15, seed=1, size=1000)


class TestNnpack(unittest.TestCase):
    def test_nnpack_off(self):
        self.assertFalse(iot_fl.nnpack_enabled())


class TestRealHeaders(unittest.TestCase):
    def test_specs_cover_real_headers(self):
        found = 0
        for spec in SPECS.values():
            path = DATASETS / spec.path
            if not path.exists():
                continue
            found += 1
            cols = pd.read_csv(path, nrows=0, **{k: v for k, v in spec.read_kwargs.items() if k != 'low_memory'}).columns
            check_coverage(spec, cols)
        if not found:
            self.skipTest('no raw dataset files under ../datasets')


if __name__ == '__main__':
    unittest.main()
