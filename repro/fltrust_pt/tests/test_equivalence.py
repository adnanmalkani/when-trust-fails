"""Equivalence tests against NumPy transcriptions of the MXNet demo formulas. No dataset needed.

Run: .venv/bin/python -m unittest discover -s tests -v
"""
import math
import unittest

import numpy as np
import torch

from fltrust_pt.aggregation import fedavg, fltrust
from fltrust_pt.attacks import trim_attack
from fltrust_pt.data import assign_data, root_class_quota
from fltrust_pt.model import make_cnn, mxnet_xavier_init_


def np_fltrust(cols):
    """Line-by-line NumPy transcription of nd_aggregation.py:14-39 (cols: list of (d,1), server last)."""
    baseline = cols[-1].squeeze()
    cos = [np.dot(baseline, c.squeeze()) / (np.linalg.norm(baseline) + 1e-9) / (np.linalg.norm(c.squeeze()) + 1e-9)
           for c in cols]
    cos = np.maximum(np.stack(cos)[:-1], 0)
    w = cos / (np.sum(cos) + 1e-9)
    new = [cols[i] * w[i] / (np.linalg.norm(cols[i]) + 1e-9) * np.linalg.norm(baseline) for i in range(len(cols) - 1)]
    return np.sum(np.concatenate(new, axis=1), axis=-1)


def np_trim(cols, f, b):
    """NumPy transcription of byzantine.py:7-19 with the random factors b[i] supplied."""
    v = [c.copy() for c in cols]
    t = np.concatenate(v, axis=1)
    mx_, mn = t.max(axis=1).reshape(v[0].shape), t.min(axis=1).reshape(v[0].shape)
    direction = np.sign(np.sum(t, axis=-1, keepdims=True))
    directed = (direction > 0) * mn + (direction < 0) * mx_
    for i in range(f):
        v[i] = directed * ((direction * directed > 0) / b[i] + (direction * directed < 0) * b[i])
    return v


class TestAggregation(unittest.TestCase):
    def test_fltrust_matches_demo(self):
        rng = np.random.RandomState(0)
        n, d = 20, 500
        U = rng.randn(n, d).astype(np.float32)
        U[:5] *= -3                                  # some negative-cosine clients
        g0 = rng.randn(d).astype(np.float32) + U[5:].mean(0)
        ref = np_fltrust([U[i].reshape(-1, 1) for i in range(n)] + [g0.reshape(-1, 1)])
        g, diag = fltrust(torch.from_numpy(U), torch.from_numpy(g0))
        np.testing.assert_allclose(g.numpy(), ref, rtol=1e-4, atol=1e-6)
        self.assertTrue(abs(float(diag['weight'].sum()) - 1) < 1e-5)
        self.assertTrue(((diag['ts'] > 0) == diag['included']).all())

    def test_fltrust_all_negative_gives_zero_update(self):
        g0 = torch.ones(10)
        g, diag = fltrust(-torch.rand(4, 10) - 0.1, g0)
        self.assertEqual(float(g.abs().sum()), 0.0)
        self.assertFalse(diag['included'].any())

    def test_fedavg_weights(self):
        U = torch.eye(3)
        g, diag = fedavg(U, torch.tensor([1, 1, 2]))
        np.testing.assert_allclose(g.numpy(), [0.25, 0.25, 0.5])


class TestTrim(unittest.TestCase):
    def _check(self, with_server):
        rng = np.random.RandomState(1)
        n, d, f = 12, 300, 4
        U = rng.randn(n, d).astype(np.float32)
        g0 = rng.randn(d).astype(np.float32)
        gen = torch.Generator().manual_seed(7)
        out = trim_attack(torch.from_numpy(U), f, server=torch.from_numpy(g0) if with_server else None, generator=gen)
        gen = torch.Generator().manual_seed(7)
        b = [(1. + torch.rand((d,), generator=gen)).numpy().reshape(-1, 1) for _ in range(f)]
        cols = [U[i].reshape(-1, 1) for i in range(n)] + ([g0.reshape(-1, 1)] if with_server else [])
        ref = np.concatenate(np_trim(cols, f, b)[:n], axis=1).T
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-6)
        np.testing.assert_array_equal(out[f:].numpy(), U[f:])  # benign rows untouched

    def test_trim_with_server(self):
        self._check(True)

    def test_trim_without_server(self):
        self._check(False)


class TestModelAndData(unittest.TestCase):
    def test_init_bounds_and_params(self):
        m = mxnet_xavier_init_(make_cnn())
        self.assertEqual(sum(p.numel() for p in m.parameters()), 139960)
        for layer in [x for x in m if isinstance(x, (torch.nn.Conv2d, torch.nn.Linear))]:
            fi, fo = torch.nn.init._calculate_fan_in_and_fan_out(layer.weight)
            s = math.sqrt(4.48 / (fi + fo))
            w, b = layer.weight.detach(), layer.bias.detach()
            self.assertLessEqual(float(w.abs().max()), s)
            self.assertGreater(float(w.abs().max()), 0.9 * s)
            self.assertEqual(float(b.abs().sum()), 0.0)

    def test_root_quota(self):
        self.assertEqual(root_class_quota(100, 0.1), [10] * 10)
        self.assertEqual(root_class_quota(100, 0.5), [5, 50, 6, 5, 6, 5, 6, 5, 6, 6])

    def test_partition_statistics(self):
        labels = np.repeat(np.arange(10), 6000)
        rng = np.random.RandomState(3)
        root, clients, groups = assign_data(labels, 0.5, 100, 100, 0.1, 'stratified', rng)
        self.assertEqual(np.bincount(labels[root], minlength=10).tolist(), [10] * 10)
        allidx = np.concatenate([root] + clients)
        self.assertEqual(len(allidx), 60000)
        self.assertEqual(len(np.unique(allidx)), 60000)        # disjoint, complete
        own = np.mean([np.mean(labels[c] == g) for c, g in zip(clients, groups)])
        self.assertAlmostEqual(own, 0.5, delta=0.02)            # q = 0.5
        root_u, _, _ = assign_data(labels, 0.5, 100, 100, 0.1, 'uniform', np.random.RandomState(3))
        self.assertEqual(len(root_u), 100)
        root_b, _, _ = assign_data(labels, 0.5, 100, 100, 0.6, 'uniform', np.random.RandomState(3))
        self.assertEqual(int(np.sum(labels[root_b] == 1)), 60)


class TestRootLossLogging(unittest.TestCase):
    def test_root_loss_value_and_csv(self):
        import csv
        import tempfile
        from pathlib import Path
        import torch.nn.functional as F
        from fltrust_pt.runlog import RunLogger
        from run_fltrust import root_loss
        torch.manual_seed(0)
        m = mxnet_xavier_init_(make_cnn())
        X, y = torch.rand(100, 1, 28, 28), torch.arange(100) % 10
        with torch.no_grad():
            ref = F.cross_entropy(m(X), y, reduction='sum').item() / 100
        val = root_loss(m, X, y)
        self.assertAlmostEqual(val, ref, places=5)
        with tempfile.TemporaryDirectory() as d:
            log = RunLogger(Path(d), 3, ['weight', 'included', 'norm'])
            diag = {'weight': torch.tensor([.2, .3, .5]), 'included': torch.tensor([True, True, False]),
                    'norm': torch.ones(3), 'root_loss': val}
            log.log_round(1, diag)
            log.close()
            with open(Path(d) / 'root_loss.csv') as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], ['iter', 'root_loss'])
        self.assertEqual(rows[1][0], '1')
        self.assertAlmostEqual(float(rows[1][1]), val, places=5)


if __name__ == '__main__':
    unittest.main()
