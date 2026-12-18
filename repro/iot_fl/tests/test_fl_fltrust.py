"""Phase 2 milestone 2: FLTrust on the FedSGD path."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from iot_fl import data_fl
from iot_fl.aggregation import fltrust
from iot_fl.clients import VmapClientGrads, draw_minibatches, flat_grad
from iot_fl.model import make_mlp
from iot_fl.rng import stream, torch_generator
from iot_fl.selfcheck import fedsgd_selfcheck
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


def np_fltrust(cols):
    """Line-by-line NumPy transcription of the MXNet demo nd_aggregation.py:14-39 (cols: list of (d,1), server last).
    Copied from fltrust_pt/tests/test_equivalence.py @ b216a91."""
    baseline = cols[-1].squeeze()
    cos = [np.dot(baseline, c.squeeze()) / (np.linalg.norm(baseline) + 1e-9) / (np.linalg.norm(c.squeeze()) + 1e-9)
           for c in cols]
    cos = np.maximum(np.stack(cos)[:-1], 0)
    w = cos / (np.sum(cos) + 1e-9)
    new = [cols[i] * w[i] / (np.linalg.norm(cols[i]) + 1e-9) * np.linalg.norm(baseline) for i in range(len(cols) - 1)]
    return np.sum(np.concatenate(new, axis=1), axis=-1)


class TestFLTrustAggregation(unittest.TestCase):
    def test_matches_demo_transcription(self):
        rng = np.random.RandomState(0)
        for n, d in ((1, 50), (5, 200), (20, 500)):
            U = rng.randn(n, d).astype(np.float32)
            U[: n // 4] *= -3
            g0 = rng.randn(d).astype(np.float32) + U[n // 4:].mean(0)
            ref = np_fltrust([U[i].reshape(-1, 1) for i in range(n)] + [g0.reshape(-1, 1)])
            g, diag = fltrust(torch.from_numpy(U), torch.from_numpy(g0))
            np.testing.assert_allclose(g.numpy(), ref, rtol=1e-4, atol=1e-6)
            self.assertAlmostEqual(float(diag['weight'].sum()), 1.0, places=5)
            self.assertTrue(((diag['ts'] > 0) == diag['included']).all())
            np.testing.assert_allclose(diag['ts'].numpy(), np.maximum(diag['cos'].numpy(), 0))

    def test_update_norm_bounded_by_root_norm(self):
        rng = np.random.RandomState(1)
        U = torch.from_numpy(rng.randn(10, 100).astype(np.float32) * 50)
        g0 = torch.from_numpy(rng.randn(100).astype(np.float32))
        g, diag = fltrust(U, g0)
        self.assertLessEqual(float(torch.linalg.vector_norm(g)), float(diag['server_norm']) * (1 + 1e-5))

    def test_all_negative_gives_zero_update(self):
        g, diag = fltrust(-torch.rand(4, 10) - 0.1, torch.ones(10))
        self.assertEqual(float(g.abs().sum()), 0.0)
        self.assertFalse(diag['included'].any())


class TestRootSelfcheck(unittest.TestCase):
    def test_root_gradient_checked(self):
        r = np.random.default_rng(0)
        X = torch.from_numpy(r.normal(size=(400, 12)).astype(np.float32))
        y = torch.from_numpy(r.integers(0, 3, 400))
        model = make_mlp(12, 3, torch_generator(0))
        mb = draw_minibatches(stream(1, 'minibatch'), [np.arange(i * 100, (i + 1) * 100) for i in range(4)], 32)
        res = fedsgd_selfcheck(model, VmapClientGrads(model), X, y, mb, root_idx=torch.arange(300, 400))
        self.assertTrue(res['passed'])
        self.assertIn('root', res)
        g0 = flat_grad(model, list(model.parameters()), X[300:400], y[300:400])
        self.assertEqual(g0.numel(), sum(p.numel() for p in model.parameters()))


class TestFLTrustRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        make_processed(self.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, out):
        import run_fl
        argv = ['--dataset', 'synth', '--task', 'multiclass', '--algorithm', 'fltrust', '--N', '5',
                '--partition', 'dirichlet', '--alpha-dir', '0.3', '--seed', '2', '--rounds', '25', '--lr', '0.5',
                '--eval-every', '25', '--datasets-root', self.tmp, '--out', str(Path(self.tmp) / out)]
        with redirect_stdout(io.StringIO()):
            return run_fl.main(argv)

    def test_end_to_end(self):
        o = self._run('a')
        self.assertTrue(o.name == 'seed2' and o.parent.name.endswith('_root100'))
        for n in ('cos.csv', 'trust.csv', 'weight.csv', 'included.csv', 'norm.csv', 'phase.csv'):
            self.assertEqual(np.loadtxt(o / n, delimiter=',', skiprows=1).shape, (25, 6), n)
        self.assertEqual(np.genfromtxt(o / 'round.csv', delimiter=',', skip_header=1).shape, (25, 8))
        self.assertFalse((o / 'clipped.csv').exists())
        cos = np.loadtxt(o / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
        trust = np.loadtxt(o / 'trust.csv', delimiter=',', skiprows=1)[:, 1:]
        w = np.loadtxt(o / 'weight.csv', delimiter=',', skiprows=1)[:, 1:]
        inc = np.loadtxt(o / 'included.csv', delimiter=',', skiprows=1)[:, 1:]
        np.testing.assert_allclose(trust, np.maximum(cos, 0), atol=1e-7)
        np.testing.assert_array_equal(inc, (trust > 0).astype(float))
        rows_ok = inc.sum(1) > 0
        np.testing.assert_allclose(w[rows_ok].sum(1), 1.0, atol=1e-5)
        rnd = np.genfromtxt(o / 'round.csv', delimiter=',', names=True)
        self.assertTrue(np.all(rnd['root_norm'] > 0))
        np.testing.assert_array_equal(rnd['all_zero_trust'], (inc.sum(1) == 0).astype(float))
        summ = json.loads((o / 'summary.json').read_text())
        self.assertEqual(summ['all_zero_trust_rounds'], int((inc.sum(1) == 0).sum()))
        st = json.loads((o / 'settings.json').read_text())
        self.assertTrue(st['selfcheck']['root']['passed'])
        self.assertEqual(st['root']['class_counts'], [34, 33, 33])
        # round 0 recomputed independently: same init, same first minibatches, same root
        data = data_fl.load('synth', task='multiclass', datasets_root=self.tmp)
        from iot_fl.root import carve_root
        root_pos, _ = carve_root(data.y['train'], 3, 2, size=100)
        model = make_mlp(12, 3, torch_generator(2))
        g0 = flat_grad(model, list(model.parameters()), torch.from_numpy(data.X['train'][root_pos]),
                       torch.from_numpy(data.y['train'][root_pos]))
        self.assertAlmostEqual(float(torch.linalg.vector_norm(g0)), float(rnd['root_norm'][0]), places=5)
        o2 = self._run('b')
        for n in ('cos.csv', 'trust.csv', 'weight.csv', 'norm.csv', 'test.csv'):
            self.assertEqual((o / n).read_bytes(), (o2 / n).read_bytes(), n)


if __name__ == '__main__':
    unittest.main()
