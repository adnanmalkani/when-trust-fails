"""Phase 2 milestone 1: FedSGD gradients, FedAvg, self-check, data loading, and an end-to-end fedavg-sgd run on a
synthetic processed folder that passed the real leakage gate."""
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
from iot_fl.aggregation import fedavg
from iot_fl.clients import VmapClientGrads, draw_minibatches, flat_grad, loop_client_grads
from iot_fl.gate import run_gate
from iot_fl.model import make_mlp
from iot_fl.rng import stream, torch_generator
from iot_fl.selfcheck import fedsgd_selfcheck

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


def make_processed(datasets_root, name='synth', seed=0):
    """A small processed folder (3 classes incl. Normal, 12 features) in the v1 layout, gated."""
    r = np.random.default_rng(seed)
    d = Path(datasets_root) / 'processed' / name / 'v1'
    d.mkdir(parents=True)
    for s, n in (('train', 3000), ('val', 300), ('test', 600)):
        y = r.integers(0, 3, n)
        X = (r.normal(size=(n, 12)) + y[:, None] * 0.3).astype(np.float32)
        X[:5] = X[0]  # a few repeated vectors so the unseen subset is a proper subset
        if s == 'test':
            X[:20] = np.load(d / 'X_train.npy')[:20]
        np.save(d / f'X_{s}.npy', X)
        np.save(d / f'y_mc_{s}.npy', y.astype(np.int64))
        np.save(d / f'y_bin_{s}.npy', (y != 0).astype(np.int64))
        np.save(d / f'idx_{s}.npy', np.arange(n))
    (d / 'feature_names.json').write_text(json.dumps(['f{}'.format(i) for i in range(12)]))
    (d / 'class_names.json').write_text(json.dumps(['Normal', 'a', 'b']))
    (d / 'feature_groups.json').write_text(json.dumps({'f{}'.format(i): [i] for i in range(12)}))
    run_gate(d, reference=False, log=lambda *a: None)
    return d


class TestFedSGD(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.X = torch.from_numpy(r.normal(size=(400, 12)).astype(np.float32))
        self.y = torch.from_numpy(r.integers(0, 3, 400))
        self.model = make_mlp(12, 3, torch_generator(0))
        self.clients = [np.arange(i * 100, (i + 1) * 100) for i in range(4)]

    def test_minibatches_without_replacement_and_deterministic(self):
        mb = draw_minibatches(stream(1, 'minibatch'), self.clients, 32)
        self.assertEqual(tuple(mb.shape), (4, 32))
        for i, row in enumerate(mb.numpy()):
            self.assertEqual(len(set(row)), 32)
            self.assertTrue(set(row) <= set(self.clients[i]))
        self.assertTrue(torch.equal(mb, draw_minibatches(stream(1, 'minibatch'), self.clients, 32)))

    def test_vmap_equals_loop_equals_float64(self):
        mb = draw_minibatches(stream(1, 'minibatch'), self.clients, 32)
        p = list(self.model.parameters())
        U_loop = loop_client_grads(self.model, p, self.X, self.y, mb)
        U_vmap = VmapClientGrads(self.model)(self.X, self.y, mb)
        torch.testing.assert_close(U_vmap, U_loop, rtol=1e-5, atol=1e-7)
        res = fedsgd_selfcheck(self.model, VmapClientGrads(self.model), self.X, self.y, mb)
        self.assertTrue(res['passed'])
        self.assertLess(res['total_rel_l2'], 1e-5)

    def test_mean_reduction(self):
        p = list(self.model.parameters())
        g = flat_grad(self.model, p, self.X[:10], self.y[:10])
        g_sum = torch.cat([t.reshape(-1) for t in torch.autograd.grad(
            torch.nn.functional.cross_entropy(self.model(self.X[:10]), self.y[:10], reduction='sum'), p)])
        torch.testing.assert_close(g * 10, g_sum)

    def test_selfcheck_catches_wrong_gradients(self):
        mb = draw_minibatches(stream(1, 'minibatch'), self.clients, 32)
        good = VmapClientGrads(self.model)
        with self.assertRaisesRegex(RuntimeError, 'self-check failed'):
            fedsgd_selfcheck(self.model, lambda X, y, m: good(X, y, m) * 1.01, self.X, self.y, mb)

    def test_fedavg_weights(self):
        U = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        g, diag = fedavg(U, torch.tensor([1.0, 1.0, 2.0]))
        torch.testing.assert_close(g, torch.tensor([0.75, 0.75]))
        torch.testing.assert_close(diag['weight'], torch.tensor([0.25, 0.25, 0.5]))


class TestDataAndRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.d = make_processed(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_load_tasks_and_unseen_subset(self):
        data = data_fl.load('synth', task='multiclass', datasets_root=self.tmp)
        self.assertEqual(data.class_names, ['Normal', 'a', 'b'])
        self.assertEqual(data.normal_idx, 0)
        self.assertEqual(int((~data.unseen_test).sum()), 20)
        b = data_fl.load('synth', task='binary', datasets_root=self.tmp)
        self.assertEqual(b.class_names, ['Normal', 'Attack'])
        np.testing.assert_array_equal(b.y['test'], (b.y_mc['test'] != 0).astype(np.int64))

    def test_tampered_data_refused(self):
        np.save(self.d / 'X_test.npy', np.load(self.d / 'X_test.npy') + 1)
        with self.assertRaisesRegex(RuntimeError, 'changed since the gate ran'):
            data_fl.load('synth', task='multiclass', datasets_root=self.tmp)

    def _run(self, *extra, out='out'):
        import run_fl
        argv = ['--dataset', 'synth', '--task', 'multiclass', '--algorithm', 'fedavg-sgd', '--N', '5',
                '--partition', 'dirichlet', '--alpha-dir', '0.5', '--seed', '1', '--rounds', '30', '--lr', '0.5',
                '--eval-every', '10', '--datasets-root', self.tmp, '--out', str(Path(self.tmp) / out), *extra]
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')
        with redirect_stdout(io.StringIO()):
            return run_fl.main(argv)

    def test_end_to_end_files_determinism_overwrite(self):
        import run_fl
        run_fl.data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')
        o1 = self._run(out='a')
        names = {'settings.json', 'clients.csv', 'weight.csv', 'included.csv', 'norm.csv', 'phase.csv', 'round.csv',
                 'test.csv', 'summary.json'}
        self.assertEqual({p.name for p in o1.iterdir()}, names)
        self.assertGreaterEqual((o1 / 'summary.json').stat().st_mtime_ns, max(
            (o1 / n).stat().st_mtime_ns for n in names - {'summary.json'}))
        norm = np.loadtxt(o1 / 'norm.csv', delimiter=',', skiprows=1)
        self.assertEqual(norm.shape, (30, 6))
        test_rows = (o1 / 'test.csv').read_text().splitlines()
        self.assertEqual(len(test_rows), 1 + 3 * 3)  # header + 3 evaluations x (val, test, test_unseen)
        st = json.loads((o1 / 'settings.json').read_text())
        self.assertTrue(st['selfcheck']['passed'])
        self.assertEqual(st['root']['size'], 100)
        self.assertEqual(sum(st['partition']['sizes']) + 100, 3000)
        self.assertIn('platform', st['provenance'])
        self.assertEqual(st['provenance']['seed'], 1)
        summ = json.loads((o1 / 'summary.json').read_text())
        self.assertEqual(summ['final']['round'], 30)
        self.assertIn('best_on_validation', summ)
        # same seed, separate output tree: byte-identical logs (wall time excluded)
        o2 = self._run(out='b')
        for n in ('weight.csv', 'included.csv', 'norm.csv', 'phase.csv', 'test.csv', 'clients.csv'):
            self.assertEqual((o1 / n).read_bytes(), (o2 / n).read_bytes(), n)
        with self.assertRaises(SystemExit):
            self._run(out='a')
        self._run('--overwrite', out='a')


if __name__ == '__main__':
    unittest.main()
