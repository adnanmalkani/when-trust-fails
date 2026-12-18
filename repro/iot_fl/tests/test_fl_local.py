"""Phase 2 milestone 3: local-epoch training (vmap lock-step with masking) and fedavg-local."""
import copy
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

from iot_fl import data_fl
from iot_fl.local import VmapLocalTrainer, clip_updates, epoch_orders, loop_local_train
from iot_fl.model import make_mlp
from iot_fl.rng import stream, torch_generator
from iot_fl.selfcheck import local_selfcheck
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestLocalTraining(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.X = torch.from_numpy(r.normal(size=(600, 12)).astype(np.float32))
        self.y = torch.from_numpy(r.integers(0, 3, 600))
        self.model = make_mlp(12, 3, torch_generator(0))
        sizes = [3, 32, 70, 101, 200]                   # 1, 1, 3, 4, 7 steps of batch 32; short last batches
        cuts = np.cumsum([0] + sizes)
        self.clients = [np.arange(cuts[i], cuts[i + 1]) for i in range(len(sizes))]
        w0 = parameters_to_vector(self.model.parameters()).detach()
        self.start = torch.stack([w0 + 0.01 * k for k in range(len(sizes))])   # different start per client (RFFL)

    def test_epoch_orders_are_permutations_and_deterministic(self):
        o = epoch_orders(stream(1, 'minibatch'), self.clients, 2)
        for c, per_epoch in zip(self.clients, o):
            self.assertEqual(len(per_epoch), 2)
            for order in per_epoch:
                self.assertEqual(sorted(order.tolist()), c.tolist())
        o2 = epoch_orders(stream(1, 'minibatch'), self.clients, 2)
        for a, b in zip(o, o2):
            for x, z in zip(a, b):
                np.testing.assert_array_equal(x, z)

    def test_vmap_equals_loop_and_float64(self):
        orders = epoch_orders(stream(1, 'minibatch'), self.clients, 2)
        args = (self.X, self.y, orders, 32, 0.3, 0.977, 4)
        W_vmap = VmapLocalTrainer(self.model)(self.start, *args)
        W_loop = loop_local_train(lambda: copy.deepcopy(self.model), self.start, *args)
        torch.testing.assert_close(W_vmap, W_loop, rtol=1e-5, atol=1e-6)
        m64 = copy.deepcopy(self.model).double()
        W64 = loop_local_train(lambda: copy.deepcopy(m64), self.start.double(), self.X.double(), self.y, orders, 32, 0.3,
                               0.977, 4)
        d32, d64 = (W_vmap - self.start).double(), W64 - self.start.double()
        self.assertLess(float((d32 - d64).norm() / d64.norm()), 1e-5)

    def test_single_step_is_decayed_sgd(self):
        c = [np.arange(0, 32)]
        orders = [[c[0]]]
        start = self.start[:1]
        W = VmapLocalTrainer(self.model)(start, self.X, self.y, orders, 32, 0.5, 0.9, 3)
        m = copy.deepcopy(self.model)
        from torch.nn.utils import vector_to_parameters
        vector_to_parameters(start[0].clone(), m.parameters())
        g = torch.autograd.grad(F.cross_entropy(m(self.X[:32]), self.y[:32]), list(m.parameters()))
        expected = start[0] - 0.5 * 0.9 ** 3 * torch.cat([t.reshape(-1) for t in g])
        torch.testing.assert_close(W[0], expected, rtol=1e-5, atol=1e-7)

    def test_short_batch_uses_mean_over_real_rows(self):
        orders = [[np.arange(0, 3)]]                     # 3 real rows padded to 32
        W = VmapLocalTrainer(self.model)(self.start[:1], self.X, self.y, orders, 32, 0.5, 1.0, 0)
        W_ref = loop_local_train(lambda: copy.deepcopy(self.model), self.start[:1], self.X, self.y, orders, 32, 0.5, 1.0, 0)
        torch.testing.assert_close(W, W_ref, rtol=1e-5, atol=1e-7)

    def test_clip_is_rffl_formula(self):
        d = torch.tensor([[3.0, 4.0], [0.3, 0.4], [0.0, 0.0]])
        c, norms, over = clip_updates(d, 1.0)
        torch.testing.assert_close(norms, torch.tensor([5.0, 0.5, 0.0]))
        self.assertEqual(over.tolist(), [True, False, False])
        torch.testing.assert_close(c[0], d[0] * (1.0 / (5.0 + 1e-7)))   # RFFL: Gamma * Delta / (|Delta| + 1e-7)
        torch.testing.assert_close(c[1:], d[1:])
        c2, _, over2 = clip_updates(d, None)
        torch.testing.assert_close(c2, d)
        self.assertFalse(over2.any())

    def test_local_selfcheck_passes_and_catches(self):
        trainer = VmapLocalTrainer(self.model)
        res = local_selfcheck(self.model, trainer, self.X, self.y, self.clients[2:], 32, 0.3, 0.977)
        self.assertTrue(res['passed'])
        self.assertLess(res['total_rel_l2'], 1e-5)
        self.assertEqual(res['local']['steps_per_client'], [3, 2, 1])

        def bad(start, *a):
            return start + (trainer(start, *a) - start) * 1.01
        with self.assertRaisesRegex(RuntimeError, 'local-training self-check failed'):
            local_selfcheck(self.model, bad, self.X, self.y, self.clients[2:], 32, 0.3, 0.977)


class TestFedAvgLocalRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        make_processed(self.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, out, *extra, seed='1', clip=('--clip', '0.5')):
        import run_fl
        argv = ['--dataset', 'synth', '--task', 'multiclass', '--algorithm', 'fedavg-local', '--N', '4',
                '--partition', 'dirichlet', '--alpha-dir', '0.5', '--seed', seed, '--rounds', '4', '--lr', '0.2',
                '--E', '1', '--eval-every', '2', *clip, '--datasets-root', self.tmp, '--out', str(Path(self.tmp) / out),
                *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_argument_rules(self):
        with self.assertRaises(SystemExit):
            self._run('x', clip=())                                  # local needs --clip
        with self.assertRaises(SystemExit):
            self._run('x', clip=('--clip', 'none'))                  # none only at seed 0
        o = self._run('x', seed='0', clip=('--clip', 'none'))        # tuning run
        self.assertTrue(o.parent.name.endswith('_clipnone'))
        import run_fl
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            run_fl.parse(['--dataset', 'synth', '--algorithm', 'fedavg-sgd', '--N', '4', '--partition', 'iid',
                          '--seed', '1', '--rounds', '2', '--lr', '0.1', '--E', '1'])

    def test_end_to_end(self):
        o = self._run('a')
        self.assertTrue(o.parent.name.startswith('lr0.2_b32_E1_T4_clip0.5'))
        for n in ('weight.csv', 'included.csv', 'norm.csv', 'clipped.csv', 'phase.csv'):
            self.assertEqual(np.loadtxt(o / n, delimiter=',', skiprows=1).shape, (4, 5), n)
        clipped = np.loadtxt(o / 'clipped.csv', delimiter=',', skiprows=1)[:, 1:]
        norms = np.loadtxt(o / 'norm.csv', delimiter=',', skiprows=1)[:, 1:]
        np.testing.assert_array_equal(clipped, (norms + 1e-7 > 0.5).astype(float))
        rnd = np.genfromtxt(o / 'round.csv', delimiter=',', names=True)
        np.testing.assert_array_equal(rnd['n_clipped'], clipped.sum(1))
        self.assertTrue(np.all(rnd['update_norm'] <= 0.5 + 1e-5))     # weighted mean of updates clipped to 0.5
        st = json.loads((o / 'settings.json').read_text())
        self.assertTrue(st['selfcheck']['passed'])
        self.assertIn('local', st['selfcheck'])
        self.assertEqual(st['clip'], 0.5)
        o2 = self._run('b')
        for n in ('norm.csv', 'clipped.csv', 'weight.csv', 'test.csv'):
            self.assertEqual((o / n).read_bytes(), (o2 / n).read_bytes(), n)


if __name__ == '__main__':
    unittest.main()
