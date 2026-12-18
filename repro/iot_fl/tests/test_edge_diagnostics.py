"""Task 4 unit tests: prevalence-proportional stratified roots (100/250/500), inverse-frequency class-weighted CE
(including VmapLocalTrainer short-batch cw[t] < 1 and empty padded-batch zero-sum guard), float64 selfcheck parity,
training-only weight provenance, fltrust_diag.csv logging, pairing, and task4-edge-fltrust grid."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iot_fl import data_fl
from iot_fl.attack_metrics import paired_tier2
from iot_fl.clients import VmapClientGrads, draw_minibatches
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS
from iot_fl.local import VmapLocalTrainer, loop_local_train
from iot_fl.model import make_mlp
from iot_fl.rng import stream, torch_generator
from iot_fl.root import carve_root
from iot_fl.selfcheck import fedsgd_selfcheck, local_selfcheck
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestStratifiedRootAndClassWeightPrimitives(unittest.TestCase):
    def test_stratified_root_sizes_100_250_500_and_strict_disjointness(self):
        # Imbalanced binary train labels (~15.48% class 0, ~84.52% class 1, matching Edge-ML)
        n_total = 2000
        n0 = 310
        y_train = np.array([0] * n0 + [1] * (n_total - n0), dtype=np.int64)
        for sz in (100, 250, 500):
            rpos, ppos = carve_root(y_train, 2, seed=1, size=sz, mode='stratified')
            self.assertEqual(len(rpos), sz)
            self.assertEqual(len(ppos), n_total - sz)
            self.assertEqual(len(np.intersect1d(rpos, ppos)), 0)
            np.testing.assert_array_equal(np.union1d(rpos, ppos), np.arange(n_total))
            rc = np.bincount(y_train[rpos], minlength=2)
            # Matches train prevalence within 1 row
            self.assertAlmostEqual(rc[0] / sz, n0 / n_total, delta=1.0 / sz)
            self.assertEqual(int(rc.sum()), sz)
            # Deterministic
            rpos2, ppos2 = carve_root(y_train, 2, seed=1, size=sz, mode='stratified')
            np.testing.assert_array_equal(rpos, rpos2)
            np.testing.assert_array_equal(ppos, ppos2)
        # Balanced mode stays equal per class
        rb, _ = carve_root(y_train, 2, seed=1, size=100, mode='balanced')
        self.assertEqual(np.bincount(y_train[rb], minlength=2).tolist(), [50, 50])

    def test_vmap_local_weighted_ce_short_batch_and_padded_zero_guard(self):
        """Check 1: VmapLocalTrainer normalizes by eff_w.sum() with a safe zero-sum guard for padded batches, matching
        PyTorch F.cross_entropy(..., weight=cw, reduction='mean') even on a 1-sample short batch where cw[t] < 1."""
        gen = torch.Generator().manual_seed(11)
        X = torch.randn((80, 6), generator=gen)
        # Ensure index 32 (the 1-sample remainder of client 0's 33-row order) has class 1 with cw[1] = 0.59 < 1.0
        y = torch.zeros(80, dtype=torch.long)
        y[10:] = 1
        cw = torch.tensor([3.23, 0.59], dtype=torch.float32)
        model = make_mlp(6, 2, torch_generator(3))
        vmap_tr = VmapLocalTrainer(model, class_weight=cw)
        # Client 0: 33 rows (32 + 1-sample short batch of class 1 -> eff_w.sum() = 0.59 < 1.0)
        # Client 1: 10 rows (masked/empty on step 2 -> eff_w.sum() = 0.0 -> zero-sum guard exercised)
        orders = [[np.arange(0, 33)], [np.arange(40, 50)]]
        from torch.nn.utils import parameters_to_vector
        w0 = parameters_to_vector(model.parameters()).detach()
        start = w0.unsqueeze(0).repeat(2, 1)
        W_vmap = vmap_tr(start, X, y, orders, B=32, lr=0.2, lr_decay=0.977, epoch0=0)
        W_loop64 = loop_local_train(lambda: make_mlp(6, 2, torch_generator(3)).double(),
                                    start.double(), X.double(), y, orders, B=32, lr=0.2, lr_decay=0.977, epoch0=0,
                                    class_weight=cw.double())
        self.assertTrue(torch.isfinite(W_vmap).all())
        torch.testing.assert_close(W_vmap - start, (W_loop64 - start.double()).float(), atol=1e-5, rtol=1e-4)

    def test_class_weighted_float64_selfcheck_fedsgd_and_local(self):
        gen = torch.Generator().manual_seed(5)
        X = torch.randn((200, 6), generator=gen)
        y = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(170, dtype=torch.long)])
        cw = torch.tensor([200 / (2 * 30), 200 / (2 * 170)], dtype=torch.float32)
        model = make_mlp(6, 2, torch_generator(2))
        # FedSGD (clients + root)
        grads = VmapClientGrads(model, class_weight=cw)
        client_idx = [np.arange(0, 60), np.arange(60, 120), np.arange(120, 170)]
        mb = draw_minibatches(stream(2, 'minibatch'), client_idx, 16)
        root_t = torch.arange(170, 200)
        res_sgd = fedsgd_selfcheck(model, grads, X, y, mb, root_idx=root_t, class_weight=cw)
        self.assertTrue(res_sgd['passed'])
        # Unweighted grad_fn against weighted reference must FAIL selfcheck
        bad_grads = VmapClientGrads(model, class_weight=None)
        with self.assertRaises(RuntimeError):
            fedsgd_selfcheck(model, bad_grads, X, y, mb, root_idx=root_t, class_weight=cw)
        # Local (clients + root)
        tr = VmapLocalTrainer(model, class_weight=cw)
        res_loc = local_selfcheck(model, tr, X, y, client_idx, 16, 0.2, 0.977,
                                  root_idx=np.arange(170, 200), root_B=16, class_weight=cw)
        self.assertTrue(res_loc['passed'])
        bad_tr = VmapLocalTrainer(model, class_weight=None)
        with self.assertRaises(RuntimeError):
            local_selfcheck(model, bad_tr, X, y, client_idx, 16, 0.2, 0.977,
                            root_idx=np.arange(170, 200), root_B=16, class_weight=cw)


class TestTask4EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, *extra, alg='fltrust', rounds='8'):
        import run_fl
        argv = ['--dataset', 'synth', '--task', 'binary', '--algorithm', alg, '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', rounds, '--lr', '0.2', '--eval-every', '4',
                '--target-class', 'b', '--datasets-root', self.tmp, '--out', str(Path(self.tmp) / out), *extra]
        if alg == 'fltrust-local':
            argv += ['--E', '1']
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_stratified_root_class_weights_logging_and_test_invariance(self):
        cln = self._run('cln', '--root-mode', 'stratified', '--root-size', '120', '--class-weights', 'inverse')
        att = self._run('att', '--root-mode', 'stratified', '--root-size', '120', '--class-weights', 'inverse',
                        '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous')
        self.assertIn('_root120_rm-stratified_cw-inv', str(cln))
        st = json.loads((att / 'settings.json').read_text())
        self.assertTrue(st['selfcheck']['passed'])
        self.assertEqual(st['root']['mode'], 'stratified')
        self.assertEqual(st['root']['size'], 120)
        # Verify class weights match training client pool exactly
        pool_cnt = np.array(st['client_pool_class_counts'], dtype=float)
        expected_cw = pool_cnt.sum() / (len(pool_cnt) * pool_cnt)
        np.testing.assert_allclose(st['class_weight_values'], expected_cw, rtol=1e-7)

        # Verify fltrust_diag.csv matches cos.csv (raw pre-ReLU), trust.csv (post-ReLU), and round.csv
        cos = np.loadtxt(att / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
        trust = np.loadtxt(att / 'trust.csv', delimiter=',', skiprows=1)[:, 1:]
        rnd = pd.read_csv(att / 'round.csv')
        diag = pd.read_csv(att / 'fltrust_diag.csv')
        mal = st['attack_info']['attackers'][0]
        hon = [c for c in range(4) if c != mal]
        np.testing.assert_allclose(trust, np.maximum(cos, 0.0), atol=1e-7)
        np.testing.assert_allclose(diag['mean_cos'], cos.mean(1), atol=1e-6)
        np.testing.assert_allclose(diag['median_cos'], np.median(cos, axis=1), atol=1e-6)
        np.testing.assert_allclose(diag['frac_neg_cos'], (cos < 0).mean(1), atol=1e-6)
        np.testing.assert_allclose(diag['frac_zero_trust'], (trust <= 0).mean(1), atol=1e-6)
        np.testing.assert_allclose(diag['honest_mean_cos'], cos[:, hon].mean(1), atol=1e-6)
        np.testing.assert_allclose(diag['honest_frac_neg_cos'], (cos[:, hon] < 0).mean(1), atol=1e-6)
        np.testing.assert_allclose(diag['root_norm'], rnd['root_norm'], atol=1e-6)

        # Verify paired_tier2 accepts matching root_mode/class_weights and rejects mismatched
        p = paired_tier2(att, cln)
        self.assertIn('final', p['damage'])
        cln_bal = self._run('cln-bal', '--root-mode', 'balanced', '--root-size', '120', '--class-weights', 'inverse')
        with self.assertRaises(ValueError):
            paired_tier2(att, cln_bal)
        cln_unw = self._run('cln-unw', '--root-mode', 'stratified', '--root-size', '120', '--class-weights', 'none')
        with self.assertRaises(ValueError):
            paired_tier2(att, cln_unw)

        # Verify training weights and training trajectory never depend on y_test or y_val
        tmp2 = tempfile.mkdtemp()
        try:
            shutil.copytree(Path(self.tmp) / 'processed', Path(tmp2) / 'processed')
            # Mutate y_bin_test and y_bin_val (updating gate hash would fail check_gate, so test via data_fl.load mock)
            import run_fl
            orig_load = data_fl.load

            def load_mutated(*args, **kwargs):
                d = orig_load(*args, **kwargs)
                d.y['val'] = np.zeros_like(d.y['val'])
                d.y['test'] = np.zeros_like(d.y['test'])
                return d

            from unittest import mock
            with mock.patch.object(data_fl, 'load', side_effect=load_mutated):
                cln_mut = self._run('cln-mut', '--root-mode', 'stratified', '--root-size', '120',
                                    '--class-weights', 'inverse')
            for fn in ('cos.csv', 'trust.csv', 'weight.csv', 'fltrust_diag.csv'):
                self.assertEqual((cln / fn).read_bytes(), (cln_mut / fn).read_bytes(), fn)
        finally:
            shutil.rmtree(tmp2)

    def test_fltrust_local_class_weighted_and_task4_grid(self):
        o = self._run('ftl-cw', '--root-mode', 'stratified', '--class-weights', 'inverse',
                      alg='fltrust-local', rounds='4')
        self.assertTrue((o / 'fltrust_diag.csv').exists())
        st = json.loads((o / 'settings.json').read_text())
        self.assertTrue(st['selfcheck']['passed'])
        self.assertIn('root', st['selfcheck'])

        jobs = GRIDS['task4-edge-fltrust']([1, 2, 3, 4, 5])
        dirs = [job_dir(j)[0] for j in jobs]
        self.assertEqual(len(jobs), 350)
        self.assertEqual(len(set(dirs)), 350)


if __name__ == '__main__':
    unittest.main()
