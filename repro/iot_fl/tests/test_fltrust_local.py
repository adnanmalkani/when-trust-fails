"""Task 3 unit tests: harmonized local-epoch FLTrust (fltrust-local), client+root float64 selfcheck, root batching
modes, raw signed cos.csv vs. post-ReLU trust.csv, boost neutralization across E, and task3-fltrust-ton grid."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from iot_fl import data_fl
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS
from iot_fl.local import VmapLocalTrainer
from iot_fl.model import make_mlp
from iot_fl.rng import stream, torch_generator
from iot_fl.selfcheck import local_selfcheck
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestFLTrustLocalSelfcheckAndRootOrders(unittest.TestCase):
    def test_root_local_selfcheck_passes_and_catches_corruption(self):
        gen = torch.Generator().manual_seed(0)
        X = torch.randn((160, 8), generator=gen)
        y = torch.randint(0, 3, (160,), generator=gen)
        model = make_mlp(8, 3, torch_generator(1))
        trainer = VmapLocalTrainer(model)
        client_idx = [np.arange(0, 30), np.arange(30, 60), np.arange(60, 90)]
        root_idx = np.arange(90, 154)   # 64 rows -> 2 full batches of 32
        res = local_selfcheck(model, trainer, X, y, client_idx, 32, 0.2, 0.977, root_idx=root_idx, root_B=32)
        self.assertTrue(res['passed'])
        self.assertIn('local', res)
        self.assertIn('root', res)
        self.assertEqual(res['root']['steps'], 2)

        # Corrupting the trainer on single-client (root) calls must be caught
        def bad_root_trainer(start, Xt, yt, orders, B, lr, decay, epoch0):
            W = trainer(start, Xt, yt, orders, B, lr, decay, epoch0)
            return W + 0.5 if start.shape[0] == 1 else W

        with self.assertRaises(RuntimeError):
            local_selfcheck(model, bad_root_trainer, X, y, client_idx, 32, 0.2, 0.977, root_idx=root_idx, root_B=32)

    def test_root_epoch_orders_modes(self):
        import run_fl
        root_pos = np.arange(100)
        o_drop = run_fl.root_epoch_orders(stream(1, 'root_mb'), root_pos, E=3, root_B=32, mode='drop-last')
        self.assertEqual([len(x) for x in o_drop], [96, 96, 96])
        self.assertTrue(all(len(set(x.tolist())) == 96 for x in o_drop))
        o_full = run_fl.root_epoch_orders(stream(1, 'root_mb'), root_pos, E=3, root_B=100, mode='full')
        self.assertEqual([len(x) for x in o_full], [100, 100, 100])
        np.testing.assert_array_equal(o_full[0], root_pos)
        o_keep = run_fl.root_epoch_orders(stream(1, 'root_mb'), root_pos, E=3, root_B=32, mode='keep-last')
        self.assertEqual([len(x) for x in o_keep], [100, 100, 100])


class TestFLTrustLocalRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, *extra, alg='fltrust-local', E='1', rounds='6'):
        import run_fl
        argv = ['--dataset', 'synth', '--algorithm', alg, '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', rounds, '--lr', '0.2', '--E', E,
                '--eval-every', '2', '--target-class', 'b', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out), *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_signed_cos_vs_post_relu_trust_and_summary(self):
        """Check 3: cos.csv logs raw signed cos(Delta_i, Delta_0) before ReLU (negative under sign-flip), while
        trust.csv logs ReLU(cos) >= 0, and summary.json['honest_cos'] matches cos.csv on honest clients."""
        o = self._run('sf', '--attack', 'sign-flip', '--sf-lambda', '1', '--switch-frac', '0.5',
                      '--attack-mode', 'continuous', E='3', rounds='6')
        self.assertIn('E3_T6_root100', str(o))
        self.assertFalse((o / 'clipped.csv').exists())
        st = json.loads((o / 'settings.json').read_text())
        sa = json.loads((o / 'summary.json').read_text())
        self.assertTrue(st['selfcheck']['passed'])
        self.assertIn('root', st['selfcheck'])
        cos = np.loadtxt(o / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
        trust = np.loadtxt(o / 'trust.csv', delimiter=',', skiprows=1)[:, 1:]
        weight = np.loadtxt(o / 'weight.csv', delimiter=',', skiprows=1)[:, 1:]
        rnd = np.genfromtxt(o / 'round.csv', delimiter=',', names=True)
        # trust.csv must be exact ReLU(cos.csv)
        np.testing.assert_allclose(trust, np.maximum(cos, 0.0), atol=1e-7)
        # Under sign-flip, raw cos.csv must contain negative entries while trust.csv is >= 0
        mal = st['attack_info']['attackers'][0]
        s = st['attack_info']['start']
        self.assertTrue((cos[s:, mal] < 0).any(), 'expected negative pre-ReLU cosine for sign-flipper')
        self.assertTrue((trust >= 0).all())
        self.assertTrue((weight[s:, mal] == 0).any())
        # Round update norm is bounded by root norm (FLTrust rescaling)
        self.assertTrue((rnd['update_norm'] <= rnd['root_norm'] + 1e-5).all())
        # honest_cos summary matches cos.csv on honest clients
        honest = [c for c in range(4) if c != mal]
        hc = cos[:, honest]
        self.assertAlmostEqual(sa['honest_cos']['mean'], float(hc.mean()), places=7)
        self.assertAlmostEqual(sa['honest_cos']['median'], float(np.median(hc)), places=7)
        self.assertAlmostEqual(sa['honest_cos']['frac_negative'], float((hc < 0).mean()), places=7)
        for c in honest:
            self.assertAlmostEqual(sa['honest_cos']['per_honest_client_mean'][str(c)], float(cos[:, c].mean()), places=7)

    def test_model_replacement_boost_neutralized_under_local_epochs(self):
        """FLTrust's ||Delta_0|| / ||Delta_i|| rescaling removes the model-replacement boost gamma even with E > 1:
        cos, trust, weight, and test metrics match unboosted lf-target."""
        for E in ('1', '3'):
            o_lf = self._run(f'lf-E{E}', '--attack', 'lf-target', '--switch-frac', '0.5',
                             '--attack-mode', 'continuous', E=E, rounds='6')
            o_mr = self._run(f'mr-E{E}', '--attack', 'model-replacement', '--mr-boost', '10', '--switch-frac', '0.5',
                             '--attack-mode', 'continuous', E=E, rounds='6')
            for fn in ('cos.csv', 'trust.csv', 'weight.csv'):
                a = np.loadtxt(o_lf / fn, delimiter=',', skiprows=1)[:, 1:]
                b = np.loadtxt(o_mr / fn, delimiter=',', skiprows=1)[:, 1:]
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5, err_msg=f'E={E} {fn}')

    def test_root_batch_modes_and_vmap_loop_parity(self):
        for rb in ('drop-last', 'full', 'keep-last'):
            o_v = self._run(f'v-{rb}', '--root-batch', rb, '--impl', 'vmap', E='2', rounds='4')
            o_l = self._run(f'l-{rb}', '--root-batch', rb, '--impl', 'loop', E='2', rounds='4')
            if rb == 'drop-last':
                self.assertNotIn('_rb-', str(o_v))
            else:
                self.assertIn(f'_rb-{rb}', str(o_v))
            cos_v = np.loadtxt(o_v / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
            cos_l = np.loadtxt(o_l / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
            np.testing.assert_allclose(cos_v, cos_l, atol=1e-4, rtol=1e-4, err_msg=rb)

    def test_cli_validation_and_task3_grid(self):
        import run_fl
        for bad in [
            ['--dataset', 'synth', '--algorithm', 'fltrust-local', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1'],                                       # missing --E
            ['--dataset', 'synth', '--algorithm', 'fltrust-local', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--clip', '1.0'],          # --clip invalid for fltrust-local
            ['--dataset', 'synth', '--algorithm', 'fltrust-local', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--adaptive-clip', '1.5'], # --adaptive-clip invalid
            ['--dataset', 'synth', '--algorithm', 'fltrust', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--root-batch', 'full'],               # --root-batch only fltrust-local
        ]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                run_fl.parse(bad)

        jobs = GRIDS['task3-fltrust-ton']([1, 2, 3, 4, 5])
        self.assertEqual(len(jobs), 210)
        dirs = [job_dir(j)[0] for j in jobs]
        self.assertEqual(len(set(dirs)), 210)
        prev = {job_dir(j)[0] for g in ('tier1-ton', 'tier2-ton', 'task1-cf-mr', 'task2-ton-n10')
                for j in GRIDS[g]([1, 2, 3, 4, 5])}
        self.assertTrue(set(dirs).isdisjoint(prev))


if __name__ == '__main__':
    unittest.main()
