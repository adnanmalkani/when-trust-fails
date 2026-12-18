"""Task 1 unit tests: counterfactual aggregate cosine excluding the attacker without mutating RFFL training."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from iot_fl import data_fl
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS
from iot_fl.rffl import RFFLState, counterfactual_cos, rffl_round
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestCounterfactualCosUnit(unittest.TestCase):
    def test_excludes_attacker_and_invariant_to_attacker_scale(self):
        """A boosted misaligned attacker pulls the ordinary aggregate toward itself (raising ordinary cos), while the
        counterfactual aggregate excludes the attacker so cos_cf matches the honest-only aggregate exactly."""
        honest = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.1, 0.0, 0.0],
            [1.0, -0.1, 0.0, 0.0],
            [0.9, 0.0, 0.1, 0.0],
        ], dtype=torch.float32)
        att_dir = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)   # orthogonal to honest mean [0.975, 0, ...]
        weights = torch.full((5,), 0.2, dtype=torch.float32)
        u_honest = (honest * 0.25).sum(0)
        expected_att_cf = F.cosine_similarity(att_dir, u_honest, 0, 1e-10)

        cos_ord_by_scale = []
        for scale in (1.0, 10.0, 100.0):
            deltas = torch.cat([honest, (scale * att_dir).unsqueeze(0)], dim=0)
            state = RFFLState(5)
            u, d = rffl_round(deltas, state, 0, 0.95, 1.0 / 3.0, weights)
            cf = counterfactual_cos(deltas, d['weights'], exclude_positions=[4])
            cos_ord_by_scale.append(float(d['phis'][4]))
            # Counterfactual cosine of attacker equals cosine against honest-only aggregate, independent of scale
            torch.testing.assert_close(cf[4], expected_att_cf, atol=1e-6, rtol=1e-6)
            # Counterfactual cosine of every honest client equals cosine against honest-only aggregate
            for i in range(4):
                torch.testing.assert_close(cf[i], F.cosine_similarity(honest[i], u_honest, 0, 1e-10),
                                           atol=1e-6, rtol=1e-6)
        # Ordinary cosine grows monotonically toward 1 as the attacker scales up and pulls u toward itself
        self.assertLess(cos_ord_by_scale[0], cos_ord_by_scale[1])
        self.assertLess(cos_ord_by_scale[1], cos_ord_by_scale[2])
        self.assertGreater(cos_ord_by_scale[2], 0.99)
        self.assertAlmostEqual(float(expected_att_cf), 0.0, places=5)

    def test_does_not_mutate_deltas_weights_or_rffl_state(self):
        gen = torch.Generator().manual_seed(42)
        w0 = torch.tensor([0.1, 0.2, 0.3, 0.15, 0.25], dtype=torch.float32)
        s_plain, s_diag = RFFLState(5), RFFLState(5)
        for t in range(15):
            deltas = torch.randn((5, 32), generator=gen)
            deltas[2] = deltas[2] * 5.0
            d_copy = deltas.clone()
            u1, r1 = rffl_round(deltas, s_plain, t, 0.95, 1.0 / 3.0, w0)
            u2, r2 = rffl_round(d_copy, s_diag, t, 0.95, 1.0 / 3.0, w0)
            w_before = r2['weights'].clone()
            d_before = d_copy.clone()
            rs_before = s_diag.rs.clone()
            R_before = list(s_diag.R_set)
            cf = counterfactual_cos(d_copy, r2['weights'], exclude_positions=[2])
            self.assertEqual(cf.shape, (5,))
            # Inputs and RFFL state are completely unchanged
            self.assertTrue(torch.equal(d_copy, d_before))
            self.assertTrue(torch.equal(r2['weights'], w_before))
            self.assertTrue(torch.equal(s_diag.rs, rs_before))
            self.assertEqual(s_diag.R_set, R_before)
            # Training step outputs match the non-diagnostic run bit-for-bit
            self.assertTrue(torch.equal(u1, u2))
            for k in ('phis', 'rs', 'q', 'weights'):
                self.assertTrue(torch.equal(r1[k], r2[k]), k)
            self.assertEqual(r1['active'], r2['active'])
            self.assertEqual(r1['removed'], r2['removed'])

    def test_edge_cases_return_nan_safely(self):
        deltas = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        # All remaining clients have zero weight
        cf = counterfactual_cos(deltas, torch.tensor([0.0, 1.0, 0.0]), exclude_positions=[1])
        self.assertTrue(torch.isnan(cf).all())
        # All clients excluded
        cf2 = counterfactual_cos(deltas, torch.tensor([0.3, 0.3, 0.4]), exclude_positions=[0, 1, 2])
        self.assertTrue(torch.isnan(cf2).all())
        # Remaining updates cancel to zero vector
        cancel = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        cf3 = counterfactual_cos(cancel, torch.tensor([0.4, 0.4, 0.2]), exclude_positions=[2])
        self.assertTrue(torch.isnan(cf3).all())

    def test_removed_client_zero_weight_excluded_from_u_cf(self):
        """Once a client is removed at round >= 10, d['weights'] zeroes it out so mutating its update in later rounds
        has zero effect on u_cf or other clients' counterfactual cosines."""
        w0 = torch.full((4,), 0.25)
        state = RFFLState(4)
        # Client 1 opposes the group and gets removed at round 10; client 3 is the attacker
        honest_dir = torch.tensor([1.0, 0.0, 0.0, 0.0])
        deltas = torch.stack([
            honest_dir,
            -honest_dir,
            torch.tensor([1.0, 0.05, 0.0, 0.0]),
            torch.tensor([0.2, 1.0, 0.0, 0.0]),
        ])
        for t in range(11):
            _, d = rffl_round(deltas, state, t, 0.0, 1.0 / 3.0, w0)
        self.assertNotIn(1, state.R_set)
        self.assertEqual(float(state.rs[1]), 0.0)
        # Round 11: d['weights'][1] must be 0.0, and perturbing client 1 must not change u_cf or cos_cf of others
        _, d11 = rffl_round(deltas, state, 11, 0.0, 1.0 / 3.0, w0)
        self.assertEqual(float(d11['weights'][1]), 0.0)
        cf_a = counterfactual_cos(deltas, d11['weights'], exclude_positions=[3])
        deltas_pert = deltas.clone()
        deltas_pert[1] = torch.tensor([0.0, 0.0, 1000.0, -500.0])
        cf_b = counterfactual_cos(deltas_pert, d11['weights'], exclude_positions=[3])
        torch.testing.assert_close(cf_a[[0, 2, 3]], cf_b[[0, 2, 3]], atol=1e-7, rtol=1e-7)


class TestCounterfactualEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, *extra):
        import run_fl
        argv = ['--dataset', 'synth', '--algorithm', 'rffl', '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', '12', '--lr', '0.2', '--E', '1', '--clip', '1.0',
                '--eval-every', '6', '--target-class', 'b', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out), *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_end_to_end_logging_and_bit_identical_training(self):
        import run_fl
        att_args = ('--attack', 'model-replacement', '--mr-boost', '10', '--switch-frac', '0.5',
                    '--attack-mode', 'continuous')
        # Normal run with counterfactual diagnostic enabled
        o_diag = self._run('diag', *att_args)
        # Same run with counterfactual diagnostic stubbed out (verifies zero mutation of the training loop)
        with mock.patch.object(run_fl, 'counterfactual_cos',
                               side_effect=lambda deltas, weights, excl: torch.zeros(deltas.shape[0])):
            o_stub = self._run('stub', *att_args)
        for fname in ('cos.csv', 'trust.csv', 'weight.csv', 'q.csv', 'q_applied.csv', 'norm.csv', 'clipped.csv',
                      'included.csv', 'test.csv', 'test_participants.csv'):
            self.assertEqual((o_diag / fname).read_bytes(), (o_stub / fname).read_bytes(), fname)

        # Verify cos_cf.csv structure, finite values, and summary fields
        cos_ord = np.loadtxt(o_diag / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
        cos_cf = np.loadtxt(o_diag / 'cos_cf.csv', delimiter=',', skiprows=1)[:, 1:]
        self.assertEqual(cos_cf.shape, (12, 4))
        self.assertTrue(np.isfinite(cos_cf).all())
        summ = json.loads((o_diag / 'summary.json').read_text())['attack']
        mal = summ['attackers'][0]
        s = summ['start']
        self.assertAlmostEqual(summ['mean_cos']['before'][0], float(cos_ord[:s, mal].mean()), places=7)
        self.assertAlmostEqual(summ['mean_cos']['during'][0], float(cos_ord[s:, mal].mean()), places=7)
        self.assertAlmostEqual(summ['mean_cos_cf']['before'][0], float(cos_cf[:s, mal].mean()), places=7)
        self.assertAlmostEqual(summ['mean_cos_cf']['during'][0], float(cos_cf[s:, mal].mean()), places=7)
        # During boosted model replacement, attacker's ordinary cos should exceed its counterfactual cos
        self.assertGreater(float(cos_ord[s:, mal].mean()), float(cos_cf[s:, mal].mean()))

        # Clean run has no cos_cf.csv
        o_clean = self._run('clean')
        self.assertFalse((o_clean / 'cos_cf.csv').exists())

    def test_post_clip_updates_passed_to_counterfactual_cos(self):
        """With a tight clip that clips honest clients too, counterfactual_cos must receive the exact same post-clip
        deltas tensor passed to rffl_round (every row norm <= clip)."""
        import run_fl
        seen = []
        orig_rffl = run_fl.rffl_round
        orig_cf = run_fl.counterfactual_cos

        def spy_rffl(deltas, *args, **kwargs):
            seen.append(('rffl', deltas.clone()))
            return orig_rffl(deltas, *args, **kwargs)

        def spy_cf(deltas, weights, excl, *args, **kwargs):
            seen.append(('cf', deltas.clone()))
            return orig_cf(deltas, weights, excl, *args, **kwargs)

        clip = 0.05
        with mock.patch.object(run_fl, 'rffl_round', side_effect=spy_rffl), \
             mock.patch.object(run_fl, 'counterfactual_cos', side_effect=spy_cf):
            o = self._run('tight', '--clip', str(clip), '--attack', 'model-replacement', '--mr-boost', '10',
                          '--switch-frac', '0.5', '--attack-mode', 'continuous')
        clipped = np.loadtxt(o / 'clipped.csv', delimiter=',', skiprows=1)[:, 1:]
        self.assertTrue((clipped == 1).any(), 'expected honest and/or malicious updates to be clipped')
        self.assertEqual(len(seen), 24)  # 12 rounds x (rffl, cf)
        for t in range(12):
            tag_r, d_r = seen[2 * t]
            tag_c, d_c = seen[2 * t + 1]
            self.assertEqual((tag_r, tag_c), ('rffl', 'cf'))
            self.assertTrue(torch.equal(d_r, d_c))
            self.assertTrue((torch.linalg.vector_norm(d_c, dim=1) <= clip + 1e-6).all())

    def test_released_ordering_aligns_cos_cf_by_client_id(self):
        """With --rffl-index released --rffl-round0 released, gradient-list order puts adversaries first; cos_cf must
        still be mapped back to client-ID order so attacker column matches."""
        o = self._run('rel', '--rffl-index', 'released', '--rffl-round0', 'released', '--attack', 'model-replacement',
                      '--mr-boost', '10', '--switch-frac', '0.5', '--attack-mode', 'continuous')
        cos_ord = np.loadtxt(o / 'cos.csv', delimiter=',', skiprows=1)[:, 1:]
        cos_cf = np.loadtxt(o / 'cos_cf.csv', delimiter=',', skiprows=1)[:, 1:]
        st = json.loads((o / 'settings.json').read_text())
        mal = st['attack_info']['attackers'][0]
        s = st['attack_info']['start']
        self.assertEqual(st['rffl']['gradient_order_client_ids'][0], mal)
        # Attacker column in cos_cf is strictly smaller than ordinary cos during attack
        self.assertGreater(float(cos_ord[s:, mal].mean()), float(cos_cf[s:, mal].mean()))

    def test_task1_grid_counts_and_isolation(self):
        jobs = GRIDS['task1-cf-mr']([1, 2, 3, 4, 5])
        self.assertEqual(len(jobs), 80)
        dirs = [job_dir(j)[0] for j in jobs]
        self.assertEqual(len(set(dirs)), 80)
        self.assertTrue(all('_cfdiag' in str(d) for d in dirs))
        t2_dirs = {job_dir(j)[0] for j in GRIDS['tier2-ton']([1, 2, 3, 4, 5])}
        self.assertTrue(set(dirs).isdisjoint(t2_dirs))


if __name__ == '__main__':
    unittest.main()
