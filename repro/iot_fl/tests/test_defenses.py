"""Task 2 unit tests: RFFL aggregation-weight cap (iterative proportional water-filling) and adaptive median-norm
clipping, including edge cases, post-cap counterfactual alignment, zero-median NaN safety, logging, and pairing."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from iot_fl import data_fl
from iot_fl.attack_metrics import paired_tier2
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS
from iot_fl.local import adaptive_clip_threshold, clip_updates
from iot_fl.rffl import RFFLState, apply_weight_cap, counterfactual_cos, rffl_round
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestWeightCapUnit(unittest.TestCase):
    def test_multipass_waterfilling_exact(self):
        """A single clip-and-renormalize fails here: capping 0.55->0.30 pushes 0.25 to 0.389 > 0.30. Iterative
        water-filling caps both 0 and 1 to 0.30 and distributes 0.40 proportionally (3:2) -> [0.30, 0.30, 0.24, 0.16]."""
        raw = torch.tensor([0.55, 0.25, 0.12, 0.08], dtype=torch.float32)
        raw_copy = raw.clone()
        w, d = apply_weight_cap(raw, [0, 1, 2, 3], cap_c=1.2, total_clients=4)   # cap = 1.2 / 4 = 0.30
        self.assertTrue(torch.equal(raw, raw_copy))                               # non-mutating
        torch.testing.assert_close(w, torch.tensor([0.30, 0.30, 0.24, 0.16]), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        self.assertLessEqual(float(w.max()), 0.30 + 1e-6)
        self.assertFalse(d['infeasible'])
        self.assertEqual(d['n_capped'], 2)
        self.assertEqual(d['capped_mask'].tolist(), [True, True, False, False])

    def test_c_one_gives_exact_uniform_when_all_active(self):
        raw = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.05, 0.05], dtype=torch.float32)
        w, d = apply_weight_cap(raw, list(range(6)), cap_c=1.0, total_clients=6)
        torch.testing.assert_close(w, torch.full((6,), 1.0 / 6.0), atol=1e-6, rtol=1e-6)
        self.assertFalse(d['infeasible'])
        self.assertAlmostEqual(d['effective_cap'], 1.0 / 6.0, places=6)
        # Clients 0 (0.40) and 1 (0.25) exceeded 1/6 ~ 0.1667 and were capped down
        self.assertEqual(d['capped_mask'].tolist(), [True, True, False, False, False, False])

    def test_inactive_clients_zero_and_infeasible_fallback(self):
        """When removals leave |R_set| * (c/N) < 1, inactive stay 0, active get uniform 1/|R_set|, and
        infeasible=True with effective_cap=1/|R_set|."""
        # N = 10, c = 1.5 -> cap = 0.15; only 5 active -> 5 * 0.15 = 0.75 < 1 (infeasible)
        raw = torch.tensor([0.5, 0.2, 0.1, 0.1, 0.1, 0.9, 0.8, 0.7, 0.6, 0.5], dtype=torch.float32)
        active = [0, 1, 2, 3, 4]
        w, d = apply_weight_cap(raw, active, cap_c=1.5, total_clients=10)
        self.assertTrue(d['infeasible'])
        self.assertAlmostEqual(d['effective_cap'], 0.20, places=6)
        torch.testing.assert_close(w[:5], torch.full((5,), 0.20), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(w[5:], torch.zeros(5), atol=1e-7, rtol=1e-7)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        # Client 0 (0.5 > 0.2) was capped down
        self.assertTrue(bool(d['capped_mask'][0]))
        self.assertFalse(bool(d['capped_mask'][5]))

        # Feasible with removals: N = 10, c = 2.0 -> cap = 0.20; 6 active -> 6 * 0.20 = 1.20 >= 1
        w2, d2 = apply_weight_cap(raw, [0, 1, 2, 3, 4, 5], cap_c=2.0, total_clients=10)
        self.assertFalse(d2['infeasible'])
        self.assertLessEqual(float(w2.max()), 0.20 + 1e-6)
        self.assertAlmostEqual(float(w2.sum()), 1.0, places=6)
        torch.testing.assert_close(w2[6:], torch.zeros(4), atol=1e-7, rtol=1e-7)

        # Degenerate empty active set
        w0, d0 = apply_weight_cap(raw, [], cap_c=1.5, total_clients=10)
        self.assertTrue(d0['infeasible'])
        self.assertEqual(float(w0.abs().sum()), 0.0)

    def test_negative_raw_weights_clamped_and_sum_one(self):
        raw = torch.tensor([-0.2, 0.8, 0.3, 0.1], dtype=torch.float32)
        w, d = apply_weight_cap(raw, [0, 1, 2, 3], cap_c=2.0, total_clients=4)   # cap = 0.50
        self.assertTrue((w >= 0).all())
        self.assertLessEqual(float(w.max()), 0.50 + 1e-6)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
        self.assertFalse(d['infeasible'])

    def test_rffl_round_post_cap_weights_and_uncapped_reputation(self):
        """Check 1: d['weights'] holds post-cap aggregation weights used in u, so counterfactual_cos uses the exact
        same post-cap weights; meanwhile state.rs and q remain uncapped."""
        deltas = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.1, 0.0, 0.0],
            [0.9, -0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],   # attacker at pos 3 with huge initial weight 0.70
        ], dtype=torch.float32)
        w0 = torch.tensor([0.10, 0.10, 0.10, 0.70], dtype=torch.float32)
        st = RFFLState(4)
        u, d = rffl_round(deltas, st, 0, 0.95, 1.0 / 3.0, w0, weight_cap=1.2)    # cap = 0.30
        # d['weights'] must be capped at 0.30 and sum to 1
        self.assertLessEqual(float(d['weights'].max()), 0.30 + 1e-6)
        self.assertAlmostEqual(float(d['weights'][3]), 0.30, places=6)
        self.assertAlmostEqual(float(d['weights'].sum()), 1.0, places=6)
        # u must equal exact weighted sum using d['weights']
        expected_u = (deltas * d['weights'].unsqueeze(1)).sum(0)
        torch.testing.assert_close(u, expected_u, atol=1e-6, rtol=1e-6)
        # counterfactual_cos on d['weights'] must match honest-only aggregate weighted by post-cap weights
        cf = counterfactual_cos(deltas, d['weights'], exclude_positions=[3])
        w_hon = d['weights'][:3] / d['weights'][:3].sum()
        u_cf = (deltas[:3] * w_hon.unsqueeze(1)).sum(0)
        torch.testing.assert_close(cf[3], torch.nn.functional.cosine_similarity(deltas[3], u_cf, 0, 1e-10),
                                   atol=1e-6, rtol=1e-6)
        # state.rs is NOT capped at 0.30 (top honest client gets > 0.30 because attacker has low cos)
        self.assertGreater(float(st.rs.max()), 0.30)
        self.assertAlmostEqual(float(d['q'].max()), 1.0, places=6)

    def test_uncapped_weights_strict_zero_ulp_noop(self):
        """When inactive weights are 0 and all active weights are in [0, c/K] summing to 1, apply_weight_cap must
        return a bit-for-bit identical copy (0-ULP parity) so uncapped rounds cannot drift from baseline."""
        gen = torch.Generator().manual_seed(7)
        for _ in range(20):
            raw = torch.rand(10, generator=gen, dtype=torch.float32)
            raw = raw / raw.sum()                                # float32 normalized, just like rffl_round's state.rs
            cap_c = float(raw.max()) * 10.0 + 0.05               # strictly above max weight
            w, d = apply_weight_cap(raw, list(range(10)), cap_c=cap_c, total_clients=10)
            self.assertTrue(torch.equal(w, raw), 'expected exact 0-ULP equality on uncapped round')
            self.assertEqual(d['n_capped'], 0)
            self.assertFalse(d['infeasible'])
            self.assertFalse(bool(d['capped_mask'].any()))


class TestAdaptiveClippingUnit(unittest.TestCase):
    def test_midpoint_median_even_and_odd_and_excludes_inactive(self):
        # Norms: [1, 2, 4, 8, 1000]
        deltas = torch.tensor([
            [1.0, 0.0],
            [2.0, 0.0],
            [4.0, 0.0],
            [8.0, 0.0],
            [1000.0, 0.0],   # removed client
        ], dtype=torch.float32)
        # Even active set [0,1,2,3]: midpoint median of [1,2,4,8] is (2+4)/2 = 3.0; client 4 ignored
        c_even, med_even = adaptive_clip_threshold(deltas, [0, 1, 2, 3], lam=1.5)
        self.assertAlmostEqual(med_even, 3.0, places=6)
        self.assertAlmostEqual(c_even, 4.5, places=6)
        # Odd active set [0,1,2]: median of [1,2,4] is 2.0
        c_odd, med_odd = adaptive_clip_threshold(deltas, [0, 1, 2], lam=2.0)
        self.assertAlmostEqual(med_odd, 2.0, places=6)
        self.assertAlmostEqual(c_odd, 4.0, places=6)
        # Check 2: includes an active attacker (no oracle knowledge of mal_ids) -> median over all 5 is 4.0
        c_all, med_all = adaptive_clip_threshold(deltas, [0, 1, 2, 3, 4], lam=1.0)
        self.assertAlmostEqual(med_all, 4.0, places=6)
        self.assertAlmostEqual(c_all, 4.0, places=6)
        clipped, pre_norms, mask = clip_updates(deltas, c_all)
        torch.testing.assert_close(pre_norms, torch.tensor([1.0, 2.0, 4.0, 8.0, 1000.0]), atol=1e-6, rtol=1e-6)
        # Clients strictly above 4.0 (clients 3, 4) are clipped to <= 4.0; clients 0, 1, 2 (<= 4.0) untouched
        self.assertEqual(mask.tolist(), [False, False, False, True, True])
        self.assertTrue((torch.linalg.vector_norm(clipped, dim=1) <= 4.0 + 1e-6).all())

    def test_zero_median_active_norm_no_nan(self):
        """Check 2 edge case: when median_active_norm == 0 (all zeros or >=50% zeros alongside a large update),
        C_t == 0 and clip_updates produces finite zero updates with no NaN/Inf and accurate clipping masks."""
        # Case A: 3 zero updates + 1 large update -> median of [0, 0, 0, 5] is 0.0
        deltas = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [3.0, 4.0]], dtype=torch.float32)
        c_t, med = adaptive_clip_threshold(deltas, [0, 1, 2, 3], lam=1.5)
        self.assertEqual(med, 0.0)
        self.assertEqual(c_t, 0.0)
        clipped, pre_norms, mask = clip_updates(deltas, c_t)
        self.assertTrue(torch.isfinite(clipped).all())
        self.assertEqual(float(clipped.abs().sum()), 0.0)
        self.assertEqual(mask.tolist(), [False, False, False, True])
        # Case B: all zero updates -> nobody falsely clipped, no NaN
        zeros = torch.zeros((4, 3), dtype=torch.float32)
        c_z, med_z = adaptive_clip_threshold(zeros, [0, 1, 2, 3], lam=2.0)
        self.assertEqual((c_z, med_z), (0.0, 0.0))
        clipped_z, _, mask_z = clip_updates(zeros, c_z)
        self.assertTrue(torch.isfinite(clipped_z).all())
        self.assertEqual(mask_z.tolist(), [False, False, False, False])


class TestDefensesEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, *extra, clip_args=('--clip', '1.0'), alg='rffl'):
        import run_fl
        argv = ['--dataset', 'synth', '--algorithm', alg, '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', '12', '--lr', '0.2', '--E', '1',
                *clip_args, '--eval-every', '6', '--target-class', 'b', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out), *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_baseline_c_none_is_byte_identical_and_no_extra_files(self):
        o1 = self._run('base1', '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous')
        o2 = self._run('base2', '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous')
        self.assertFalse((o1 / 'defense.csv').exists())
        self.assertFalse((o1 / 'capped.csv').exists())
        self.assertEqual(np.genfromtxt(o1 / 'round.csv', delimiter=',', skip_header=1).shape, (12, 8))
        for fn in ('cos.csv', 'cos_cf.csv', 'trust.csv', 'weight.csv', 'q.csv', 'q_applied.csv', 'norm.csv',
                   'clipped.csv', 'test.csv', 'test_participants.csv'):
            self.assertEqual((o1 / fn).read_bytes(), (o2 / fn).read_bytes(), fn)

    def test_inactive_cap_end_to_end_bit_identical_to_baseline(self):
        """An inactive weight cap (max_i W_i <= c/K in every round) must produce byte-for-byte identical training logs
        and metrics to uncapped baseline RFFL on both clean and attacked runs."""
        for label, extra in [('clean', ()),
                             ('mr', ('--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'))]:
            o_base = self._run(f'noop-base-{label}', *extra)
            o_cap = self._run(f'noop-cap-{label}', '--weight-cap', '4', *extra)   # N=4, cap = 4/4 = 1.0 (never binds)
            capped = np.loadtxt(o_cap / 'capped.csv', delimiter=',', skiprows=1)[:, 1:]
            self.assertEqual(float(capped.sum()), 0.0)
            files = ['cos.csv', 'trust.csv', 'weight.csv', 'q.csv', 'q_applied.csv', 'norm.csv',
                     'clipped.csv', 'included.csv', 'test.csv', 'test_participants.csv']
            if extra:
                files.append('cos_cf.csv')
            for fn in files:
                self.assertEqual((o_base / fn).read_bytes(), (o_cap / fn).read_bytes(), f'{label}:{fn}')

    def test_weight_cap_end_to_end_logging_and_pairing(self):
        cln = self._run('wc-clean', '--weight-cap', '1.5')
        att = self._run('wc-att', '--weight-cap', '1.5', '--attack', 'model-replacement', '--mr-boost', '10',
                        '--switch-frac', '0.5', '--attack-mode', 'continuous')
        self.assertIn('_wcap1.5', str(att))
        w = np.loadtxt(att / 'weight.csv', delimiter=',', skiprows=1)[:, 1:]
        self.assertTrue((w <= 1.5 / 4.0 + 1e-5).all())
        np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-5)
        df_def = pd.read_csv(att / 'defense.csv')
        self.assertEqual(len(df_def), 12)
        self.assertTrue((att / 'capped.csv').exists())
        self.assertTrue((att / 'cos_cf.csv').exists())
        sa = json.loads((att / 'summary.json').read_text())
        self.assertEqual(sa['weight_cap']['cap_c'], 1.5)
        self.assertEqual(sa['weight_cap']['cap_K'], 4)
        # Paired against its own defended clean baseline works; mismatched baseline refused
        p = paired_tier2(att, cln)
        self.assertIn('final', p['damage'])
        cln_uncapped = self._run('uncapped-clean')
        with self.assertRaises(ValueError):
            paired_tier2(att, cln_uncapped)

    def test_adaptive_clip_end_to_end_logging_and_no_oracle_mal_ids(self):
        import run_fl
        cln = self._run('ac-clean', clip_args=('--adaptive-clip', '1.5'))
        att = self._run('ac-att', '--attack', 'model-replacement', '--mr-boost', '10', '--switch-frac', '0.5',
                        '--attack-mode', 'continuous', clip_args=('--adaptive-clip', '1.5'))
        self.assertIn('clip-med1.5', str(att))
        df_def = pd.read_csv(att / 'defense.csv')
        norms = np.loadtxt(att / 'norm.csv', delimiter=',', skiprows=1)[:, 1:]
        clipped = np.loadtxt(att / 'clipped.csv', delimiter=',', skiprows=1)[:, 1:]
        inc = np.loadtxt(att / 'included.csv', delimiter=',', skiprows=1)[:, 1:]
        st = json.loads((att / 'settings.json').read_text())
        mal = st['attack_info']['attackers'][0]
        honest = [c for c in range(4) if c != mal]
        # Verify per-round C_t = 1.5 * median of active norms (round t uses active set before round t removal)
        for t in range(12):
            act = list(range(4)) if t == 0 else [c for c in range(4) if inc[t - 1, c] == 1]
            expected_med = float(np.median(norms[t, act]))
            self.assertAlmostEqual(df_def.loc[t, 'median_active_norm'], expected_med, places=5)
            self.assertAlmostEqual(df_def.loc[t, 'clip_threshold'], 1.5 * expected_med, places=5)
            self.assertEqual(int(df_def.loc[t, 'n_honest_clipped']), int(clipped[t, honest].sum()))
            self.assertEqual(int(df_def.loc[t, 'n_malicious_clipped']), int(clipped[t, mal]))
        # Summary clipping rates match clipped.csv exactly
        sa = json.loads((att / 'summary.json').read_text())
        self.assertEqual(sa['clipping']['mode'], 'adaptive_median')
        self.assertAlmostEqual(sa['clipping']['honest_clip_rate'], float(clipped[:, honest].mean()), places=7)
        self.assertAlmostEqual(sa['clipping']['malicious_clip_rate'], float(clipped[:, mal].mean()), places=7)
        self.assertEqual(sa['clipping']['malicious_clip_rate_during_attack'], 1.0)
        # Pairing check
        p = paired_tier2(att, cln)
        self.assertIn('final', p['damage'])
        cln_static = self._run('static-clean')
        with self.assertRaises(ValueError):
            paired_tier2(att, cln_static)

    def test_cli_validation_and_task2_grid(self):
        import run_fl
        bad_cases = [
            # Both --clip and --adaptive-clip
            ['--dataset', 'synth', '--algorithm', 'rffl', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--clip', '1.0', '--adaptive-clip', '1.5'],
            # Neither --clip nor --adaptive-clip
            ['--dataset', 'synth', '--algorithm', 'rffl', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1'],
            # Non-positive adaptive-clip or weight-cap
            ['--dataset', 'synth', '--algorithm', 'rffl', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--adaptive-clip', '0'],
            ['--dataset', 'synth', '--algorithm', 'rffl', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--clip', '1.0', '--weight-cap', '0'],
            # --weight-cap on non-rffl
            ['--dataset', 'synth', '--algorithm', 'fedavg-local', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--E', '1', '--clip', '1.0', '--weight-cap', '1.5'],
            # --adaptive-clip on FedSGD
            ['--dataset', 'synth', '--algorithm', 'fltrust', '--N', '4', '--partition', 'iid', '--seed', '1',
             '--rounds', '2', '--lr', '0.1', '--adaptive-clip', '1.5'],
        ]
        for argv in bad_cases:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                run_fl.parse(argv)

        # Verify task2-ton-n10 grid: 320 unique runs, disjoint from tier1/tier2/task1
        jobs = GRIDS['task2-ton-n10']([1, 2, 3, 4, 5])
        self.assertEqual(len(jobs), 320)
        dirs = [job_dir(j)[0] for j in jobs]
        self.assertEqual(len(set(dirs)), 320)
        t12_dirs = {job_dir(j)[0] for g in ('tier1-ton', 'tier2-ton', 'task1-cf-mr')
                    for j in GRIDS[g]([1, 2, 3, 4, 5])}
        self.assertTrue(set(dirs).isdisjoint(t12_dirs))


if __name__ == '__main__':
    unittest.main()
