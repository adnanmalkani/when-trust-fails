"""Unit and end-to-end tests for Block 7a (--uniform-weights on fedavg-local) and Block 7b (mr-subclip and
anti-agg-blend adaptive white-box attackers, exact fixed-point m_active scaling, 0.0% clip rate, and provenance)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_fl
from iot_fl import grids
from iot_fl.attack_metrics import paired_tier2
from iot_fl.attacks import apply_adaptive_attack, fixed_point_subclip_norm
from iot_fl.local import adaptive_clip_threshold, clip_updates
from test_fl_fedsgd import make_processed


class TestBlock7UnitMath(unittest.TestCase):
    def test_fixed_point_m_active_k1_and_k2_including_gap_case(self):
        # Standard honest norms: k=1 (m=9, K=10) and k=2 (m=8, K=10)
        for h, k in (
            ([0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6], 1),
            ([0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4], 2),
            # Pathological gap case where R0 = 0.99*1.5*(1.0 + 10.0)/2 = 8.1675 < 10.0
            ([0.2, 0.4, 0.6, 0.8, 1.0, 10.0, 11.0, 12.0, 13.0], 1),
            ([0.2, 0.4, 0.6, 0.8, 1.0, 10.0, 11.0, 12.0], 2),
        ):
            r_star, m_act, c_t = fixed_point_subclip_norm(h, k_active=k, lam=1.5, margin=0.99)
            self.assertGreater(r_star, 0.0)
            comb = np.concatenate([np.asarray(h, dtype=np.float64), np.full(k, r_star, dtype=np.float64)])
            true_med = float(np.median(comb))
            true_ct = 1.5 * true_med
            self.assertAlmostEqual(m_act, true_med, places=6)
            self.assertAlmostEqual(c_t, true_ct, places=6)
            # Strictly unclipped under float32 clip_updates condition (norm + 1e-7 <= C_t)
            self.assertLess(np.float32(r_star) + 1e-7, true_ct)
            # Achieves ~99% of C_t (within 1e-4)
            self.assertAlmostEqual(r_star / true_ct, 0.99, places=4)

    def test_anti_agg_blend_exact_direction_and_zero_clip_rate(self):
        torch.manual_seed(0)
        U = torch.randn(10, 64, dtype=torch.float32)
        # Make honest norms heterogeneous
        scales = torch.tensor([0.5, 0.7, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 0.8])
        U = U / torch.linalg.vector_norm(U, dim=1, keepdim=True) * scales.unsqueeze(1)
        mal_ids = [2, 7]
        active_cids = list(range(10))
        honest = [c for c in range(10) if c not in mal_ids]

        # Check exact blend at alpha in {0.0, 0.4, 1.0}
        u_bar = U[honest].double().mean(dim=0)
        u_bar = u_bar / torch.linalg.vector_norm(u_bar)

        for alpha in (0.0, 0.4, 1.0):
            V, diag = apply_adaptive_attack(U, mal_ids, active_cids, 'anti-agg-blend',
                                            lam=1.5, blend_alpha=alpha, margin=0.99)
            # Honest rows untouched
            for h in honest:
                torch.testing.assert_close(V[h], U[h])
            # Exact direction & norm for each attacker
            for m in mal_ids:
                u_b = U[m].double() / torch.linalg.vector_norm(U[m].double())
                expected_dir = (1.0 - alpha) * u_b + alpha * (-u_bar)
                expected_dir = expected_dir / torch.linalg.vector_norm(expected_dir)
                expected_vec = (expected_dir * diag['target_norm']).float()
                torch.testing.assert_close(V[m], expected_vec, atol=1e-5, rtol=1e-5)

            # Adaptive clipping on V yields exact 0.0% clip rate for attackers
            c_t, med = adaptive_clip_threshold(V, active_cids, 1.5)
            _, _, clipped = clip_updates(V, c_t)
            for m in mal_ids:
                self.assertFalse(bool(clipped[m].item()))

    def test_mr_subclip_preserves_direction_and_zero_clip_rate(self):
        torch.manual_seed(1)
        U = torch.randn(10, 48, dtype=torch.float32)
        mal_ids = [4]
        active_cids = list(range(10))
        V, diag = apply_adaptive_attack(U, mal_ids, active_cids, 'mr-subclip', lam=1.5, margin=0.99)
        u_orig = U[4].double() / torch.linalg.vector_norm(U[4].double())
        u_sent = V[4].double() / torch.linalg.vector_norm(V[4].double())
        self.assertAlmostEqual(float(torch.dot(u_orig, u_sent).item()), 1.0, places=6)
        c_t, _ = adaptive_clip_threshold(V, active_cids, 1.5)
        _, _, clipped = clip_updates(V, c_t)
        self.assertFalse(bool(clipped[4].item()))


class TestBlock7EndToEndAndGrids(unittest.TestCase):
    def test_grid_counts_and_unique_run_dirs(self):
        j7a = grids.block7a_wcap_unif((1, 2, 3, 4, 5), out='IOT_results')
        j7b_s0 = grids.block7b_seed0_blend((0,), out='IOT_results')
        j7b = grids.block7b_adaptive((1, 2, 3, 4, 5), out='IOT_results', blend_alpha='0.5')
        self.assertEqual(len(j7a), 170)
        self.assertEqual(len(j7b_s0), 12)
        self.assertEqual(len(j7b), 230)
        for name, jobs in (('7a', j7a), ('7b_s0', j7b_s0), ('7b', j7b)):
            dirs = [str(run_fl.run_dir(run_fl.parse(j), 'multiclass')) for j in jobs]
            self.assertEqual(len(dirs), len(set(dirs)), f'Duplicate run_dir in {name}')

    def test_end_to_end_uniform_fedavg_and_adaptive_attackers_zero_clip(self):
        tmp = Path(tempfile.mkdtemp(prefix='test_block7_'))
        try:
            ds_root = tmp / 'datasets'
            make_processed(ds_root, 'ton-iot')
            out = tmp / 'out'
            common = ['--dataset', 'ton-iot', '--datasets-root', str(ds_root), '--out', str(out),
                      '--target-class', 'a', '--N', '10', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                      '--lr', '0.5', '--E', '1', '--rounds', '4', '--eval-every', '2',
                      '--seed', '1', '--threads', '1']

            # 1. fedavg-local --uniform-weights + adap-1.5 (clean vs n_i-weighted clean)
            d_unif = run_fl.main(['--algorithm', 'fedavg-local', '--adaptive-clip', '1.5', '--uniform-weights', *common])
            d_ni = run_fl.main(['--algorithm', 'fedavg-local', '--adaptive-clip', '1.5', *common])
            self.assertIn('_unif', str(d_unif))
            self.assertNotIn('_unif', str(d_ni))
            w_unif = pd.read_csv(d_unif / 'weight.csv').iloc[:, 1:].to_numpy(dtype=np.float64)
            w_ni = pd.read_csv(d_ni / 'weight.csv').iloc[:, 1:].to_numpy(dtype=np.float64)
            np.testing.assert_allclose(w_unif, np.full_like(w_unif, 0.1), atol=1e-6)
            self.assertGreater(np.max(np.abs(w_ni - 0.1)), 1e-3)

            st_unif = json.loads((d_unif / 'settings.json').read_text())
            self.assertTrue(st_unif['uniform_weights'])

            # 2. fedavg-local --uniform-weights + adap-1.5 under anti-agg-blend (0.0% attacker clip rate!)
            d_unif_aab = run_fl.main([
                '--algorithm', 'fedavg-local', '--adaptive-clip', '1.5', '--uniform-weights',
                '--attack', 'anti-agg-blend', '--blend-alpha', '0.5', '--adapt-lam', '1.5',
                '--n-attackers', '2', '--switch-frac', '0.5', '--attack-mode', 'continuous', *common,
            ])
            sm_aab = json.loads((d_unif_aab / 'summary.json').read_text())
            st_aab = json.loads((d_unif_aab / 'settings.json').read_text())
            self.assertEqual(sm_aab['clipping']['malicious_clip_rate_during_attack'], 0.0)
            self.assertEqual(st_aab['attack_info']['blend_alpha'], 0.5)
            self.assertEqual(st_aab['attack_info']['adapt_lam'], 1.5)
            self.assertEqual(st_aab['attack_info']['subclip_margin'], 0.99)

            # Strict pairing check: uniform-weights attacked run pairs with uniform clean, refuses n_i clean
            p = paired_tier2(d_unif_aab, d_unif)
            self.assertEqual(p['attack'], 'anti-agg-blend')
            with self.assertRaises(ValueError):
                paired_tier2(d_unif_aab, d_ni)

            # 3. rffl + wcap-1.5 + adap-1.5 under mr-subclip (0.0% attacker clip rate!)
            d_rffl_mr = run_fl.main([
                '--algorithm', 'rffl', '--adaptive-clip', '1.5', '--alpha-rep', '0.95', '--weight-cap', '1.5',
                '--attack', 'mr-subclip', '--adapt-lam', '1.5', '--n-attackers', '1',
                '--switch-frac', '0.5', '--attack-mode', 'continuous', *common,
            ])
            sm_mr = json.loads((d_rffl_mr / 'summary.json').read_text())
            st_mr = json.loads((d_rffl_mr / 'settings.json').read_text())
            self.assertEqual(sm_mr['clipping']['malicious_clip_rate_during_attack'], 0.0)
            self.assertEqual(st_mr['attack_info']['adapt_lam'], 1.5)
            self.assertEqual(st_mr['attack_info']['subclip_margin'], 0.99)

            # 4. Reference baselines & rffl-agg smoke under adaptive attacks
            for extra in (
                ['--algorithm', 'rffl-agg', '--adaptive-clip', '1.5', '--alpha-rep', '0.95', '--weight-cap', '1'],
                ['--algorithm', 'fltrust-local'],
                ['--algorithm', 'trimmed-mean', '--trim-k', '1'],
                ['--algorithm', 'multi-krum', '--krum-f', '1'],
            ):
                d_ref = run_fl.main([
                    *extra, '--attack', 'anti-agg-blend', '--blend-alpha', '0.5', '--adapt-lam', '1.5',
                    '--n-attackers', '1', '--switch-frac', '0.5', '--attack-mode', 'continuous', *common,
                ])
                self.assertTrue((d_ref / 'summary.json').exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
