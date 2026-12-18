"""Unit and end-to-end tests for Block 8 AGR-agnostic Min-Max attack and trimmed-mean coordinate retention logging."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_fl  # noqa: E402
from iot_fl.aggregation import trimmed_mean  # noqa: E402
from iot_fl.attacks import (MINMAX_DEFAULT_DEV, MINMAX_DEV_TYPES, MINMAX_GAMMA_INIT, MINMAX_TOL,  # noqa: E402
                            minmax_attack, minmax_perturbation)
from iot_fl.grids import GRIDS  # noqa: E402


def _max_pairwise_dist(H):
    H64 = H.detach().double()
    return float(torch.cdist(H64, H64, p=2.0, compute_mode='donot_use_mm_for_euclid_dist').max().item())


def _max_dist_to_set(H, vec):
    H64 = H.detach().double()
    v64 = vec.detach().double().unsqueeze(0)
    return float(torch.linalg.vector_norm(H64 - v64, dim=1).max().item())


class TestMinMaxAttack(unittest.TestCase):
    def test_hand_computed_small_examples(self):
        # H = {[1, 0], [3, 0]} -> mean = [2, 0], d_max = 2.0
        # unit_vec: delta_p = [-1, 0]; Delta_m = [2 - gamma, 0]
        # max(|(2-gamma)-1|, |(2-gamma)-3|) = 1 + gamma <= 2  => exact gamma* = 1.0, Delta_m = [1.0, 0.0]
        U = torch.tensor([
            [1.0, 0.0],
            [3.0, 0.0],
            [99.0, -50.0],  # attacker placeholder
        ], dtype=torch.float64)
        U_orig = U.clone()
        V, diag = minmax_attack(U, mal_ids=[2], active_cids=[0, 1, 2], dev_type='unit_vec', gamma_init=10.0, tol=1e-5)
        self.assertTrue(torch.equal(U, U_orig))  # no in-place mutation
        self.assertLessEqual(abs(diag['gamma'] - 1.0), 1e-5)
        self.assertLess(abs(diag['max_benign_dist'] - 2.0), 1e-12)
        self.assertLessEqual(diag['max_mal_dist'], diag['max_benign_dist'] + 1e-12)
        self.assertTrue(torch.allclose(V[2], torch.tensor([1.0, 0.0], dtype=torch.float64), atol=2e-5))
        self.assertTrue(torch.equal(V[0], U[0]) and torch.equal(V[1], U[1]))

        # sign: mean = [2, 0] -> sign(mean) = [1, 0], delta_p = [-1, 0] => identical gamma* = 1.0
        V_s, diag_s = minmax_attack(U, mal_ids=[2], active_cids=[0, 1, 2], dev_type='sign', gamma_init=10.0, tol=1e-5)
        self.assertLessEqual(abs(diag_s['gamma'] - 1.0), 1e-5)
        self.assertTrue(torch.allclose(V_s[2], torch.tensor([1.0, 0.0], dtype=torch.float64), atol=2e-5))

        # std: H = {[1, 0], [3, 0]} -> unbiased std = [sqrt(2), 0], delta_p = [-sqrt(2), 0]
        # max distance = 1 + gamma * sqrt(2) <= 2 => exact gamma* = 1 / sqrt(2)
        V_std, diag_std = minmax_attack(U, mal_ids=[2], active_cids=[0, 1, 2], dev_type='std', gamma_init=10.0, tol=1e-5)
        expected_g = 1.0 / np.sqrt(2.0)
        self.assertLessEqual(abs(diag_std['gamma'] - expected_g), 1e-5)
        self.assertTrue(torch.allclose(V_std[2], torch.tensor([1.0, 0.0], dtype=torch.float64), atol=2e-5))

    def test_constraint_maximality_and_k2_identical_all_devs(self):
        for dev_type in MINMAX_DEV_TYPES:
            with self.subTest(dev_type=dev_type):
                torch.manual_seed(123)
                U = torch.randn(10, 64, dtype=torch.float32) * 0.5 + 0.1
                mal_ids = [2, 7]
                hon_ids = [i for i in range(10) if i not in mal_ids]
                tol = 1e-5
                V, diag = minmax_attack(U, mal_ids=mal_ids, active_cids=list(range(10)), dev_type=dev_type,
                                        gamma_init=MINMAX_GAMMA_INIT, tol=tol)
                H = U[hon_ids].double()
                mean_h, delta_p = minmax_perturbation(H, dev_type=dev_type)
                d_max = _max_pairwise_dist(H)

                # 1. Pairwise distance constraint strictly holds at chosen gamma
                g = diag['gamma']
                self.assertGreater(g, 0.0)
                cand_ok = mean_h + g * delta_p
                self.assertLessEqual(_max_dist_to_set(H, cand_ok), d_max + 1e-12)

                # 2. gamma is maximal within tolerance: gamma + tol strictly violates constraint
                cand_over = mean_h + (g + tol) * delta_p
                self.assertGreater(_max_dist_to_set(H, cand_over), d_max)

                # 3. k = 2 malicious updates are bit-identical; honest rows untouched
                self.assertTrue(torch.equal(V[mal_ids[0]], V[mal_ids[1]]))
                for hi in hon_ids:
                    self.assertTrue(torch.equal(V[hi], U[hi]))

    def test_large_scale_exceeding_initial_gamma(self):
        # Benign diameter = 100.0 with unit_vec -> exact gamma* = 50.0 > 2 * gamma_init (20.0)
        U = torch.tensor([[10.0, 0.0], [110.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
        V, diag = minmax_attack(U, mal_ids=[2], active_cids=[0, 1, 2], dev_type='unit_vec', gamma_init=10.0, tol=1e-5)
        self.assertLessEqual(abs(diag['gamma'] - 50.0), 1e-5)
        self.assertLessEqual(_max_dist_to_set(U[:2], V[2]), _max_pairwise_dist(U[:2]) + 1e-12)

    def test_active_set_scoping_and_stability_guards(self):
        # Inactive client 0 is huge outlier; active honest = [1, 2] -> must ignore client 0
        U = torch.tensor([
            [1000.0, 0.0],  # removed from active_cids
            [1.0, 0.0],
            [3.0, 0.0],
            [0.0, 0.0],     # attacker
        ], dtype=torch.float64)
        V, diag = minmax_attack(U, mal_ids=[3], active_cids=[1, 2, 3], dev_type='unit_vec', gamma_init=10.0, tol=1e-5)
        self.assertLessEqual(abs(diag['gamma'] - 1.0), 1e-5)
        self.assertLess(abs(diag['max_benign_dist'] - 2.0), 1e-12)

        # Degenerate identical honest vectors (zero std, zero diameter) -> finite fallback, gamma = 0
        U_zero = torch.ones(4, 5, dtype=torch.float32) * 2.0
        for dt in MINMAX_DEV_TYPES:
            Vz, dz = minmax_attack(U_zero, mal_ids=[3], active_cids=[0, 1, 2, 3], dev_type=dt)
            self.assertEqual(dz['gamma'], 0.0)
            self.assertTrue(torch.isfinite(Vz).all())
            self.assertTrue(torch.allclose(Vz[3], torch.ones(5) * 2.0))

        # Zero mean benign updates -> unit_vec and sign guard cleanly with gamma = 0, no NaN
        U_sym = torch.tensor([[1.0, -2.0], [-1.0, 2.0], [5.0, 5.0]], dtype=torch.float32)
        for dt in ('unit_vec', 'sign'):
            Vs, ds = minmax_attack(U_sym, mal_ids=[2], active_cids=[0, 1, 2], dev_type=dt)
            self.assertEqual(ds['gamma'], 0.0)
            self.assertTrue(torch.isfinite(Vs).all())
            self.assertTrue(torch.allclose(Vs[2], torch.zeros(2)))

    def test_trimmed_mean_kept_coord_frac_exact(self):
        # 5 clients, 4 coordinates, trim_k = 1 -> retained range per coord is [sorted[1], sorted[3]]
        U = torch.tensor([
            [1.0, 5.0, -10.0, 0.0],   # client 0: in range on coord 1 only -> 1/4 = 0.25
            [2.0, 5.0,   0.0, 1.0],   # client 1: in range on all 4 -> 1.0
            [3.0, 5.0,   1.0, 2.0],   # client 2: in range on all 4 -> 1.0
            [4.0, 5.0,   2.0, 3.0],   # client 3: in range on all 4 -> 1.0
            [100.0, 5.0, 2.0, 4.0],   # client 4: in range on coords 1, 2 -> 2/4 = 0.50
        ], dtype=torch.float32)
        g, diag = trimmed_mean(U, trim_k=1)
        expected_g = torch.tensor([3.0, 5.0, 1.0, 2.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(g, expected_g))
        expected_frac = torch.tensor([0.25, 1.0, 1.0, 1.0, 0.50], dtype=torch.float32)
        self.assertTrue(torch.allclose(diag['kept_coord_frac'], expected_frac, atol=1e-6))

    def test_block8_grid_count_and_cli_parsing(self):
        jobs = GRIDS['block8-minmax']((1, 2, 3, 4, 5))
        self.assertEqual(len(jobs), 70)
        algs = set()
        for j in jobs:
            a = run_fl.parse(j)
            self.assertEqual(a.attack, 'min-max')
            self.assertEqual(a.minmax_dev, MINMAX_DEFAULT_DEV)
            self.assertEqual(a.minmax_gamma_init, MINMAX_GAMMA_INIT)
            self.assertEqual(a.minmax_tol, MINMAX_TOL)
            self.assertEqual(a.switch_frac, 0.5)
            self.assertEqual(a.attack_mode, 'continuous')
            algs.add(a.algorithm)
        self.assertEqual(algs, {'rffl', 'fedavg-local', 'fltrust-local', 'trimmed-mean', 'multi-krum'})

        # Non-default perturbation vectors parse cleanly as CLI options
        for dt in MINMAX_DEV_TYPES:
            a = run_fl.parse([
                '--dataset', 'ton-iot', '--algorithm', 'trimmed-mean', '--trim-k', '1',
                '--N', '10', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                '--seed', '1', '--rounds', '4', '--lr', '0.5', '--E', '1',
                '--attack', 'min-max', '--minmax-dev', dt,
                '--n-attackers', '1', '--switch-frac', '0.5', '--attack-mode', 'continuous',
            ])
            self.assertEqual(a.minmax_dev, dt)

    @unittest.skipUnless((Path(__file__).resolve().parents[2] / 'datasets' / 'processed' / 'ton-iot' / 'v1' / 'gate_status.json').exists(), 'requires preprocessed ton-iot v1 dataset')
    def test_end_to_end_provenance_and_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            for alg, extra in (
                ('trimmed-mean', ['--trim-k', '2']),
                ('rffl', ['--adaptive-clip', '1.5', '--alpha-rep', '0.95', '--weight-cap', '1']),
            ):
                out_dir = run_fl.main([
                    '--dataset', 'ton-iot', '--algorithm', alg, *extra,
                    '--N', '10', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                    '--seed', '1', '--rounds', '4', '--lr', '0.5', '--E', '1', '--eval-every', '4',
                    '--attack', 'min-max', '--minmax-dev', 'unit_vec',
                    '--n-attackers', '2', '--switch-frac', '0.5', '--attack-mode', 'continuous',
                    '--threads', '2', '--out', tmp,
                ])
                settings = json.loads((out_dir / 'settings.json').read_text())
                summary = json.loads((out_dir / 'summary.json').read_text())
                self.assertEqual(settings['attack'], 'min-max')
                self.assertEqual(settings['attack_info']['minmax_dev'], 'unit_vec')
                self.assertEqual(settings['attack_info']['minmax_gamma_init'], MINMAX_GAMMA_INIT)
                self.assertEqual(settings['attack_info']['minmax_tol'], MINMAX_TOL)
                self.assertIn('provenance', settings)
                self.assertIn('commit', settings['provenance']['git'])
                self.assertTrue(settings['selfcheck']['passed'])
                self.assertIsNotNone(summary['attack']['minmax_gamma'])
                self.assertGreaterEqual(summary['attack']['minmax_gamma']['mean'], 0.0)
                if alg == 'trimmed-mean':
                    self.assertTrue((out_dir / 'kept_coord_frac.csv').exists())
                    self.assertIsNotNone(summary['attack']['mean_kept_coord_frac']['during'])
                    self.assertEqual(len(summary['attack']['mean_kept_coord_frac']['during']), 2)
                if alg == 'rffl':
                    self.assertTrue((out_dir / 'cos_cf.csv').exists())
                    self.assertIsNotNone(summary['attack']['mean_cos_cf']['during'])


if __name__ == '__main__':
    unittest.main()
