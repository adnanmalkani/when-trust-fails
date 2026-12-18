"""Unit tests for non-trust robust baselines: coord-median, trimmed-mean (explicit trim_k), and multi-krum (fixed f)."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

import run_fl
from iot_fl.aggregation import coord_median, multi_krum, trimmed_mean
from iot_fl.attack_metrics import paired_tier2
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestRobustAggregatorsUnit(unittest.TestCase):
    def test_coord_median_odd_and_even_exact(self):
        # Odd N = 9: values 1..8 plus huge outlier 1000 -> sorted [1,2,3,4,5,6,7,8,1000], median = 5
        U_odd = torch.tensor([[1.0, -10.0], [2.0, -2.0], [3.0, -1.0], [4.0, 0.0], [5.0, 1.0],
                              [6.0, 2.0], [7.0, 3.0], [8.0, 4.0], [1000.0, 500.0]], dtype=torch.float32)
        g, d = coord_median(U_odd)
        torch.testing.assert_close(g, torch.tensor([5.0, 1.0]))
        self.assertAlmostEqual(float(d['weight'].sum()), 1.0, places=6)
        self.assertEqual(float(d['weight'][8]), 0.0)   # outlier never selected

        # Even N = 10: values [1,2,3,4,5,6,7,8,9,1000] -> exact midpoint average (5 + 6)/2 = 5.5
        U_even = torch.cat([U_odd[:8], torch.tensor([[9.0, 5.0], [1000.0, 500.0]])], dim=0)
        g2, d2 = coord_median(U_even)
        torch.testing.assert_close(g2, torch.tensor([5.5, 1.5]))
        self.assertAlmostEqual(float(d2['weight'].sum()), 1.0, places=6)
        self.assertEqual(float(d2['weight'][9]), 0.0)

    def test_trimmed_mean_exact_n10_and_n9_no_silent_zero_trim(self):
        # N = 10, trim_k = 1: [-100, 1, 2, 3, 4, 5, 6, 7, 8, 500] -> trims -100 and 500 -> mean(1..8) = 4.5
        col = torch.tensor([-100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 500.0])
        U10 = torch.stack([col, col * 2.0], dim=1)
        g1, d1 = trimmed_mean(U10, trim_k=1)
        torch.testing.assert_close(g1, torch.tensor([4.5, 9.0]))
        self.assertAlmostEqual(float(d1['weight'].sum()), 1.0, places=6)
        self.assertEqual(float(d1['weight'][0]), 0.0)
        self.assertEqual(float(d1['weight'][9]), 0.0)
        for i in range(1, 9):
            self.assertAlmostEqual(float(d1['weight'][i]), 1.0 / 8.0, places=6)

        # N = 10, trim_k = 2: trims {-100, 1} and {8, 500} -> keeps 2..7 -> mean = 4.5
        U10_2 = torch.tensor([[-100.0], [-50.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [400.0], [500.0]])
        g2, d2 = trimmed_mean(U10_2, trim_k=2)
        torch.testing.assert_close(g2, torch.tensor([4.5]))
        for i in (0, 1, 8, 9):
            self.assertEqual(float(d2['weight'][i]), 0.0)

        # N = 9 (src-ip size), trim_k = 1: MUST trim 1 from each tail (never silently round down to 0!)
        # [-100, 1, 2, 3, 4, 5, 6, 7, 500] -> keeps 1..7 (7 values) -> mean = 4.0
        U9 = torch.tensor([[-100.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [500.0]])
        g9, d9 = trimmed_mean(U9, trim_k=1)
        torch.testing.assert_close(g9, torch.tensor([4.0]))
        self.assertEqual(float(d9['weight'][0]), 0.0)
        self.assertEqual(float(d9['weight'][8]), 0.0)
        self.assertAlmostEqual(float(d9['weight'].sum()), 1.0, places=6)

        # Invalid trim_k guard
        with self.assertRaises(ValueError):
            trimmed_mean(U10, trim_k=5)
        with self.assertRaises(ValueError):
            trimmed_mean(U9, trim_k=-1)

    def test_multi_krum_exact_neighbors_and_selection_f1_and_f2(self):
        # Hand-computed N = 10, f = 1: k_nb = 10 - 1 - 2 = 7 neighbors, m = 9 selected
        # 9 honest clustered at 0.0 (indices 0..8, with slight spacing 0.0..0.08) + 1 outlier at 100.0 (index 9)
        honest = torch.tensor([[0.01 * i, 0.0] for i in range(9)], dtype=torch.float32)
        outlier = torch.tensor([[100.0, 0.0]], dtype=torch.float32)
        U10 = torch.cat([honest, outlier], dim=0)
        g, d = multi_krum(U10, f=1, m=9)
        self.assertFalse(bool(d['included'][9]))
        self.assertTrue(bool(d['included'][:9].all()))
        torch.testing.assert_close(g, honest.mean(0), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(d['weight'].sum()), 1.0, places=6)
        self.assertEqual(float(d['weight'][9]), 0.0)
        # Hand-verify exact score of client 0: sum of squared distances to its 7 closest neighbors (1..7):
        # sum_{j=1}^7 (0.01*j)^2 = 1e-4 * (1+4+9+16+25+36+49) = 140 * 1e-4 = 0.0140
        self.assertAlmostEqual(float(d['krum_scores'][0]), 0.0140, places=6)

        # Hand-computed N = 9 (src-ip), f = 1: k_nb = 9 - 1 - 2 = 6 neighbors, m = 8 selected
        U9 = torch.cat([honest[:8], outlier], dim=0)
        g9, d9 = multi_krum(U9, f=1)  # default m = N - f = 8
        self.assertFalse(bool(d9['included'][8]))
        self.assertEqual(int(d9['included'].sum()), 8)
        # Score of client 0 uses k_nb = 6 closest neighbors (1..6): 1e-4 * (1+4+9+16+25+36) = 0.0091
        self.assertAlmostEqual(float(d9['krum_scores'][0]), 0.0091, places=6)

        # Hand-computed N = 10, f = 2: k_nb = 10 - 2 - 2 = 6 neighbors, m = 8 selected
        # 8 honest (0..7) + 2 colluding outliers at [50.0, 0.0] and [50.1, 0.0] (indices 8, 9)
        # Outlier 8 has 1 close neighbor (9, dist^2=0.01) + 5 honest neighbors (~50^2 each) >> honest scores
        U10_f2 = torch.cat([honest[:8], torch.tensor([[50.0, 0.0], [50.1, 0.0]])], dim=0)
        g2, d2 = multi_krum(U10_f2, f=2, m=8)
        self.assertFalse(bool(d2['included'][8]))
        self.assertFalse(bool(d2['included'][9]))
        self.assertTrue(bool(d2['included'][:8].all()))
        torch.testing.assert_close(g2, honest[:8].mean(0), atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(d2['krum_scores'][0]), 0.0091, places=6)

        # Guard: N - f - 2 < 1 raises ValueError
        with self.assertRaises(ValueError):
            multi_krum(torch.zeros((5, 3)), f=3)


class TestRobustBaselinesEndToEndAndPairing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='test_robust_bl_'))
        cls.ds = cls.tmp / 'datasets'
        make_processed(cls.ds, 'ton-iot')
        cls.out = cls.tmp / 'results'

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, extra):
        argv = ['--dataset', 'ton-iot', '--task', 'multiclass', '--target-class', 'a', '--N', '10',
                '--partition', 'iid', '--lr', '0.5', '--batch-size', '32', '--E', '1', '--rounds', '2',
                '--eval-every', '1', '--seed', '1', '--datasets-root', str(self.ds),
                '--out', str(self.out), '--threads', '1', *extra]
        with redirect_stdout(io.StringIO()):
            return run_fl.main(argv)

    def test_end_to_end_and_strict_trimk_f_pairing(self):
        # Trimmed mean: tk1 vs tk2 separate folders and strict clean pairing
        d_tm1_cln = self._run(['--algorithm', 'trimmed-mean', '--trim-k', '1'])
        d_tm2_cln = self._run(['--algorithm', 'trimmed-mean', '--trim-k', '2'])
        d_tm2_att = self._run(['--algorithm', 'trimmed-mean', '--trim-k', '2',
                               '--attack', 'sign-flip', '--n-attackers', '2',
                               '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        self.assertNotEqual(d_tm1_cln, d_tm2_cln)
        self.assertIn('_tk1/', str(d_tm1_cln))
        self.assertIn('_tk2/', str(d_tm2_cln))
        p_ok = paired_tier2(d_tm2_att, d_tm2_cln)
        self.assertEqual(p_ok['algorithm'], 'trimmed-mean')
        with self.assertRaises(ValueError):
            paired_tier2(d_tm2_att, d_tm1_cln)   # mismatched trim_k MUST be rejected!

        # Multi-Krum: f1_m9 vs f2_m8 separate folders and strict clean pairing
        d_mk1_cln = self._run(['--algorithm', 'multi-krum', '--krum-f', '1'])
        d_mk2_cln = self._run(['--algorithm', 'multi-krum', '--krum-f', '2'])
        d_mk2_att = self._run(['--algorithm', 'multi-krum', '--krum-f', '2',
                               '--attack', 'model-replacement', '--n-attackers', '2',
                               '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        self.assertIn('_f1_m9/', str(d_mk1_cln))
        self.assertIn('_f2_m8/', str(d_mk2_cln))
        p_mk = paired_tier2(d_mk2_att, d_mk2_cln)
        self.assertEqual(p_mk['algorithm'], 'multi-krum')
        with self.assertRaises(ValueError):
            paired_tier2(d_mk2_att, d_mk1_cln)   # mismatched f/m MUST be rejected!

        # Coordinate-wise median clean + attacked
        d_cm_cln = self._run(['--algorithm', 'coord-median'])
        d_cm_att = self._run(['--algorithm', 'coord-median', '--attack', 'sign-flip',
                              '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        p_cm = paired_tier2(d_cm_att, d_cm_cln)
        self.assertEqual(p_cm['algorithm'], 'coord-median')

        # Reject --clip on robust local aggregators
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_fl.parse(['--dataset', 'ton-iot', '--algorithm', 'coord-median', '--N', '10', '--partition', 'iid',
                          '--lr', '0.5', '--E', '1', '--rounds', '60', '--clip', '3.0675', '--seed', '1'])

    def test_block6_grid_exact_340_unique_jobs(self):
        jobs = GRIDS['block6-robust-baselines']([1, 2, 3, 4, 5])
        self.assertEqual(len(jobs), 340)
        dirs = [str(job_dir(j)[0]) for j in jobs]
        self.assertEqual(len(dirs), len(set(dirs)))


if __name__ == '__main__':
    unittest.main()
