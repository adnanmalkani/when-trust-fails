"""Unit tests for Block 9 attacker-excluded clean control (--attack clean-dropout)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_fl  # noqa: E402
from iot_fl.attack_metrics import matched_metrics  # noqa: E402
from iot_fl.grids import GRIDS  # noqa: E402
from iot_fl.rffl import RFFLState, exclude_rffl_clients, rffl_round  # noqa: E402


class TestCleanDropoutControl(unittest.TestCase):
    def test_exclude_rffl_clients_renormalizes_and_zeros_excluded(self):
        state = RFFLState(10)
        raw_rs = torch.tensor([0.05, 0.10, 0.08, 0.12, 0.07, 0.15, 0.13, 0.09, 0.11, 0.10], dtype=torch.float32)
        state.rs = raw_rs / raw_rs.sum()
        excluded = 6
        removed = exclude_rffl_clients(state, [excluded])
        self.assertEqual(removed, [excluded])
        self.assertNotIn(excluded, state.R_set)
        self.assertEqual(len(state.R_set), 9)
        self.assertEqual(float(state.rs[excluded].item()), 0.0)
        self.assertAlmostEqual(float(state.rs.sum().item()), 1.0, places=6)

        # Verify exact proportional renormalization over remaining 9 clients
        honest = [i for i in range(10) if i != excluded]
        expected_hon = raw_rs[honest] / raw_rs[honest].sum()
        self.assertTrue(torch.allclose(state.rs[honest], expected_hon, atol=1e-6))

        # Verify subsequent rffl_round gives zero weight and zero reward to excluded client
        torch.manual_seed(0)
        deltas = torch.randn(10, 16)
        u_expected = sum((deltas[p] * state.rs[p] for p in honest), torch.zeros(16))
        u, diag = rffl_round(deltas, state, t=30, alpha=0.95, threshold=1.0 / 3.0,
                             round0_weights=torch.full((10,), 0.1))
        self.assertTrue(torch.allclose(u, u_expected, atol=1e-6))
        self.assertEqual(float(diag['weights'][excluded].item()), 0.0)
        self.assertEqual(float(diag['q'][excluded].item()), 0.0)
        self.assertEqual(float(diag['rs'][excluded].item()), 0.0)
        self.assertNotIn(excluded, diag['active'])

    def test_cli_validation_for_clean_dropout(self):
        # Unsupported algorithm rejected
        with self.assertRaises(SystemExit):
            run_fl.parse([
                '--dataset', 'ton-iot', '--algorithm', 'fltrust-local',
                '--N', '10', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                '--seed', '1', '--rounds', '4', '--lr', '0.5', '--E', '1',
                '--attack', 'clean-dropout', '--n-attackers', '1',
                '--switch-frac', '0.5', '--attack-mode', 'continuous',
            ])
        # Trimmed-mean 2 * trim_k >= N - n_attackers rejected (N=5, k=1 -> 4 honest, trim_k=2 invalid)
        with self.assertRaises(SystemExit):
            run_fl.parse([
                '--dataset', 'ton-iot', '--algorithm', 'trimmed-mean', '--trim-k', '2',
                '--N', '5', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                '--seed', '1', '--rounds', '4', '--lr', '0.5', '--E', '1',
                '--attack', 'clean-dropout', '--n-attackers', '1',
                '--switch-frac', '0.5', '--attack-mode', 'continuous',
            ])

    def test_block9_grid_has_15_unique_jobs(self):
        jobs = GRIDS['block9-clean-dropout']((1, 2, 3, 4, 5), 'IOT_results')
        self.assertEqual(len(jobs), 15)
        algs = [j[j.index('--algorithm') + 1] for j in jobs]
        self.assertEqual(algs.count('rffl'), 5)
        self.assertEqual(algs.count('fedavg-local'), 5)
        self.assertEqual(algs.count('trimmed-mean'), 5)
        for j in jobs:
            self.assertEqual(j[j.index('--attack') + 1], 'clean-dropout')
            self.assertEqual(j[j.index('--switch-frac') + 1], '0.5')
            self.assertEqual(j[j.index('--n-attackers') + 1], '1')

    @unittest.skipUnless((Path(__file__).resolve().parents[2] / 'datasets' / 'processed' / 'ton-iot' / 'v1' / 'gate_status.json').exists(), 'requires preprocessed ton-iot v1 dataset')
    def test_pre_onset_parity_and_post_onset_active_sets_all_three_arms(self):
        # 4 rounds with switch_frac=0.5 -> onset t=2; pre-onset completed rounds 1 and 2 must match clean exactly.
        arms = [
            ('rffl', ['--clip', '3.0675', '--alpha-rep', '0.95']),
            ('fedavg-local', ['--adaptive-clip', '1.5', '--uniform-weights']),
            ('trimmed-mean', ['--trim-k', '1']),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for alg, extra in arms:
                base = [
                    '--dataset', 'ton-iot', '--algorithm', alg, *extra,
                    '--N', '10', '--partition', 'dirichlet', '--alpha-dir', '0.5',
                    '--seed', '1', '--rounds', '4', '--lr', '0.5', '--E', '1', '--eval-every', '1',
                    '--threads', '2', '--out', tmp,
                ]
                clean_dir = run_fl.main(base)
                ctrl_dir = run_fl.main([
                    *base, '--attack', 'clean-dropout', '--n-attackers', '1',
                    '--switch-frac', '0.5', '--attack-mode', 'continuous',
                ])
                self.assertIn('clean-dropout_k1_s0.5_cont', str(ctrl_dir))
                settings = json.loads((ctrl_dir / 'settings.json').read_text())
                summary = json.loads((ctrl_dir / 'summary.json').read_text())
                self.assertTrue(settings['selfcheck']['passed'])
                self.assertEqual(settings['attack'], 'clean-dropout')
                self.assertEqual(settings['attack_info']['start'], 2)
                mal = settings['attack_info']['attackers']
                self.assertEqual(mal, [6])  # seed 1 TON-IoT dir0.5 attacker
                hon = [c for c in range(10) if c != mal[0]]
                self.assertEqual(summary['clean_dropout_rounds'], {'6': 2})

                # 1. Exact pre-onset parity at completed round 2 (after t=0,1 before onset t=2)
                hon_arg = hon if alg == 'rffl' else None
                m_clean_r2 = matched_metrics(clean_dir, 2, hon_arg)
                m_ctrl_r2 = matched_metrics(ctrl_dir, 2, hon_arg)
                for key in ('balanced_accuracy', 'target_recall', 'recall_dos', 'recall_ddos'):
                    self.assertAlmostEqual(
                        float(m_ctrl_r2[key]), float(m_clean_r2[key]), places=12,
                        msg=f'{alg} pre-onset mismatch on {key}',
                    )

                # Pre-onset weights (t=0,1) must match clean bit-for-bit
                w_cln = pd.read_csv(clean_dir / 'weight.csv').iloc[:2, 1:].to_numpy(dtype=np.float64)
                w_ctr = pd.read_csv(ctrl_dir / 'weight.csv').iloc[:2, 1:].to_numpy(dtype=np.float64)
                self.assertTrue(np.allclose(w_ctr, w_cln, atol=1e-7), f'{alg} pre-onset weights differ')

                # 2. Post-onset (t=2,3) active-set invariants
                w_post = pd.read_csv(ctrl_dir / 'weight.csv').iloc[2:, 1:].to_numpy(dtype=np.float64)
                inc_post = pd.read_csv(ctrl_dir / 'included.csv').iloc[2:, 1:].to_numpy(dtype=np.float64)
                # Dropped client weight == 0 and included == 0 in every post-onset round
                self.assertTrue(np.all(w_post[:, mal[0]] == 0.0), f'{alg} nonzero weight on dropped client')
                self.assertTrue(np.all(inc_post[:, mal[0]] == 0.0), f'{alg} dropped client marked included')
                # Honest weights sum to 1.0 in every post-onset round
                self.assertTrue(np.allclose(w_post[:, hon].sum(axis=1), 1.0, atol=1e-6))

                if alg == 'rffl':
                    # RFFL keeps 9 active honest clients (none removed at t<10) and gives q=0 to dropped client
                    self.assertTrue(np.all(inc_post[:, hon] == 1.0))
                    q_post = pd.read_csv(ctrl_dir / 'q.csv').iloc[2:, 1:].to_numpy(dtype=np.float64)
                    self.assertTrue(np.all(q_post[:, mal[0]] == 0.0))
                    # Dropped client is recorded in clean_dropout_rounds, NOT rffl_removal_rounds
                    self.assertEqual(summary['rffl_removal_rounds'], {})

                elif alg == 'fedavg-local':
                    # Exact 1/9 weights on the 9 honest clients
                    self.assertTrue(np.allclose(w_post[:, hon], 1.0 / 9.0, atol=1e-6))
                    self.assertTrue(np.all(inc_post[:, hon] == 1.0))
                    # Adaptive clip threshold must equal 1.5 * median(9 honest norms)
                    norms = pd.read_csv(ctrl_dir / 'norm.csv').iloc[2:, 1:].to_numpy(dtype=np.float64)
                    def_df = pd.read_csv(ctrl_dir / 'defense.csv').iloc[2:]
                    for row_i in range(2):
                        med9 = float(np.median(norms[row_i, hon]))
                        self.assertAlmostEqual(float(def_df['median_active_norm'].iloc[row_i]), med9, places=5)
                        self.assertAlmostEqual(float(def_df['clip_threshold'].iloc[row_i]), 1.5 * med9, places=5)

                elif alg == 'trimmed-mean':
                    # k_trim=1 over 9 honest clients -> 7 kept per coord; dropped client has 0 kept_coord_frac
                    kcf_post = pd.read_csv(ctrl_dir / 'kept_coord_frac.csv').iloc[2:, 1:].to_numpy(dtype=np.float64)
                    self.assertTrue(np.all(kcf_post[:, mal[0]] == 0.0))
                    self.assertTrue(np.all(kcf_post[:, hon] > 0.0))
                    # Every honest client's kept_coord_frac should average around 7/9 across coordinates
                    self.assertAlmostEqual(float(kcf_post[:, hon].sum(axis=1).mean()), 7.0, delta=0.5)


if __name__ == '__main__':
    unittest.main()
