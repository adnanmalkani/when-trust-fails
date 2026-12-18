"""Block 2 unit tests: RFFL aggregation-only ablation (rffl-agg)."""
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

import run_fl
from iot_fl import data_fl
from iot_fl.attack_metrics import paired_tier2
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestRFFLAggregationOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='test_rffl_agg_'))
        cls.datasets_root = cls.tmp / 'datasets'
        make_processed(cls.datasets_root, 'edge-ml')
        cls.out = cls.tmp / 'results'

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, extra):
        argv = ['--dataset', 'edge-ml', '--task', 'multiclass', '--target-class', 'a', '--N', '5', '--partition', 'iid',
                '--lr', '0.3', '--batch-size', '32', '--E', '1', '--eval-every', '1',
                '--seed', '1', '--datasets-root', str(self.datasets_root), '--out', str(self.out),
                '--threads', '1', *extra]
        buf = io.StringIO()
        with redirect_stdout(buf):
            return run_fl.main(argv)

    def test_cli_validation_and_folder_isolation(self):
        a_full = run_fl.parse(['--dataset', 'ton-iot', '--algorithm', 'rffl', '--N', '10', '--partition', 'iid',
                               '--rounds', '60', '--lr', '0.5', '--E', '1', '--clip', '3.0675', '--seed', '1'])
        a_agg = run_fl.parse(['--dataset', 'ton-iot', '--algorithm', 'rffl-agg', '--N', '10', '--partition', 'iid',
                              '--rounds', '60', '--lr', '0.5', '--E', '1', '--clip', '3.0675', '--seed', '1'])
        d_full = run_fl.run_dir(a_full, 'multiclass')
        d_agg = run_fl.run_dir(a_agg, 'multiclass')
        self.assertNotEqual(d_full, d_agg)
        self.assertIn('/rffl/', str(d_full))
        self.assertIn('/rffl-agg/', str(d_agg))

        # Released reward-index flag is rejected on rffl-agg (no reward loop)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_fl.parse(['--dataset', 'ton-iot', '--algorithm', 'rffl-agg', '--N', '10', '--partition', 'iid',
                          '--rounds', '60', '--lr', '0.5', '--E', '1', '--clip', '3.0675', '--seed', '1',
                          '--rffl-index', 'released'])

    def test_shared_model_no_topq_and_round0_reputation_parity(self):
        """Round 0 starts from the exact same shared model in rffl and rffl-agg, so clipping, aggregate update,
        cosine similarities, and reputation updates must match bit-for-bit on round 0; afterwards rffl-agg uses a
        shared global model without mask_layerwise_topq or per-participant models."""
        d_full = self._run(['--algorithm', 'rffl', '--rounds', '4', '--clip', '1.0', '--alpha-rep', '0.95'])
        with mock.patch.object(run_fl, 'mask_layerwise_topq', side_effect=AssertionError('must not sparsify')):
            d_agg = self._run(['--algorithm', 'rffl-agg', '--rounds', '4', '--clip', '1.0', '--alpha-rep', '0.95'])

        # Folder isolation
        self.assertNotEqual(d_full, d_agg)
        self.assertEqual(d_agg.parents[3].name, 'rffl-agg')
        self.assertEqual(d_full.parents[3].name, 'rffl')

        # No per-participant evaluations or top-q reward files in rffl-agg
        self.assertTrue((d_full / 'test_participants.csv').exists())
        self.assertTrue((d_full / 'q.csv').exists())
        self.assertTrue((d_full / 'q_applied.csv').exists())
        self.assertFalse((d_agg / 'test_participants.csv').exists())
        self.assertFalse((d_agg / 'q.csv').exists())
        self.assertFalse((d_agg / 'q_applied.csv').exists())

        # Settings metadata clearly marks aggregation-only ablation
        st_agg = json.loads((d_agg / 'settings.json').read_text())
        self.assertEqual(st_agg['rffl']['mode'], 'aggregation_only')
        self.assertEqual(st_agg['rffl']['sparsify'], 'none (shared global model)')

        # Round-0 exact parity for cos, trust, weight, norm, clipped
        for fname in ('cos.csv', 'trust.csv', 'weight.csv', 'norm.csv', 'clipped.csv'):
            r0_full = np.genfromtxt(d_full / fname, delimiter=',', skip_header=1)[0]
            r0_agg = np.genfromtxt(d_agg / fname, delimiter=',', skip_header=1)[0]
            np.testing.assert_allclose(r0_agg, r0_full, atol=1e-7, rtol=1e-7, err_msg=fname)

        # Round-1 test metrics differ from full RFFL because full RFFL adds local delta_i + masked g per client,
        # whereas rffl-agg updates w <- w + g directly
        s_agg = json.loads((d_agg / 'summary.json').read_text())
        self.assertIsNotNone(s_agg['final']['test']['balanced_accuracy'])
        self.assertIsInstance(s_agg['rffl_removal_rounds'], dict)

    def test_removal_counterfactual_and_defenses_on_rffl_agg(self):
        """rffl-agg preserves removal at t >= 10 under sign-flip, logs cos_cf.csv, supports paired_tier2,
        and supports both --weight-cap and --adaptive-clip."""
        d_cln = self._run(['--algorithm', 'rffl-agg', '--rounds', '14', '--clip', '1.0', '--alpha-rep', '0.5',
                           '--tag', 'rem'])
        d_att = self._run(['--algorithm', 'rffl-agg', '--rounds', '14', '--clip', '1.0', '--alpha-rep', '0.5',
                           '--attack', 'sign-flip', '--sf-lambda', '1',
                           '--switch-frac', '0', '--attack-mode', 'continuous', '--tag', 'rem'])
        self.assertTrue((d_att / 'cos_cf.csv').exists())
        s_att = json.loads((d_att / 'summary.json').read_text())
        att_id = s_att['attack']['attackers'][0]
        # Sign-flipper at alpha_rep=0.5 should be removed at round 10
        self.assertEqual(s_att['rffl_removal_rounds'].get(str(att_id)), 10)
        self.assertIsNotNone(s_att['attack']['mean_cos_cf']['during'])

        # paired_tier2 works cleanly for rffl-agg (shared global model, honest_set=None)
        p = paired_tier2(d_att, d_cln)
        self.assertEqual(p['algorithm'], 'rffl-agg')
        self.assertIsNone(p['honest_set'])
        self.assertIn('d_balanced_accuracy', p['damage']['final'])

        # Defenses (--weight-cap and --adaptive-clip) work on rffl-agg
        d_def = self._run(['--algorithm', 'rffl-agg', '--rounds', '3', '--adaptive-clip', '1.5',
                           '--weight-cap', '1', '--alpha-rep', '0.95', '--tag', 'def'])
        self.assertTrue((d_def / 'defense.csv').exists())
        self.assertTrue((d_def / 'capped.csv').exists())
        self.assertTrue((d_def / 'clipped.csv').exists())


if __name__ == '__main__':
    unittest.main()
