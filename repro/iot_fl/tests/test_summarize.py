"""summarize.py on synthetic result folders: statistics, frozen collapse definition and onset, reference matching,
seed handling, per-class recall, target-class metrics, RFFL min/max blocks, CLI output."""
import io
import json
import math
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from iot_fl.summarize import COLLAPSE_DROP, check_reference, collapse_onset, stats, summarize_setting

BASE = {'dataset': 'ton-iot', 'version': 'v1', 'task': 'multiclass', 'partition': 'dirichlet', 'alpha_dir': 0.5,
        'N': 10, 'min_client_size': 64, 'batch_size': 32}


def metrics(bal, f1=None, target=False, recall_b=0.5):
    m = {'n_rows': 100, 'accuracy': bal + 0.05, 'balanced_accuracy': bal, 'macro_f1': bal - 0.02 if f1 is None else f1,
         'detection_rate': 0.9, 'normal_fpr': 0.1, 'recall_Normal': 0.95, 'recall_a': bal, 'recall_b': recall_b}
    if target:
        m.update(target_recall=bal - 0.1, target_to_normal=1 - bal)
    return m


def make_run(setting, seed, algorithm, final_bal, curve=None, complete=True, target=False, rffl=False, **over):
    d = Path(setting) / 'seed{}'.format(seed)
    d.mkdir(parents=True)
    st = dict(BASE, algorithm=algorithm, seed=seed, **over)
    (d / 'settings.json').write_text(json.dumps(st))
    curve = curve or [(50, final_bal), (100, final_bal)]
    lines = ['round,split,balanced_accuracy']
    for r, v in curve:
        lines += ['{},val,{}'.format(r, v), '{},test,{}'.format(r, v)]
    (d / 'test.csv').write_text('\n'.join(lines) + '\n')
    if complete:
        final = {'test': metrics(final_bal, target=target), 'test_unseen': metrics(final_bal - 0.05, recall_b=float('nan')),
                 'val': metrics(final_bal + 0.01), 'round': curve[-1][0]}
        if rffl:
            final['test_min'], final['test_max'] = metrics(final_bal - 0.1), metrics(final_bal + 0.1)
        summ = {'final': final, 'best_on_validation': {'round': 50, 'val': metrics(final_bal + 0.02),
                                                       'test': metrics(final_bal + 0.01)},
                'wall_s': 10.0 + seed, 'all_zero_trust_rounds': 3 if algorithm == 'fltrust' else None}
        if rffl:
            summ['rffl_removal_rounds'] = {'4': 12} if seed == 1 else {}
        (d / 'summary.json').write_text(json.dumps(summ))
    return d


class TestPieces(unittest.TestCase):
    def test_stats_against_numpy(self):
        v = [0.61, 0.83, 0.79, 0.12, 0.80]
        s = stats(v)
        self.assertEqual(s['n'], 5)
        self.assertAlmostEqual(s['mean'], np.mean(v))
        self.assertAlmostEqual(s['std'], np.std(v, ddof=1))
        self.assertAlmostEqual(s['median'], np.median(v))
        q25, q75 = np.percentile(v, [25, 75])
        self.assertAlmostEqual(s['iqr'], q75 - q25)
        self.assertEqual(stats([0.5, float('nan'), None])['n'], 1)
        self.assertTrue(math.isnan(stats([0.5])['std']))

    def test_onset(self):
        r = [50, 100, 150, 200, 250]
        self.assertEqual(collapse_onset(r, [0.8, 0.5, 0.8, 0.5, 0.4], 0.6), 200)   # dip and recover does not count
        self.assertEqual(collapse_onset(r, [0.5, 0.5, 0.5, 0.5, 0.5], 0.6), 50)
        self.assertIsNone(collapse_onset(r, [0.5, 0.5, 0.5, 0.5, 0.7], 0.6))
        self.assertIsNone(collapse_onset(r, [0.6, 0.6, 0.6, 0.6, 0.6], 0.6))         # equal is not below

    def test_reference_rules(self):
        run = dict(BASE, algorithm='fltrust')
        check_reference(run, dict(BASE, algorithm='fedavg-sgd'))
        with self.assertRaisesRegex(ValueError, 'matching FedAvg'):
            check_reference(run, dict(BASE, algorithm='fedavg-local'))
        with self.assertRaisesRegex(ValueError, 'alpha_dir'):
            check_reference(run, dict(BASE, algorithm='fedavg-sgd', alpha_dir=0.1))
        with self.assertRaisesRegex(ValueError, 'no-attack'):
            check_reference(run, dict(BASE, algorithm='fedavg-sgd', attack='lf-target'))
        check_reference(dict(BASE, algorithm='rffl'), dict(BASE, algorithm='fedavg-local'))

    def test_reference_partition_dict_as_run_fl_writes_it(self):
        """run_fl.py stores partition as a dict with per-seed histograms/sizes: other seeds must still match, and a
        different kind must not (bug found 2026-12-05 on the Tier 1 results)."""
        def part(kind, sizes):
            return {'kind': kind, 'alpha_dir': 0.5, 'min_size': 64, 'redraws': 0, 'sizes': sizes,
                    'class_histograms': [[s, 0] for s in sizes]}
        run = dict(BASE, algorithm='fltrust', seed=1, partition=part('dirichlet', [10, 90]))
        check_reference(run, dict(BASE, algorithm='fedavg-sgd', seed=2, partition=part('dirichlet', [70, 30])))
        with self.assertRaisesRegex(ValueError, 'partition'):
            check_reference(run, dict(BASE, algorithm='fedavg-sgd', seed=2, partition=part('iid', [50, 50])))


class TestSummarizeSetting(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ref = self.tmp / 'fedavg'
        for k, v in zip(range(1, 6), (0.80, 0.82, 0.78, 0.81, 0.79)):       # reference mean 0.80 -> threshold 0.60
            make_run(self.ref, k, 'fedavg-sgd', v)
        make_run(self.ref, 0, 'fedavg-sgd', 0.10)                           # tuning seed: must be ignored

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_collapse_counts_threshold_and_onsets(self):
        s = self.tmp / 'fltrust'
        make_run(s, 1, 'fltrust', 0.75)
        make_run(s, 2, 'fltrust', 0.10, curve=[(50, 0.7), (100, 0.3), (150, 0.1)])
        make_run(s, 3, 'fltrust', 0.5999)                                   # just below -> collapsed
        make_run(s, 4, 'fltrust', 0.6001)                                   # just above -> not
        make_run(s, 5, 'fltrust', 0.10, curve=[(50, 0.2), (100, 0.7), (150, 0.1)])
        make_run(s, 6, 'fltrust', 0.9, complete=False)                      # incomplete
        out = summarize_setting(s, self.ref)
        c = out['collapse']
        self.assertAlmostEqual(c['reference_mean'], 0.80)
        self.assertAlmostEqual(c['threshold'], 0.80 - COLLAPSE_DROP)
        self.assertEqual(c['reference_seeds'], [1, 2, 3, 4, 5])
        flags = {p['seed']: p['collapsed'] for p in c['per_seed']}
        self.assertEqual(flags, {1: False, 2: True, 3: True, 4: False, 5: True})
        self.assertEqual(c['n_collapsed'], 3)
        self.assertAlmostEqual(c['proportion_collapsed'], 0.6)
        onsets = {p['seed']: p['onset_round'] for p in c['per_seed']}
        self.assertEqual((onsets[2], onsets[5], onsets[1]), (100, 150, None))
        self.assertEqual(out['seeds'], [1, 2, 3, 4, 5])
        self.assertEqual(len(out['incomplete']), 1)
        bal = out['final']['test']['balanced_accuracy']
        vals = [0.75, 0.10, 0.5999, 0.6001, 0.10]
        self.assertEqual(bal['values'], vals)
        self.assertAlmostEqual(bal['median'], np.median(vals))
        self.assertAlmostEqual(bal['std'], np.std(vals, ddof=1))
        self.assertEqual(out['all_zero_trust_rounds']['values'], [3] * 5)

    def test_reference_mismatch_refused(self):
        s = self.tmp / 'rffl'
        make_run(s, 1, 'rffl', 0.7, rffl=True)
        with self.assertRaisesRegex(ValueError, 'matching FedAvg'):
            summarize_setting(s, self.ref)                                  # rffl needs fedavg-local

    def test_per_class_target_and_rffl_blocks(self):
        s = self.tmp / 'rffl_ok'
        ref_local = self.tmp / 'fedavg_local'
        for k in (1, 2, 3):
            make_run(ref_local, k, 'fedavg-local', 0.8)
            make_run(s, k, 'rffl', 0.7 + 0.01 * k, target=True, rffl=True)
        out = summarize_setting(s, ref_local)
        t = out['final']['test']
        self.assertIn('recall_a', t)
        self.assertAlmostEqual(t['target_to_normal']['mean'], np.mean([0.29, 0.28, 0.27]))
        self.assertEqual(out['final']['test_unseen']['recall_b']['n'], 0)           # all NaN: skipped, n = 0
        self.assertIn('test_min', out['final'])
        self.assertAlmostEqual(out['final']['test_max']['balanced_accuracy']['mean'], np.mean([0.81, 0.82, 0.83]))
        self.assertEqual(out['rffl_removal_rounds'], {'1': {'4': 12}, '2': {}, '3': {}})
        self.assertEqual(out['best_on_validation']['round']['values'], [50, 50, 50])
        self.assertEqual(out['collapse']['n_collapsed'], 0)

    def test_last5_secondary_metric(self):
        s = self.tmp / 'curve'
        curve = [(25 * k, v) for k, v in enumerate([0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.6, 0.5], start=1)]
        make_run(s, 1, 'fedavg-sgd', 0.5, curve=curve)
        make_run(s, 2, 'fedavg-sgd', 0.7, curve=[(25, 0.7), (50, 0.7)])          # fewer than 5 evaluations
        out = summarize_setting(s)
        l5 = out['last5']['test']['balanced_accuracy']
        self.assertAlmostEqual(l5['values'][0], np.mean([0.9, 0.8, 0.7, 0.6, 0.5]))
        self.assertAlmostEqual(l5['values'][1], 0.7)
        self.assertEqual(out['last5']['test']['first_round']['values'], [100, 25])
        self.assertEqual(out['final']['test']['balanced_accuracy']['values'], [0.5, 0.7])   # headline unchanged

    def test_seed0_only_when_asked_and_cli(self):
        import summarize
        out = summarize_setting(self.ref)
        self.assertEqual(out['seeds'], [1, 2, 3, 4, 5])
        self.assertEqual(summarize_setting(self.ref, include_seed0=True)['seeds'], [0, 1, 2, 3, 4, 5])
        with redirect_stdout(io.StringIO()) as buf:
            summarize.main([str(self.ref)])
        self.assertIn('balanced_accuracy', buf.getvalue())
        written = json.loads((self.ref / 'seeds_summary.json').read_text())
        self.assertEqual(written['n_runs'], 5)
        self.assertNotIn('collapse', written)


if __name__ == '__main__':
    unittest.main()
