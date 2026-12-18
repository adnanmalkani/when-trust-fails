"""Tier 2: sign-flip and model replacement (update transform, schedule, attacker rule shared with Tier 1), the declared
metrics (time to exclusion, weight retained, window evaluation round, matched-set damage), and end-to-end runs of all
four algorithms on the synthetic gated data (target class 'b')."""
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
from iot_fl.attack_metrics import (matched_metrics, metric_window, paired_tier2, time_to_exclusion, weight_retained,
                                   window_eval_round)
from iot_fl.attacks import manipulate_updates, update_factor
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestTransform(unittest.TestCase):
    def test_factor(self):
        self.assertEqual(update_factor('sign-flip', 1.0, None), -1.0)
        self.assertEqual(update_factor('sign-flip', 2.5, None), -2.5)
        self.assertEqual(update_factor('model-replacement', None, 10), 10.0)
        self.assertIsNone(update_factor('lf-target'))
        self.assertIsNone(update_factor('none'))

    def test_only_attacker_rows_change(self):
        U = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        V = manipulate_updates(U, [1, 3], -2.0)
        np.testing.assert_array_equal(V[[0, 2]].numpy(), U[[0, 2]].numpy())
        np.testing.assert_array_equal(V[[1, 3]].numpy(), -2 * U[[1, 3]].numpy())
        self.assertEqual(U[1, 0].item(), 3.0)                         # input untouched
        self.assertIs(manipulate_updates(U, [1], None), U)             # lf-target: the same tensor
        self.assertIs(manipulate_updates(U, [], 5.0), U)


class TestMetrics(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(metric_window(60, True), 5)
        self.assertEqual(metric_window(4250, False), 71)
        self.assertEqual(metric_window(1500, False), 25)
        # TON FedSGD (eval every 25): s + 71 rounded up to the evaluation grid
        self.assertEqual([window_eval_round(s, 71, 25, 4250) for s in (0, 1063, 2125, 3188)], [75, 1150, 2200, 3275])
        self.assertEqual([window_eval_round(s, 25, 25, 1500) for s in (0, 375, 750, 1125)], [25, 400, 775, 1150])
        self.assertEqual([window_eval_round(s, 5, 1, 60) for s in (0, 15, 30, 45)], [5, 20, 35, 50])
        self.assertEqual(window_eval_round(58, 5, 1, 60), 60)          # capped at T

    def test_time_to_exclusion(self):
        N = 5                                                          # threshold 0.1
        w = [0.2] * 10 + [0.15, 0.05, 0.3] + [0.2] * 7
        r = time_to_exclusion(w, 10, N)
        self.assertEqual((r['tte'], r['censored'], r['round'], r['via']), (1, False, 11, 'weight'))
        self.assertAlmostEqual(r['threshold'], 0.1)
        r = time_to_exclusion(w, 10, N, removal_round=10)              # removal earlier than the weight drop
        self.assertEqual((r['tte'], r['via']), (0, 'removal'))
        r = time_to_exclusion([0.2] * 20, 10, N)                       # never: censored at T
        self.assertEqual((r['tte'], r['censored'], r['round']), (10, True, None))
        r = time_to_exclusion([0.2] * 9 + [0.05] * 11, 10, N)          # already below before the switch
        self.assertTrue(r['excluded_before_switch'])
        self.assertEqual(r['tte'], 0)
        r = time_to_exclusion([0.2] * 20, 10, N, removal_round=4)      # removed before s (weight logs say otherwise)
        self.assertTrue(r['excluded_before_switch'])
        self.assertTrue(r['censored'])
        self.assertFalse(time_to_exclusion([0.2] * 20, 0, N)['excluded_before_switch'])
        # smoothed (secondary): a single noisy dip does not count, a sustained drop does
        noisy = [0.2] * 10 + [0.05, 0.3, 0.2, 0.2, 0.2] + [0.06] * 5
        self.assertEqual(time_to_exclusion(noisy, 10, N)['tte'], 0)
        r = time_to_exclusion(noisy, 10, N, smooth=3)
        self.assertEqual((r['tte'], r['round']), (5, 15))        # [14, 17) has mean 0.107 (not below); [15, 18) 0.06
        self.assertTrue(time_to_exclusion([0.2] * 20, 10, N, smooth=3)['censored'])

    def test_weight_retained(self):
        w = [0.2] * 10 + [0.1] * 5 + [0.0] * 5
        r = weight_retained(w, 10, 5)
        self.assertAlmostEqual(r['retained'], 0.5)
        self.assertAlmostEqual(r['pre_mean'], 0.2)
        self.assertTrue(np.isnan(weight_retained(w, 0, 5)['retained']))


class TestTier2Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, algorithm, *extra, clip='1.0'):
        import run_fl
        local = algorithm in ('fedavg-local', 'rffl')
        argv = ['--dataset', 'synth', '--algorithm', algorithm, '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', '12' if local else '20', '--lr', '0.2',
                '--eval-every', '1' if local else '5', '--target-class', 'b', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out)]
        if local:
            argv += ['--E', '1', '--clip', clip]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv + list(extra))

    @staticmethod
    def mat(d, name):
        return np.loadtxt(Path(d) / (name + '.csv'), delimiter=',', skiprows=1, ndmin=2)[:, 1:]

    @staticmethod
    def lines(d, name):
        return (Path(d) / name).read_text().splitlines()

    def check(self, alg, attack, extra, clip='1.0'):
        tag = '{}-{}-{}'.format(alg, attack, '-'.join(extra) or 'default')
        clean = self._run('clean-' + tag, alg, clip=clip)
        att = self._run('att-' + tag, alg, '--attack', attack, *extra, '--switch-frac', '0.5', '--attack-mode',
                        'continuous', clip=clip)
        st = json.loads((att / 'settings.json').read_text())
        info = st['attack_info']
        mal, s = info['attackers'][0], info['start']
        # same attacker as the Tier 1 rule (same stream), whatever the attack
        lf = self._run('lf-' + tag, alg, '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode',
                       'continuous', clip=clip)
        self.assertEqual(json.loads((lf / 'settings.json').read_text())['attack_info']['attackers'], [mal])
        # identical to the clean run before the switch
        files = ['weight.csv', 'norm.csv', 'included.csv'] + (['cos.csv', 'trust.csv'] if alg in ('fltrust', 'rffl')
                                                               else []) + (['q_applied.csv'] if alg == 'rffl' else [])
        for n in files:
            self.assertEqual(self.lines(clean, n)[:1 + s], self.lines(att, n)[:1 + s], '{} {}'.format(tag, n))
        summ = json.loads((att / 'summary.json').read_text())['attack']
        self.assertIn(str(mal), summ['time_to_exclusion'])
        self.assertEqual(summ['metric_window'], 5 if alg in ('fedavg-local', 'rffl') else 1)
        return clean, att, lf, mal, s

    # ---- sign-flip: at the switch round the model, minibatches and the attacker's honest update equal the clean run's,
    # so the received update is exactly -lambda times the clean one ----
    def test_sign_flip_fedsgd_and_fltrust(self):
        for alg in ('fedavg-sgd', 'fltrust'):
            clean, att, _, mal, s = self.check(alg, 'sign-flip', ['--sf-lambda', '2'])
            self.assertIn('sf-l2_k1_s0.5_cont', str(att))
            np.testing.assert_allclose(self.mat(att, 'norm')[s, mal], 2 * self.mat(clean, 'norm')[s, mal], rtol=1e-5)
            if alg == 'fltrust':
                np.testing.assert_allclose(self.mat(att, 'cos')[s, mal], -self.mat(clean, 'cos')[s, mal], atol=1e-6)
                honest = [c for c in range(4) if c != mal]
                np.testing.assert_allclose(self.mat(att, 'cos')[s, honest], self.mat(clean, 'cos')[s, honest], atol=1e-6)

    def test_sign_flip_local_protocols(self):
        for alg in ('fedavg-local', 'rffl'):
            clean, att, _, mal, s = self.check(alg, 'sign-flip', [], clip='100')       # no clipping: norms comparable
            np.testing.assert_allclose(self.mat(att, 'norm')[s, mal], self.mat(clean, 'norm')[s, mal], rtol=1e-5)
            if alg == 'rffl':
                # the attacker's server-side cosine falls at the switch. It need not turn negative: RFFL's aggregate
                # includes the attacker's own (weighted) update, so its cosine keeps a self-term (synthetic case:
                # 0.78 -> 0.23 at weight 0.29)
                self.assertLess(self.mat(att, 'cos')[s, mal], self.mat(clean, 'cos')[s, mal] - 0.3)
                # honest participants are reported, the attacker is not
                parts = {int(l.split(',')[2]) for l in self.lines(att, 'test_participants.csv')[1:]}
                self.assertEqual(parts, set(range(4)) - {mal})

    # ---- model replacement: at the switch the attacker's poisoned update equals the lf-target run's, boosted ----
    def test_model_replacement_fedsgd_and_fltrust(self):
        for alg in ('fedavg-sgd', 'fltrust'):
            clean, att, lf, mal, s = self.check(alg, 'model-replacement', ['--mr-boost', '10'])
            self.assertIn('mr-b_g10_k1_s0.5_cont', str(att))
            np.testing.assert_allclose(self.mat(att, 'norm')[s, mal], 10 * self.mat(lf, 'norm')[s, mal], rtol=1e-5)
            if alg == 'fltrust':      # rescaling to |g0| removes the boost: same cosine, trust and weight as lf-target
                for n in ('cos', 'trust', 'weight'):
                    np.testing.assert_allclose(self.mat(att, n)[s], self.mat(lf, n)[s], atol=1e-6, err_msg=n)

    def test_model_replacement_default_boost_and_clipping(self):
        for alg in ('fedavg-local', 'rffl'):
            clean, att, lf, mal, s = self.check(alg, 'model-replacement', [], clip='0.05')
            info = json.loads((att / 'settings.json').read_text())['attack_info']
            self.assertEqual(info['mr_boost'], 4.0)                    # default gamma = N
            self.assertIn('mr-b_g4_k1', str(att))
            np.testing.assert_allclose(self.mat(att, 'norm')[s, mal], 4 * self.mat(lf, 'norm')[s, mal], rtol=1e-5)
            self.assertEqual(self.mat(att, 'clipped')[s, mal], 1)     # Gamma clipping caps the boosted update

    def test_fedavg_weight_never_excluded(self):
        _, att, _, mal, s = self.check('fedavg-sgd', 'sign-flip', [])
        tte = json.loads((att / 'summary.json').read_text())['attack']['time_to_exclusion'][str(mal)]
        n = np.loadtxt(att / 'clients.csv', delimiter=',', skiprows=1)[:, 2]
        self.assertEqual(tte['censored'], bool(n[mal] / n.sum() >= 1 / 8))

    def test_paired_metrics_use_matched_sets(self):
        for alg in ('fedavg-local', 'rffl'):
            clean, att, _, mal, s = self.check(alg, 'sign-flip', [], clip='1.0')
            p = paired_tier2(att, clean)
            self.assertEqual(p['damage']['window']['round'], s + 5)
            self.assertEqual(p['damage']['final']['round'], 12)
            honest = [c for c in range(4) if c != mal]
            if alg == 'rffl':
                self.assertEqual(p['honest_set'], honest)
                ma, mc = matched_metrics(att, 12, honest), matched_metrics(clean, 12, honest)
                summ = json.loads((att / 'summary.json').read_text())['final']['test']
                self.assertAlmostEqual(ma['balanced_accuracy'], summ['balanced_accuracy'], places=9)
            else:
                self.assertIsNone(p['honest_set'])
                ma, mc = matched_metrics(att, 12), matched_metrics(clean, 12)
            self.assertAlmostEqual(p['damage']['final']['d_balanced_accuracy'],
                                   ma['balanced_accuracy'] - mc['balanced_accuracy'], places=12)
            pa = p['per_attacker'][mal]
            self.assertIn('tte_clean', pa)
            self.assertTrue(np.isfinite(pa['retained']['retained']))

    def test_divergence_is_recorded_not_failed(self):
        """A non-finite aggregate (here forced by lambda = 1e30 on undefended FedSGD) stops the run with summary.json
        written: diverged round, final = last evaluation of a finite model, collapsed in summarize, paired metrics
        computed against the clean run at the nominal round."""
        from iot_fl.summarize import summarize_setting
        clean = self._run('clean-div', 'fedavg-sgd')
        for frac in ('0.5', '0'):
            att = self._run('att-div-' + frac, 'fedavg-sgd', '--attack', 'sign-flip', '--sf-lambda', '1e30',
                            '--switch-frac', frac, '--attack-mode', 'continuous')
            sa = json.loads((att / 'summary.json').read_text())
            s = sa['attack']['start']
            div = sa['diverged']
            self.assertIsNotNone(div)
            self.assertTrue(div['collapsed'])
            self.assertGreaterEqual(div['round'], s)
            self.assertLess(div['round'], 20)
            self.assertEqual(int(self.lines(att, 'round.csv')[-1].split(',')[0]), div['round'])   # logged, then stop
            evals = sorted({int(l.split(',')[0]) for l in self.lines(att, 'test.csv')[1:]})
            if frac == '0.5':                                                 # final = last scheduled evaluation
                self.assertEqual(sa['final']['round'], max(r for r in range(5, 21, 5) if r <= div['round']))
            else:                                                             # none yet: last finite model evaluated
                self.assertEqual(sa['final']['round'], div['round'])
            self.assertEqual(evals[-1], sa['final']['round'])
            self.assertEqual(div['final_from_round'], sa['final']['round'])
            fin = matched_metrics(att, sa['final']['round'])
            self.assertAlmostEqual(fin['balanced_accuracy'], sa['final']['test']['balanced_accuracy'], places=12)
            self.assertTrue(np.isfinite(sa['final']['test']['balanced_accuracy']))
            self.assertTrue(sa['attack']['time_to_exclusion'][str(sa['attack']['attackers'][0])]['censored'])
            p = paired_tier2(att, clean)
            self.assertEqual(p['diverged_round'], div['round'])
            self.assertEqual((p['damage']['final']['round'], p['damage']['final']['round_attacked']),
                             (20, sa['final']['round']))
            out = summarize_setting(att.parent, reference_dir=clean.parent)
            self.assertEqual(out['collapse']['n_collapsed'], 1)
            self.assertEqual(out['collapse']['per_seed'][0]['diverged_round'], div['round'])
        self.assertIsNone(json.loads((clean / 'summary.json').read_text())['diverged'])

    def test_argument_rules(self):
        for bad in (['--sf-lambda', '2'],                                                  # needs --attack sign-flip
                    ['--attack', 'model-replacement', '--sf-lambda', '1', '--switch-frac', '0.5', '--attack-mode',
                     'continuous'],
                    ['--attack', 'sign-flip', '--sf-lambda', '0', '--switch-frac', '0.5', '--attack-mode',
                     'continuous'],
                    ['--attack', 'sign-flip', '--switch-frac', '0.5']):
            with self.assertRaises(SystemExit):
                self._run('x', 'fedavg-sgd', *bad)


if __name__ == '__main__':
    unittest.main()
