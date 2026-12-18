"""Phase 3: targeted label flip, schedule, attacker selection, attack logging, target metrics, and the clean/attacked
equivalence before the switch, for all four algorithms (synthetic gated data; target class 'b')."""
import io
import json
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from iot_fl import data_fl
from iot_fl.attacks import (attack_start, attack_window, labels_for_round, one_shot_window, poisoned_labels,
                            select_attackers)
from iot_fl.metrics import evaluate
from iot_fl.rng import stream
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


class TestSchedule(unittest.TestCase):
    def test_start_round_half_up(self):
        self.assertEqual([attack_start(4250, f) for f in (0, 0.25, 0.5, 0.75)], [0, 1063, 2125, 3188])
        self.assertEqual([attack_start(60, f) for f in (0, 0.25, 0.5, 0.75)], [0, 15, 30, 45])
        self.assertEqual([attack_start(1500, f) for f in (0, 0.25, 0.5, 0.75)], [0, 375, 750, 1125])
        for bad in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                attack_start(60, bad)

    def test_windows(self):
        self.assertEqual(one_shot_window(60, local=True), 1)
        self.assertEqual(one_shot_window(4250, local=False), 71)
        self.assertEqual(one_shot_window(1500, local=False), 25)
        self.assertEqual(attack_window(60, 0.5, 'continuous', True), (30, 60))
        self.assertEqual(attack_window(60, 0.75, 'one-shot', True), (45, 46))
        self.assertEqual(attack_window(4250, 0.25, 'one-shot', False), (1063, 1134))
        self.assertEqual(attack_window(4250, 0.0, 'continuous', False), (0, 4250))
        with self.assertRaises(ValueError):
            attack_window(60, 0.5, 'burst', True)

    def test_labels_only_inside_window(self):
        clean, poison = torch.zeros(3), torch.ones(3)
        used = [int(labels_for_round(t, (3, 5), clean, poison)[0]) for t in range(7)]
        self.assertEqual(used, [0, 0, 0, 1, 1, 0, 0])
        self.assertIs(labels_for_round(4, (3, 5), clean, None), clean)
        src = (ROOT / 'run_fl.py').read_text()
        self.assertEqual(len(re.findall(r'labels_for_round\(t, window, y\[\'train\'\], y_attack\)', src)), 1)
        self.assertEqual(src.count("y['train'], orders"), 0)          # no training call bypasses the round labels
        self.assertEqual(src.count("grads(X['train'], y['train']"), 0)


class TestFlipAndSelection(unittest.TestCase):
    def test_flip_touches_only_attacker_target_rows(self):
        y_mc = np.array([0, 2, 2, 1, 2, 0, 2, 1])
        y = torch.tensor(y_mc)
        attacker_rows = np.array([1, 2, 3])                           # rows 4 and 6 are target rows of honest clients
        y2, flipped = poisoned_labels(y, attacker_rows, y_mc, target_mc=2, normal_label=0)
        self.assertEqual(sorted(flipped.tolist()), [1, 2])
        self.assertEqual(y2.tolist(), [0, 0, 0, 1, 2, 0, 2, 1])
        self.assertEqual(y.tolist(), y_mc.tolist())                    # original untouched
        yb = torch.tensor((y_mc != 0).astype(np.int64))               # binary task: target rows 1 -> 0
        yb2, _ = poisoned_labels(yb, attacker_rows, y_mc, target_mc=2, normal_label=0)
        self.assertEqual(yb2.tolist(), [0, 0, 0, 1, 1, 0, 1, 1])

    def test_selection_follows_the_rule_and_is_reproducible(self):
        counts = [100, 5, 40, 32, 31, 0, 200]
        eligible = [0, 2, 3, 6]
        for seed in range(1, 30):
            sel = select_attackers(counts, 1, seed)
            self.assertEqual(sel, select_attackers(counts, 1, seed))
            self.assertIn(sel['attackers'][0], eligible)
            expected = sorted(int(i) for i in stream(seed, 'malicious').choice(eligible, size=1, replace=False))
            self.assertEqual(sel['attackers'], expected)
            self.assertFalse(sel['fallback'])
            self.assertEqual(sel['n_eligible'], 4)
        picks = {select_attackers(counts, 1, s)['attackers'][0] for s in range(1, 60)}
        self.assertEqual(picks, set(eligible))                         # every eligible client can be drawn
        two = select_attackers(counts, 2, 7)
        self.assertEqual(len(set(two['attackers'])), 2)
        self.assertTrue(set(two['attackers']) <= set(eligible))
        total = sum(counts)
        self.assertAlmostEqual(two['attacker_target_share'][two['attackers'][0]], counts[two['attackers'][0]] / total)

    def test_fallbacks(self):
        sel = select_attackers([40, 10, 10, 0], 3, 1)
        self.assertTrue(sel['fallback'])
        self.assertEqual(sel['attackers'], [0, 1, 2])                  # eligible 0, then most rows, ties lower id
        sel = select_attackers([3, 9, 9, 1], 1, 1)                     # nobody eligible
        self.assertEqual((sel['attackers'], sel['n_eligible'], sel['fallback']), ([1], 0, True))
        with self.assertRaises(ValueError):
            select_attackers([50, 50], 2, 1)


class TestTargetMetrics(unittest.TestCase):
    def test_mask_defines_target_rows(self):
        y = np.array([0, 1, 1, 1, 0])               # binary task
        pred = np.array([0, 1, 0, 0, 0])
        mask = np.array([False, True, True, False, False])   # target rows from the multiclass label
        m = evaluate(pred, y, ['Normal', 'Attack'], 0, target_idx=1, target_mask=mask)
        self.assertEqual((m['target_recall'], m['target_to_normal'], m['target_rows']), (0.5, 0.5, 2))


def load(o, name):
    return (o / name).read_text().splitlines()


class TestAttackRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        make_processed(cls.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def _run(self, out, algorithm, *extra, rounds=None, task='multiclass'):
        import run_fl
        local = algorithm in ('fedavg-local', 'rffl')
        rounds = rounds or (12 if local else 20)
        argv = ['--dataset', 'synth', '--task', task, '--algorithm', algorithm, '--N', '4', '--partition', 'dirichlet',
                '--alpha-dir', '0.5', '--seed', '2', '--rounds', str(rounds), '--lr', '0.2',
                '--eval-every', '2' if local else '5', '--target-class', 'b', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out)]
        if local:
            argv += ['--E', '1', '--clip', '1.0']
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv + list(extra))

    def check_algorithm(self, alg):
        clean = self._run('clean', alg)
        att = self._run('att', alg, '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous')
        self.assertIn('lf-b_k1_s0.5_cont', str(att))
        st = json.loads((att / 'settings.json').read_text())
        info = st['attack_info']
        T = 12 if alg in ('fedavg-local', 'rffl') else 20
        s = T // 2
        self.assertEqual((info['start'], info['end']), (s, T))
        # attacker selection matches the approved rule, recomputed from the logged partition
        rows = [l.split(',') for l in load(att, 'clients.csv')]
        b_col = rows[0].index('mc_b')
        counts = [int(r[b_col]) for r in rows[1:]]
        self.assertEqual(info['attackers'], select_attackers(counts, 1, 2)['attackers'])
        mal = info['attackers'][0]
        self.assertEqual([int(r[1]) for r in rows[1:]], [int(i == mal) for i in range(4)])
        self.assertAlmostEqual(info['attacker_target_share'][str(mal)], counts[mal] / sum(counts))
        self.assertEqual(info['flipped_rows'], counts[mal])
        # phase: exactly the attacker, exactly the attack rounds
        phase = np.loadtxt(att / 'phase.csv', delimiter=',', skiprows=1)[:, 1:]
        expected = np.zeros((T, 4))
        expected[s:, mal] = 1
        np.testing.assert_array_equal(phase, expected)
        # before the switch the attacked run is byte-identical to the clean one
        files = ['weight.csv', 'norm.csv', 'included.csv'] + (['cos.csv', 'trust.csv'] if alg in ('fltrust', 'rffl') else []) + \
            (['q.csv', 'q_applied.csv'] if alg == 'rffl' else [])
        for n in files:
            self.assertEqual(load(clean, n)[:1 + s], load(att, n)[:1 + s], '{} {}'.format(alg, n))
        # after the switch the attacker's updates change (weights / inclusion may stay constant by design)
        self.assertNotEqual(load(clean, 'norm.csv')[1 + s:], load(att, 'norm.csv')[1 + s:], alg)
        if alg == 'rffl':
            # RFFL's test.csv averages over honest participants, and the attacked run excludes the attacker from that
            # set; per participant, every honest client's evaluations before the switch are identical
            def pre_rows(o):
                return [l for l in load(o, 'test_participants.csv')[1:]
                        if int(l.split(',')[0]) <= s and int(l.split(',')[2]) != mal]
            self.assertEqual(pre_rows(clean), pre_rows(att))
        else:
            pre = [l for l in load(clean, 'test.csv')[1:] if int(l.split(',')[0]) <= s]
            self.assertEqual(pre, [l for l in load(att, 'test.csv')[1:] if int(l.split(',')[0]) <= s])
        # malicious weight share = the attacker's weight; target metrics present
        rnd = np.genfromtxt(att / 'round.csv', delimiter=',', names=True)
        weight = np.loadtxt(att / 'weight.csv', delimiter=',', skiprows=1)[:, 1:]
        np.testing.assert_allclose(rnd['malicious_weight_share'], weight[:, mal], rtol=1e-6)
        header = load(att, 'test.csv')[0].split(',')
        self.assertTrue({'target_recall', 'target_to_normal', 'target_rows'} <= set(header))
        summ = json.loads((att / 'summary.json').read_text())
        self.assertEqual(summ['attack']['attackers'], [mal])
        self.assertEqual(len(summ['attack']['mean_weight']['before']), 1)
        return clean, att, mal

    def test_fedavg_sgd(self):
        self.check_algorithm('fedavg-sgd')

    def test_fltrust(self):
        _, att, _ = self.check_algorithm('fltrust')
        self.assertIsNotNone(json.loads((att / 'summary.json').read_text())['attack']['mean_trust'])

    def test_fedavg_local(self):
        self.check_algorithm('fedavg-local')

    def test_rffl_attacker_excluded_from_honest_metrics(self):
        _, att, mal = self.check_algorithm('rffl')
        parts = {int(l.split(',')[2]) for l in load(att, 'test_participants.csv')[1:]}
        self.assertEqual(parts, set(range(4)) - {mal})
        summ = json.loads((att / 'summary.json').read_text())
        self.assertIn(str(mal), {str(k) for k in summ['attack']['rffl_removal_round']})
        self.assertIsNotNone(summ['attack']['mean_q_received'])

    def test_one_shot_and_binary_target_metrics(self):
        att = self._run('oneshot', 'fedavg-sgd', '--attack', 'lf-target', '--switch-frac', '0.25', '--attack-mode',
                        'one-shot', task='binary')
        st = json.loads((att / 'settings.json').read_text())
        self.assertEqual((st['attack_info']['start'], st['attack_info']['end']), (5, 6))   # ceil(20/60) = 1 round
        self.assertEqual(st['attack_info']['relabel_to'], 'Normal')
        phase = np.loadtxt(att / 'phase.csv', delimiter=',', skiprows=1)[:, 1:]
        self.assertEqual(phase.sum(), 1)
        self.assertEqual(int(phase[5].sum()), 1)
        data = data_fl.load('synth', task='binary', datasets_root=self.tmp)
        n_b_test = int((data.y_mc['test'] == 2).sum())
        rows = [dict(zip(load(att, 'test.csv')[0].split(','), l.split(','))) for l in load(att, 'test.csv')[1:]]
        self.assertEqual({int(r['target_rows']) for r in rows if r['split'] == 'test'}, {n_b_test})

    def test_argument_rules(self):
        with self.assertRaises(SystemExit):
            self._run('x', 'fedavg-sgd', '--switch-frac', '0.5')                       # needs --attack
        with self.assertRaises(SystemExit):
            self._run('x', 'fedavg-sgd', '--attack', 'lf-target', '--switch-frac', '1.0', '--attack-mode', 'continuous')
        with self.assertRaises(SystemExit):
            self._run('x', 'fedavg-sgd', '--attack', 'lf-target', '--switch-frac', '0.5')   # needs a mode


if __name__ == '__main__':
    unittest.main()
