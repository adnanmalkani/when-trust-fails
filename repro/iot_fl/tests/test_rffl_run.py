"""Phase 2 milestone 4: RFFL in the runner (wiring; the round itself is covered by test_rffl_port)."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from iot_fl import data_fl
from test_fl_fedsgd import make_processed


def load(o, name):
    return np.loadtxt(o / name, delimiter=',', skiprows=1)[:, 1:]


class TestRFFLRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        make_processed(self.tmp)
        data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, out, *extra, algorithm='rffl'):
        import run_fl
        argv = ['--dataset', 'synth', '--task', 'multiclass', '--algorithm', algorithm, '--N', '4',
                '--partition', 'dirichlet', '--alpha-dir', '0.5', '--seed', '3', '--rounds', '12', '--lr', '0.2',
                '--E', '1', '--clip', '1.0', '--eval-every', '6', '--datasets-root', self.tmp,
                '--out', str(Path(self.tmp) / out), *extra]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run_fl.main(argv)

    def test_logs_follow_rffl_rules(self):
        o = self._run('a')
        self.assertTrue(o.parent.name.endswith('_arep0.95'))
        st = json.loads((o / 'settings.json').read_text())
        self.assertEqual(st['rffl']['removal_start'], 10)
        self.assertAlmostEqual(st['rffl']['removal_start_ratio'], 10 / 12)
        self.assertEqual((st['rffl']['reward_index'], st['rffl']['round0_weights']), ('corrected', 'corrected'))
        trust, weight, q, qa, inc = (load(o, n) for n in ('trust.csv', 'weight.csv', 'q.csv', 'q_applied.csv',
                                                          'included.csv'))
        sizes = np.array(st['partition']['sizes'], dtype=float)
        np.testing.assert_allclose(weight[0], sizes / sizes.sum(), rtol=1e-6)        # round 0: shard sizes
        np.testing.assert_allclose(weight[1:], trust[:-1], rtol=1e-6, atol=1e-7)       # then previous reputation
        np.testing.assert_allclose(trust.sum(1), 1.0, atol=1e-5)
        np.testing.assert_allclose(q, trust / trust.max(1, keepdims=True), rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(q, qa)                                         # no adversaries
        self.assertTrue((inc[:10] == 1).all())                                       # no removal before round 10
        summ = json.loads((o / 'summary.json').read_text())
        removed = {int(k): v for k, v in summ['rffl_removal_rounds'].items()}
        for c, r in removed.items():
            self.assertGreaterEqual(r, 10)
            self.assertTrue((inc[r:, c] == 0).all())
            self.assertTrue((trust[r:, c] == 0).all())
        splits = {l.split(',')[1] for l in (o / 'test.csv').read_text().splitlines()[1:]}
        self.assertEqual(splits, {'val', 'val_min', 'val_max', 'test', 'test_min', 'test_max', 'test_unseen',
                                  'test_unseen_min', 'test_unseen_max'})
        part = (o / 'test_participants.csv').read_text().splitlines()
        self.assertEqual(len(part), 1 + 2 * 3 * 4)    # 2 evaluations x 3 splits x 4 participants
        self.assertIn('local', st['selfcheck'])

    def test_released_modes_identical_without_adversaries_and_deterministic(self):
        o1 = self._run('a')
        o2 = self._run('b', '--rffl-index', 'released', '--rffl-round0', 'released')
        self.assertTrue(o2.parent.name.endswith('_idx-released_r0-released'))
        for n in ('trust.csv', 'cos.csv', 'weight.csv', 'q.csv', 'q_applied.csv', 'norm.csv', 'test.csv',
                  'test_participants.csv'):
            self.assertEqual((o1 / n).read_bytes(), (o2 / n).read_bytes(), n)

    def test_alpha_rep_zero_and_argument_rules(self):
        o = self._run('z', '--alpha-rep', '0')
        self.assertTrue(o.parent.name.endswith('_arep0'))
        trust, cos = load(o, 'trust.csv'), load(o, 'cos.csv')
        inc = load(o, 'included.csv')
        ok = (inc == 1).all(1)
        np.testing.assert_allclose(trust[ok], cos[ok] / cos[ok].sum(1, keepdims=True), rtol=1e-5, atol=1e-6)
        with self.assertRaises(SystemExit):
            self._run('x', '--alpha-rep', '0.9', algorithm='fedavg-local')
        with self.assertRaises(SystemExit):
            self._run('x', '--alpha-rep', '1.5')


if __name__ == '__main__':
    unittest.main()
