"""Root-bias analysis (fltrust_pt/root_bias.py): frozen collapse rule and onset, per-round trust summaries on a
synthetic run folder, and a 2-iteration real run that checks every diagnostic quantity is logged."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fltrust_pt.root_bias import (COLLAPSE_ERR, TRUST_COLUMNS, collapse, collapse_onset, root_composition,  # noqa: E402
                                  trust_rounds, write_trust_rounds)


def write(path, header, rows):
    path.write_text('\n'.join([','.join(header)] + [','.join(str(v) for v in r) for r in rows]) + '\n')


class TestCollapse(unittest.TestCase):
    def test_frozen_threshold(self):
        self.assertAlmostEqual(COLLAPSE_ERR, 0.3147)

    def test_onset(self):
        it = [50, 100, 150, 200]
        self.assertEqual(collapse_onset(it, [0.9, 0.9, 0.9, 0.9]), 50)          # never learns
        self.assertEqual(collapse_onset(it, [0.5, 0.2, 0.9, 0.9]), 150)         # learns, then collapses
        self.assertIsNone(collapse_onset(it, [0.9, 0.9, 0.2, 0.15]))            # slow start, recovers
        self.assertIsNone(collapse_onset(it, [0.2, 0.2, 0.2, 0.3147]))          # equal is not above


class TestSyntheticRun(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        n = 4                                                                   # clients 0, 1 malicious
        write(self.d / 'clients.csv', ['client', 'malicious', 'group', 'n_samples'],
              [[i, int(i < 2), 0, 10] for i in range(n)])
        cos = [[-0.5, 0.1, 0.4, 0.0], [-0.2, -0.1, -0.3, 0.2]]
        hdr = ['iter'] + ['c{}'.format(i) for i in range(n)]
        write(self.d / 'cos.csv', hdr, [[k + 1] + r for k, r in enumerate(cos)])
        write(self.d / 'ts.csv', hdr, [[k + 1] + [max(0.0, v) for v in r] for k, r in enumerate(cos)])
        write(self.d / 'norm.csv', hdr + ['server'], [[1, 1, 1, 1, 1, 2.5], [2, 1, 1, 1, 1, 3.0]])
        write(self.d / 'test.csv', ['iter', 'test_err', 'elapsed_s'], [[1, 0.2, 0.1], [2, 0.9, 0.2]])
        (self.d / 'settings.json').write_text(json.dumps({'root_class_counts': [10, 30, 0, 60], 'p': 0.6}))

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_trust_rounds(self):
        t = trust_rounds(self.d)
        np.testing.assert_array_equal(t['iter'], [1, 2])
        np.testing.assert_allclose(t['frac_zero_all'], [0.5, 0.75])            # ts == 0: {0, 3}; {0, 1, 2}
        np.testing.assert_allclose(t['frac_zero_honest'], [0.5, 0.5])
        np.testing.assert_allclose(t['frac_zero_malicious'], [0.5, 1.0])
        np.testing.assert_array_equal(t['all_zero'], [0, 0])
        np.testing.assert_allclose(t['root_norm'], [2.5, 3.0])
        np.testing.assert_allclose(t['cos_honest_q50'], [0.2, -0.05])
        np.testing.assert_allclose(t['cos_malicious_q0'], [-0.5, -0.2])
        write_trust_rounds(self.d, self.d / 'trust_rounds.csv')
        self.assertEqual((self.d / 'trust_rounds.csv').read_text().splitlines()[0].split(','), TRUST_COLUMNS)

    def test_collapse_and_root(self):
        c = collapse(self.d)
        self.assertEqual((c['collapsed'], c['onset_iter']), (True, 2))
        r = root_composition(self.d)
        self.assertEqual(r['counts'], [10, 30, 0, 60])
        self.assertAlmostEqual(r['shares'][3], 0.6)


class TestRealRunLogsEverything(unittest.TestCase):
    """2 iterations on CPU with real FashionMNIST: every diagnostic quantity is present in the run folder."""

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / 'data' / 'FashionMNIST').exists(), 'requires local FashionMNIST dataset')
    def test_two_iterations(self):
        import run_fltrust
        tmp = tempfile.mkdtemp()
        try:
            args = run_fltrust.parse_args(['--seed', '7', '--p', '0.6', '--niter', '2', '--eval-every', '1',
                                           '--byz_type', 'trim_attack', '--impl', 'vmap', '--out', tmp])
            with contextlib.redirect_stdout(io.StringIO()):
                run_fltrust.main(args)
            d = run_fltrust.run_dir(args)
            s = json.loads((d / 'settings.json').read_text())
            self.assertEqual(len(s['root_class_counts']), 10)
            self.assertEqual(sum(s['root_class_counts']), 100)
            self.assertEqual(int(malicious_count(d)), 20)
            t = trust_rounds(d)
            self.assertEqual(len(t['iter']), 2)
            for k in TRUST_COLUMNS:
                self.assertEqual(len(t[k]), 2, k)
            self.assertTrue(np.all(t['root_norm'] > 0))
            self.assertTrue(np.all(np.isfinite(t['cos_honest_q50'])))
            self.assertTrue(np.all(np.isfinite(t['cos_malicious_q50'])))
            self.assertIn('onset_iter', collapse(d))
        finally:
            shutil.rmtree(tmp)


def malicious_count(d):
    from fltrust_pt.root_bias import malicious_mask
    return malicious_mask(d).sum()


if __name__ == '__main__':
    unittest.main()
