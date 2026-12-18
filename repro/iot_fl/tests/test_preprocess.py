"""Unit tests for the preprocessing pipeline, on small synthetic tables."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from iot_fl.preprocess import (MISSING_LEVEL, canonicalize, check_coverage, data_hash, fit_transform_params,
                               conflict_diagnostics, feature_group_ids, overlap_diagnostics, run, sha256_file,
                               split_indices, transform)
from iot_fl.specs import DatasetSpec

EDGE_LIKE = DatasetSpec(
    name='edge-like', path='x.csv', sha256='', label_col='lab', binary_col='bin', normal_label='Normal',
    expected_raw_rows=0, expected_exact_dupes=0,
    drop={'ip': ('ip',), 'free_text': ('free',), 'port': ('port',)},
    placeholders=('0', '0.0'), numeric=('num_a', 'num_b'), numeric_parse=('flags',), indicator=('proto',),
    categorical=('meth',), categorical_missing_level=False)

TON_LIKE = DatasetSpec(
    name='ton-like', path='y.csv', sha256='', label_col='type', binary_col='label', normal_label='normal',
    expected_raw_rows=0, expected_exact_dupes=0, read_kwargs=dict(na_values=['-'], keep_default_na=False),
    drop={'ip': ('src_ip',)}, absent_ok=('ts',), numeric=('bytes',), categorical=('service',),
    categorical_missing_level=True, numeric_missing=('depth',))


def edge_frame(n=200, seed=0):
    r = np.random.default_rng(seed)
    lab = r.choice(['Normal', 'DDoS', 'XSS'], size=n)
    return pd.DataFrame({
        'ip': ['10.0.0.{}'.format(i % 7) for i in range(n)],
        'num_a': r.normal(size=n) * 100, 'num_b': r.integers(0, 2, size=n).astype(float),
        'flags': r.choice(['0', '0.0', '0x00000000'], size=n),
        'proto': r.choice(['0', '0.0', 'MQTT'], size=n),
        'meth': r.choice(['0', '0.0', 'GET', 'POST'], size=n),
        'free': ['payload{}'.format(i) for i in range(n)], 'port': r.integers(1, 65535, size=n),
        'lab': lab, 'bin': (lab != 'Normal').astype(int)})


class TestCoverage(unittest.TestCase):
    def test_exact_cover_passes(self):
        check_coverage(EDGE_LIKE, edge_frame(5).columns)

    def test_unassigned_missing_and_absent_ok_present_fail(self):
        cols = list(edge_frame(5).columns)
        with self.assertRaisesRegex(ValueError, 'without a role'):
            check_coverage(EDGE_LIKE, cols + ['new_col'])
        with self.assertRaisesRegex(ValueError, 'not in the file'):
            check_coverage(EDGE_LIKE, [c for c in cols if c != 'num_a'])
        df = pd.DataFrame({'src_ip': [], 'bytes': [], 'service': [], 'depth': [], 'type': [], 'label': [], 'ts': []})
        with self.assertRaisesRegex(ValueError, 'expected to be absent'):
            check_coverage(TON_LIKE, df.columns)


class TestCanonicalize(unittest.TestCase):
    def test_placeholder_spelling_gives_identical_rows_and_vectors(self):
        base = dict(ip='1.1.1.1', num_a=3.0, num_b=1.0, free='a', port=80, lab='DDoS', bin=1)
        df = pd.DataFrame([dict(base, flags='0', proto='0', meth='0'),
                           dict(base, flags='0.0', proto='0.0', meth='0.0', free='b', ip='2.2.2.2', port=81)])
        F, y, _ = canonicalize(EDGE_LIKE, df)
        self.assertTrue(F.iloc[0].equals(F.iloc[1]))
        gid = feature_group_ids(F)
        self.assertEqual(gid[0], gid[1])
        full = pd.concat([edge_frame(100), df], ignore_index=True)
        Ff, _, _ = canonicalize(EDGE_LIKE, full)
        X = transform(EDGE_LIKE, fit_transform_params(EDGE_LIKE, Ff), Ff)
        np.testing.assert_array_equal(X[-1], X[-2])

    def test_hex_and_numbers_parse_other_text_fails(self):
        df = edge_frame(4)
        df['flags'] = ['0', '0.0', '0x0000000a', '2.5']
        F, _, _ = canonicalize(EDGE_LIKE, df)
        np.testing.assert_array_equal(F['flags'].to_numpy(), [0.0, 0.0, 10.0, 2.5])
        df['flags'] = ['0', 'abc', '0', '0']
        with self.assertRaisesRegex(ValueError, 'cannot parse'):
            canonicalize(EDGE_LIKE, df)

    def test_indicator_and_categorical(self):
        df = edge_frame(3)
        df['proto'] = ['0', '0.0', 'MQTT']
        df['meth'] = ['0', 'GET', '0.0']
        F, _, _ = canonicalize(EDGE_LIKE, df)
        np.testing.assert_array_equal(F['proto'].to_numpy(), [0.0, 0.0, 1.0])
        self.assertEqual(F['meth'].tolist(), [None, 'GET', None])
        self.assertNotIn('ip', F.columns)
        self.assertNotIn('free', F.columns)
        self.assertNotIn('port', F.columns)

    def test_text_in_numeric_column_fails(self):
        df = edge_frame(3)
        df['num_a'] = ['1', 'x', '2']
        with self.assertRaisesRegex(ValueError, 'not numeric'):
            canonicalize(EDGE_LIKE, df)

    def test_binary_label_must_match(self):
        df = edge_frame(10)
        df.loc[df.index[0], 'bin'] = 1 - df['bin'].iloc[0]
        with self.assertRaisesRegex(ValueError, 'binary label differs'):
            canonicalize(EDGE_LIKE, df)

    def test_ton_missing_handling(self):
        df = pd.DataFrame({'src_ip': ['a', 'b', 'c'], 'bytes': [1, 2, 3], 'service': ['dns', np.nan, 'http'],
                           'depth': [np.nan, 2.0, 1.0], 'type': ['normal', 'xss', 'xss'], 'label': [0, 1, 1]})
        F, _, _ = canonicalize(TON_LIKE, df)
        np.testing.assert_array_equal(F['depth'].to_numpy(), [0.0, 2.0, 1.0])
        np.testing.assert_array_equal(F['depth__missing'].to_numpy(), [1.0, 0.0, 0.0])
        self.assertEqual(F['service'].tolist(), ['dns', None, 'http'])


class TestDiagnostics(unittest.TestCase):
    def test_conflict_rate_and_ceiling(self):
        # vector A: Normal x2, XSS x1 (conflict); vector B: DDoS x2; vector C: XSS x1
        F = pd.DataFrame({'a': [1, 1, 1, 2, 2, 3], 'b': [0, 0, 0, 5, 5, 6]})
        y = np.array(['Normal', 'XSS', 'Normal', 'DDoS', 'DDoS', 'XSS'])
        d = conflict_diagnostics(feature_group_ids(F), y)
        self.assertEqual(d['distinct_vectors'], 3)
        self.assertEqual(d['conflict_vectors'], 1)
        self.assertAlmostEqual(d['conflict_rate'], 3 / 6)
        self.assertAlmostEqual(d['ceiling_accuracy'], 5 / 6)  # A -> Normal (2 of 3), B and C always right
        self.assertAlmostEqual(d['conflict_rate_by_class']['Normal'], 1.0)
        self.assertAlmostEqual(d['conflict_rate_by_class']['XSS'], 0.5)
        self.assertAlmostEqual(d['conflict_rate_by_class']['DDoS'], 0.0)

    def test_overlap(self):
        gid = np.array([0, 0, 1, 2, 0, 1, 3])
        y = np.array(['a', 'a', 'b', 'c', 'b', 'b', 'c'])
        o = overlap_diagnostics(gid, y, train_pos=np.array([0, 1, 2, 3]), test_pos=np.array([4, 5, 6]))
        self.assertAlmostEqual(o['test_vector_in_train'], 2 / 3)          # vectors 0 and 1 seen; 3 unseen
        self.assertAlmostEqual(o['test_vector_in_train_with_same_label'], 1 / 3)  # (1, b) seen; (0, b) not
        self.assertAlmostEqual(o['test_vector_in_train_only_with_other_labels'], 1 / 3)

    def test_nan_counts_as_equal(self):
        F = pd.DataFrame({'a': [1.0, 1.0], 'c': [None, None]}, dtype=object)
        gid = feature_group_ids(F)
        self.assertEqual(gid[0], gid[1])


class TestSplitAndFit(unittest.TestCase):
    def test_split_disjoint_complete_stratified_deterministic(self):
        y = np.array(['A'] * 500 + ['B'] * 300 + ['C'] * 200)
        tr, va, te = split_indices(y, split_seed=0)
        allp = np.concatenate([tr, va, te])
        self.assertEqual(len(np.unique(allp)), len(y))
        self.assertEqual(len(te), 200)
        self.assertEqual(len(va), 80)
        for c, n in (('A', 500), ('B', 300), ('C', 200)):
            self.assertEqual((y[te] == c).sum(), n // 5)
        for a, b in zip((tr, va, te), split_indices(y, split_seed=0)):
            np.testing.assert_array_equal(a, b)

    def test_params_depend_on_fit_rows_only(self):
        F, y, _ = canonicalize(EDGE_LIKE, edge_frame(300))
        tr, va, te = split_indices(y)
        fit = np.sort(np.concatenate([tr, va]))
        p1 = fit_transform_params(EDGE_LIKE, F.iloc[fit])
        F2 = F.copy()
        F2.iloc[te, F2.columns.get_loc('num_a')] = 1e9
        F2.iloc[te, F2.columns.get_loc('meth')] = 'TRACE'
        p2 = fit_transform_params(EDGE_LIKE, F2.iloc[fit])
        self.assertEqual(p1, p2)
        X = transform(EDGE_LIKE, p1, F2)
        names = [c['name'] for c in p1['columns']]
        self.assertNotIn('meth=TRACE', names)
        meth_cols = [j for j, n in enumerate(names) if n.startswith('meth=')]
        self.assertTrue((X[te][:, meth_cols] == 0).all())  # unseen level and placeholder -> all zeros
        z = X[fit][:, names.index('num_a')]
        self.assertAlmostEqual(float(z.mean()), 0.0, places=9)
        self.assertAlmostEqual(float(z.std()), 1.0, places=9)

    def test_constant_on_train_is_dropped_even_if_test_varies(self):
        F, y, _ = canonicalize(EDGE_LIKE, edge_frame(100))
        F['num_b'] = 0.0
        F.iloc[0, F.columns.get_loc('num_b')] = 7.0
        p = fit_transform_params(EDGE_LIKE, F.iloc[1:])
        self.assertIn('num_b', p['dropped_constant'])
        self.assertIn('flags', p['dropped_constant'])  # '0', '0.0', '0x00000000' all parse to 0

    def test_binary_columns_not_scaled_missing_level(self):
        df = pd.DataFrame({'src_ip': list('abcdef'), 'bytes': [1, 10, 100, 1000, 5, 7],
                           'service': ['dns', np.nan, 'http', 'dns', np.nan, 'http'],
                           'depth': [np.nan, 2.0, 1.0, 1.0, np.nan, 3.0],
                           'type': ['normal', 'xss', 'xss', 'normal', 'xss', 'normal'], 'label': [0, 1, 1, 0, 1, 0]})
        F, _, _ = canonicalize(TON_LIKE, df)
        p = fit_transform_params(TON_LIKE, F)
        cols = {c['name']: c for c in p['columns']}
        self.assertIn('service=' + MISSING_LEVEL, cols)
        self.assertTrue(cols['service=dns']['binary'])
        self.assertTrue(cols['depth__missing']['binary'])
        self.assertFalse(cols['bytes']['binary'])
        X = transform(TON_LIKE, p, F)
        j = [c['name'] for c in p['columns']].index('service=' + MISSING_LEVEL)
        np.testing.assert_array_equal(X[:, j], [0, 1, 0, 0, 1, 0])


class TestRunEndToEnd(unittest.TestCase):
    def test_run_writes_consistent_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = edge_frame(600, seed=3)
            df = pd.concat([df, df.iloc[:5]], ignore_index=True)  # 5 exact duplicates
            (Path(tmp) / 'raw').mkdir()
            df.to_csv(Path(tmp) / 'raw' / 'x.csv', index=False)
            spec = DatasetSpec(**{**EDGE_LIKE.__dict__, 'path': 'raw/x.csv',
                                  'sha256': sha256_file(Path(tmp) / 'raw' / 'x.csv'),
                                  'expected_raw_rows': 605, 'expected_exact_dupes': 5})
            out = Path(tmp) / 'out'
            m = run(spec, tmp, out, log=lambda *a: None)
            self.assertEqual(m['steps']['2_exact_dedupe']['rows'], 600)
            names = json.loads((out / 'feature_names.json').read_text())
            self.assertFalse({'ip', 'free', 'port', 'flags'} & {n.split('=')[0] for n in names})
            sizes = [len(np.load(out / f'X_{s}.npy')) for s in ('train', 'val', 'test')]
            self.assertEqual(sum(sizes), 600)  # exact dedupe only; no further rows removed
            self.assertIn('ceiling_accuracy', m['diagnostics']['conflict_all_rows']['multiclass'])
            self.assertTrue({'python', 'platform', 'numpy', 'pandas', 'scikit-learn', 'torch'} <= set(m['environment']))
            self.assertEqual(m['data_hash'], data_hash(out))
            for s in ('train', 'val', 'test'):
                self.assertEqual(np.load(out / f'X_{s}.npy').dtype, np.float32)
            with self.assertRaises(FileExistsError):
                run(spec, tmp, out, log=lambda *a: None)

    def test_wrong_sha_or_row_count_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            edge_frame(50).to_csv(Path(tmp) / 'x.csv', index=False)
            spec = DatasetSpec(**{**EDGE_LIKE.__dict__, 'sha256': '0' * 64, 'expected_raw_rows': 50})
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                run(spec, tmp, Path(tmp) / 'o', log=lambda *a: None)
            spec = DatasetSpec(**{**EDGE_LIKE.__dict__, 'sha256': sha256_file(Path(tmp) / 'x.csv'),
                                  'expected_raw_rows': 51})
            with self.assertRaisesRegex(ValueError, 'rows, expected'):
                run(spec, tmp, Path(tmp) / 'o', log=lambda *a: None)


if __name__ == '__main__':
    unittest.main()
