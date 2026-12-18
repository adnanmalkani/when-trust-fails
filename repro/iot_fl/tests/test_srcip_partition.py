"""Block 4 unit tests: source-IP partition, feature exclusion, disjointness, threshold filtering, and runner wiring."""
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import run_fl
from iot_fl.partition import (assert_ips_excluded_from_features, ip_disjoint_splits, load_source_ips,
                              make_partition, source_ip)
from test_fl_fedsgd import make_processed

torch.set_num_threads(1)


class TestSourceIPPartitionUnit(unittest.TestCase):
    def test_feature_exclusion_guard(self):
        tmp = Path(tempfile.mkdtemp(prefix='test_ip_excl_'))
        try:
            (tmp / 'feature_names.json').write_text(json.dumps(['duration', 'src_bytes', 'proto=tcp']))
            self.assertEqual(assert_ips_excluded_from_features(tmp), ['duration', 'src_bytes', 'proto=tcp'])
            # Direct IP column or one-hot encoded IP column must raise AssertionError
            for bad in (['duration', 'src_ip'], ['duration', 'dst_ip=192.168.1.1'], ['ip.src_host']):
                (tmp / 'feature_names.json').write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):
                    assert_ips_excluded_from_features(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_threshold_filtering_omits_small_and_single_class_ips_without_merging(self):
        # 5 IPs:
        # - ip_A: 600 rows, 2 classes -> KEEP (client 0)
        # - ip_B: 500 rows, 3 classes -> KEEP (client 1, exact boundary >=500 & >=2)
        # - ip_C: 499 rows, 3 classes -> OMIT (<500 rows)
        # - ip_D: 800 rows, 1 class   -> OMIT (<2 classes)
        # - ip_E: 100 rows, 2 classes -> OMIT (<500 rows)
        ips = np.array(['10.0.0.1'] * 600 + ['10.0.0.2'] * 500 + ['10.0.0.3'] * 499
                       + ['10.0.0.4'] * 800 + ['10.0.0.5'] * 100)
        labels = np.concatenate([
            np.array([0, 1] * 300),
            np.array([0, 1, 2] * 166 + [0, 1]),
            np.array([0, 1, 2] * 166 + [0]),
            np.zeros(800, dtype=np.int64),
            np.array([0, 1] * 50),
        ])
        parts, info, kept_ips = source_ip(ips, labels, min_rows=500, min_classes=2)
        self.assertEqual(len(parts), 2)
        self.assertEqual(kept_ips, {'10.0.0.1', '10.0.0.2'})
        self.assertEqual(info['n_ips_total'], 5)
        self.assertEqual(info['n_ips_retained'], 2)
        self.assertEqual(info['n_ips_omitted'], 3)
        self.assertEqual(info['n_rows_retained'], 1100)
        self.assertEqual(info['n_rows_omitted'], 499 + 800 + 100)
        self.assertEqual(info['sizes'], [600, 500])
        self.assertEqual(info['anonymous_client_ids'], [0, 1])
        # Verify disjointness: every kept IP appears in exactly one client
        c0_ips = set(ips[parts[0]].tolist())
        c1_ips = set(ips[parts[1]].tolist())
        self.assertEqual(len(c0_ips), 1)
        self.assertEqual(len(c1_ips), 1)
        self.assertTrue(c0_ips.isdisjoint(c1_ips))
        # Verify omitted rows are absent from all clients (never merged)
        kept_rows = set(np.concatenate(parts).tolist())
        self.assertEqual(len(kept_rows), 1100)
        self.assertTrue(all(ips[r] in kept_ips for r in kept_rows))
        # make_partition rejects wrong N
        with self.assertRaises(ValueError):
            make_partition('src-ip', labels, N=3, seed=1, ips=ips, ip_min_rows=500, ip_min_classes=2)

    def test_ip_disjoint_train_val_test_splits_have_zero_overlap(self):
        rng = np.random.default_rng(7)
        ips = np.array([f'192.168.1.{i}' for i in rng.integers(1, 25, size=2000)])
        tr, va, te, info = ip_disjoint_splits(ips, train_frac=0.6, val_frac=0.2, seed=0)
        tr_ips, va_ips, te_ips = set(ips[tr]), set(ips[va]), set(ips[te])
        self.assertTrue(tr_ips.isdisjoint(va_ips))
        self.assertTrue(tr_ips.isdisjoint(te_ips))
        self.assertTrue(va_ips.isdisjoint(te_ips))
        self.assertEqual(len(tr) + len(va) + len(te), len(ips))
        self.assertEqual(info['overlap_train_val'], 0)
        self.assertEqual(info['overlap_train_test'], 0)
        self.assertEqual(info['overlap_val_test'], 0)

    def test_end_to_end_run_fl_srcip_with_unseen_ip_test(self):
        tmp = Path(tempfile.mkdtemp(prefix='test_srcip_run_'))
        try:
            ds_root = tmp / 'datasets'
            make_processed(ds_root, 'ton-iot')
            out = tmp / 'results'
            # 3000 train rows: 4 big IPs (600 each) + 2 small IPs (300 each, omitted)
            tr_ips = np.array(['ip0'] * 600 + ['ip1'] * 600 + ['ip2'] * 600 + ['ip3'] * 600 + ['ip_s1'] * 300 + ['ip_s2'] * 300)
            # 600 test rows: 400 from kept IPs, 200 from strictly unseen IPs
            te_ips = np.array(['ip0'] * 100 + ['ip1'] * 100 + ['ip2'] * 100 + ['ip3'] * 100 + ['ip_unseen_1'] * 100 + ['ip_unseen_2'] * 100)

            def fake_load_ips(dataset, version='v1', datasets_root=None, split='train', ip_col=None):
                return tr_ips if split == 'train' else te_ips

            with mock.patch.object(run_fl, 'load_source_ips', side_effect=fake_load_ips):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rdir = run_fl.main([
                        '--dataset', 'ton-iot', '--task', 'multiclass', '--target-class', 'a',
                        '--algorithm', 'fltrust-local', '--N', '4', '--partition', 'src-ip',
                        '--root-size', '100', '--root-mode', 'stratified',
                        '--lr', '0.3', '--batch-size', '32', '--E', '1', '--rounds', '2', '--eval-every', '1',
                        '--seed', '1', '--datasets-root', str(ds_root), '--out', str(out), '--threads', '1',
                    ])
            st = json.loads((rdir / 'settings.json').read_text())
            sm = json.loads((rdir / 'summary.json').read_text())
            self.assertEqual(st['partition']['kind'], 'src-ip')
            self.assertEqual(st['partition']['n_ips_retained'], 4)
            self.assertEqual(st['partition']['n_ips_omitted'], 2)
            self.assertEqual(st['unseen_ip_test']['ip_overlap_with_train_clients'], 0)
            self.assertEqual(st['unseen_ip_test']['rows'], 200)
            self.assertIn('test_unseen_ip', sm['final'])
            self.assertIn('/N4_srcip/', str(rdir))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_real_ton_iot_v1_srcip_exclusion_and_9_clients(self):
        ds_root = Path(__file__).resolve().parents[2] / 'datasets'
        if not (ds_root / 'processed' / 'ton-iot' / 'v1' / 'X_train.npy').exists():
            self.skipTest('real TON-IoT v1 not present')
        ips_tr = load_source_ips('ton-iot', 'v1', ds_root, split='train')
        y_tr = np.load(ds_root / 'processed' / 'ton-iot' / 'v1' / 'y_mc_train.npy')
        parts, info, _ = source_ip(ips_tr, y_tr, min_rows=500, min_classes=2)
        self.assertEqual(len(parts), 9)
        self.assertEqual(info['n_ips_retained'], 9)
        self.assertEqual(info['n_ips_omitted'], 42)
        self.assertGreater(info['nmi_retained'], 0.5)


if __name__ == '__main__':
    unittest.main()
