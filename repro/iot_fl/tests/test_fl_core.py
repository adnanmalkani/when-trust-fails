"""Phase 2 milestone 1: random streams, partitions, model init, metrics."""
import unittest

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

from iot_fl.metrics import evaluate
from iot_fl.model import make_mlp
from iot_fl.partition import class_histograms, dirichlet, iid, make_partition
from iot_fl.rng import stream, torch_generator

torch.set_num_threads(1)


class TestRng(unittest.TestCase):
    def test_deterministic_and_independent(self):
        a = stream(1, 'partition').random(5)
        np.testing.assert_array_equal(a, stream(1, 'partition').random(5))
        self.assertFalse(np.array_equal(a, stream(1, 'minibatch').random(5)))
        self.assertFalse(np.array_equal(a, stream(2, 'partition').random(5)))
        self.assertFalse(np.array_equal(stream(1, 'partition', 0).random(5), stream(1, 'partition', 1).random(5)))

    def test_root_stream_matches_root_module(self):
        from iot_fl.root import ROOT_STREAM
        np.testing.assert_array_equal(stream(3, 'root').random(4), np.random.default_rng([3, ROOT_STREAM]).random(4))

    def test_torch_generator(self):
        x = torch.rand(4, generator=torch_generator(7))
        self.assertTrue(torch.equal(x, torch.rand(4, generator=torch_generator(7))))
        self.assertFalse(torch.equal(x, torch.rand(4, generator=torch_generator(8))))


class TestPartition(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.labels = r.choice(10, size=5000, p=np.r_[[0.3], np.full(9, 0.7 / 9)])

    def test_iid_sizes_and_cover(self):
        parts = iid(len(self.labels), 7, seed=1)
        sizes = [len(p) for p in parts]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(sorted(np.concatenate(parts).tolist()), list(range(len(self.labels))))

    def test_dirichlet_conserves_classes_min_size_deterministic(self):
        parts, redraws = dirichlet(self.labels, 10, 0.1, seed=1, min_size=64)
        self.assertGreaterEqual(min(len(p) for p in parts), 64)
        h = class_histograms(parts, self.labels, 10)
        np.testing.assert_array_equal(h.sum(0), np.bincount(self.labels, minlength=10))
        parts2, redraws2 = dirichlet(self.labels, 10, 0.1, seed=1, min_size=64)
        self.assertEqual(redraws, redraws2)
        for p, q in zip(parts, parts2):
            np.testing.assert_array_equal(p, q)

    def test_redraws_counted_with_sub_seeds(self):
        # tight minimum: the first draws fail; the accepted draw is sub-seed `redraws`
        parts, redraws = dirichlet(self.labels, 10, 0.3, seed=2, min_size=300)
        self.assertGreater(redraws, 0)
        from iot_fl.partition import dirichlet_once
        again = dirichlet_once(self.labels, 10, 0.3, stream(2, 'partition', redraws))
        for p, q in zip(parts, again):
            np.testing.assert_array_equal(p, q)

    def test_large_alpha_is_near_uniform(self):
        parts, _ = dirichlet(self.labels, 5, 1000.0, seed=1, min_size=64)
        share = class_histograms(parts, self.labels, 10) / np.bincount(self.labels, minlength=10)
        self.assertLess(np.abs(share - 0.2).max(), 0.06)

    def test_make_partition_rejects_and_reports(self):
        _, info = make_partition('dirichlet', self.labels, 10, 1, 0.5, 64)
        self.assertEqual(info['kind'], 'dirichlet')
        self.assertIn('redraws', info)
        with self.assertRaises(ValueError):
            make_partition('iid', self.labels, 100, 1, None, 64)  # 50 rows per client < 64
        with self.assertRaises(ValueError):
            make_partition('dirichlet', self.labels, 10, 1, None, 64)


class TestModel(unittest.TestCase):
    def test_init_deterministic_and_default_bounds(self):
        m1, m2 = make_mlp(30, 5, torch_generator(1)), make_mlp(30, 5, torch_generator(1))
        for p, q in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p, q))
        self.assertFalse(torch.equal(m1[0].weight, make_mlp(30, 5, torch_generator(2))[0].weight))
        self.assertLessEqual(float(m1[0].weight.detach().abs().max()), 1 / 30 ** 0.5)
        self.assertLessEqual(float(m1[2].weight.detach().abs().max()), 1 / 64 ** 0.5)
        self.assertEqual([type(l).__name__ for l in m1], ['Linear', 'ReLU', 'Linear', 'ReLU', 'Linear'])

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS not available')
    def test_same_init_on_mps(self):
        m = make_mlp(30, 5, torch_generator(1))
        mm = make_mlp(30, 5, torch_generator(1)).to('mps')
        for p, q in zip(m.parameters(), mm.parameters()):
            self.assertTrue(torch.equal(p, q.cpu()))


class TestMetrics(unittest.TestCase):
    def test_against_sklearn(self):
        r = np.random.default_rng(0)
        y = r.integers(0, 4, 500)
        pred = np.where(r.random(500) < 0.7, y, r.integers(0, 4, 500))
        m = evaluate(pred, y, ['Normal', 'a', 'b', 'c'], normal_idx=0, target_idx=2)
        self.assertAlmostEqual(m['accuracy'], accuracy_score(y, pred))
        self.assertAlmostEqual(m['balanced_accuracy'], balanced_accuracy_score(y, pred))
        self.assertAlmostEqual(m['macro_f1'], f1_score(y, pred, average='macro'))
        rec = recall_score(y, pred, average=None)
        for k, n in enumerate(['Normal', 'a', 'b', 'c']):
            self.assertAlmostEqual(m['recall_' + n], rec[k])
        self.assertAlmostEqual(m['normal_fpr'], float((pred[y == 0] != 0).mean()))
        self.assertAlmostEqual(m['detection_rate'], float((pred[y != 0] != 0).mean()))
        self.assertAlmostEqual(m['target_recall'], rec[2])
        self.assertAlmostEqual(m['target_to_normal'], float((pred[y == 2] == 0).mean()))

    def test_subset_averages_over_present_classes_only(self):
        y = np.array([0, 0, 1, 1])
        pred = np.array([0, 2, 1, 1])  # class 2 absent from y_true but predicted once
        m = evaluate(pred, y, ['Normal', 'a', 'b'], normal_idx=0)
        self.assertAlmostEqual(m['balanced_accuracy'], balanced_accuracy_score(y, pred))
        self.assertAlmostEqual(m['macro_f1'], f1_score(y, pred, labels=[0, 1], average='macro'))
        self.assertTrue(np.isnan(m['recall_b']))


if __name__ == '__main__':
    unittest.main()
