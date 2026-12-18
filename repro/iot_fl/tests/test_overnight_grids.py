"""Unit tests for overnight grid registrations (Blocks 1, 2, 4, 5)."""
import unittest

import run_fl
from iot_fl.gridrun import job_dir
from iot_fl.grids import GRIDS


class TestOvernightGrids(unittest.TestCase):
    def test_grid_counts_and_unique_dirs(self):
        expected = {
            'block1-defenses-scale': 375,
            'block2-rffl-aggonly': 160,
            'block4-ton-srcip': 175,
            'block5-fltrust-scale-multi': 250,
        }
        all_dirs = set()
        for name, exp_n in expected.items():
            jobs = GRIDS[name]([1, 2, 3, 4, 5])
            self.assertEqual(len(jobs), exp_n, name)
            dirs = []
            for j in jobs:
                a = run_fl.parse(j)
                self.assertIn(a.seed, (1, 2, 3, 4, 5))
                d, _ = job_dir(j)
                dirs.append(str(d))
            self.assertEqual(len(dirs), len(set(dirs)), f'duplicate dirs in {name}')
            self.assertTrue(all_dirs.isdisjoint(dirs), f'cross-grid collision in {name}')
            all_dirs.update(dirs)

    def test_block4_srcip_uses_matched_stratified_root(self):
        jobs = GRIDS['block4-ton-srcip']([1])
        self.assertEqual(len(jobs), 35)  # 7 methods x 5 conditions
        for j in jobs:
            a = run_fl.parse(j)
            self.assertEqual(a.partition, 'src-ip')
            self.assertEqual(a.N, 9)
            self.assertEqual(a.root_size, 100)
            self.assertEqual(a.root_mode, 'stratified')

    def test_block5_multi_attacker_20pct(self):
        jobs = GRIDS['block5-fltrust-scale-multi']([1])
        multi = [run_fl.parse(j) for j in jobs if '--n-attackers' in j]
        self.assertEqual(len(multi), 20)  # 2 (N,k) x 2 attacks x 5 methods
        for a in multi:
            self.assertEqual(a.n_attackers / a.N, 0.2)
            self.assertEqual(a.alpha_dir, 0.5)
            self.assertEqual(a.switch_frac, 0.5)


if __name__ == '__main__':
    unittest.main()
