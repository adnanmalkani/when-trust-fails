"""Unit tests for the minimal RFFL indexing, round-0 weighting, and active-set fixes (against commit 1bd73d7)."""
import re
import unittest
from pathlib import Path

import torch

from rffl_fixes import (
    gradient_position,
    gradient_position_inverse,
    initial_active_set,
    reward_position,
    sizes_in_gradient_order,
)

PATCH = Path(__file__).resolve().parent / 'rffl_1bd73d7_fixes.patch'
CASES = [(N, A) for N in (1, 2, 5, 10, 20) for A in (0, 1, 2, 3)]


def gradient_owners(N, A):
    return [('adv', j) for j in range(A)] + [('honest', i) for i in range(N)]


def reward_receiver(i, N):
    return ('honest', i) if i < N else ('adv', i - N)


def sizes_honest_first(N, A):
    return [100.0 + i for i in range(N)] + [900.0 + j for j in range(A)]


def size_of(owner):
    kind, k = owner
    return 100.0 + k if kind == 'honest' else 900.0 + k


class TestRfflFixes(unittest.TestCase):
    def test_reward_index_corrected_uses_own_reputation(self):
        for N, A in CASES:
            owners = gradient_owners(N, A)
            for i in range(N + A):
                self.assertEqual(owners[reward_position(i, N, A, corrected=True)], reward_receiver(i, N))

    def test_reward_index_is_permutation(self):
        for N, A in CASES:
            self.assertEqual(sorted(reward_position(i, N, A) for i in range(N + A)), list(range(N + A)))

    def test_released_reward_index_mismatches_when_adversaries_present(self):
        for N, A in CASES:
            owners = gradient_owners(N, A)
            wrong = [i for i in range(N + A) if owners[reward_position(i, N, A, corrected=False)] != reward_receiver(i, N)]
            if A == 0:
                self.assertEqual(wrong, [])
            else:
                self.assertIn(0, wrong)
                self.assertEqual(owners[reward_position(0, N, A, corrected=False)], ('adv', 0))

    def test_round0_weights_reordered_correctly(self):
        for N, A in CASES:
            got = sizes_in_gradient_order(sizes_honest_first(N, A), N, A)
            self.assertEqual(got, [size_of(o) for o in gradient_owners(N, A)])

    def test_round0_tensor_input_and_normalization(self):
        N, A = 10, 2
        t = torch.tensor(sizes_honest_first(N, A))
        g = sizes_in_gradient_order(t, N, A)
        self.assertEqual(g.tolist(), [size_of(o) for o in gradient_owners(N, A)])
        self.assertAlmostEqual(float((g / g.sum()).sum()), 1.0, places=6)

    def test_inverse_mapping(self):
        for N, A in CASES:
            for i in range(N + A):
                self.assertEqual(gradient_position_inverse(gradient_position(i, N, A), N, A), i)

    def test_initial_active_set(self):
        for N, A in CASES:
            self.assertEqual(initial_active_set(N, A), list(range(N + A)))

    def test_patch_contains_fixes(self):
        src = PATCH.read_text()
        self.assertIn('reward_position(i, N, A', src)
        self.assertIn('sizes_in_gradient_order(shard_sizes, N, A)', src)
        self.assertIn('R_set = initial_active_set(N, A)', src)
        self.assertIn('torch.backends.nnpack.set_flags(False)', src)


if __name__ == '__main__':
    unittest.main()
