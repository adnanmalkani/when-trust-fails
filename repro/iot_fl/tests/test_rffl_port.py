"""Phase 2 milestone 4: the RFFL port against a line-by-line transcription of the RFFL_run.py server step.

The reference below copies, with variable names kept, the "Server Aggregate" block and the reward loop of
rffl/RFFL_run.py on branch rffl-corrected @ 98d5f92 (reputation on, sparsify on), plus the helpers it calls, verbatim
from rffl/utils/utils.py (flatten, add_gradient_updates, mask_grad_update_by_order 'layer' branch) and
rffl/utils/rffl_fixes.py (gradient_position, reward_position, sizes_in_gradient_order). Gradients are lists of
per-layer tensors, as in RFFL. The port works on flat vectors.
"""
import copy
import math
import unittest
from copy import deepcopy as dcopy

import torch
import torch.nn.functional as F

from iot_fl.rffl import (REMOVAL_START, RFFLState, mask_layerwise_topq, reward_position as port_reward_position,
                         rffl_round, sizes_in_gradient_order as port_sizes)

torch.set_num_threads(1)


# ---- verbatim helpers from rffl/utils/utils.py -------------------------------------------------------------------
def flatten(grad_update):
    return torch.cat([update.data.view(-1) for update in grad_update])


def add_gradient_updates(grad_update_1, grad_update_2, weight=1.0):
    assert len(grad_update_1) == len(grad_update_2), "Lengths of the two grad_updates not equal"
    for param_1, param_2 in zip(grad_update_1, grad_update_2):
        param_1.data += param_2.data * weight


def mask_grad_update_by_order(grad_update, mask_order=None, mask_percentile=None, mode='all'):
    assert mode == 'layer'
    grad_update = copy.deepcopy(grad_update)
    mask_percentile = max(0, mask_percentile)
    for i, layer in enumerate(grad_update):
        layer_mod = layer.data.view(-1).abs()
        if mask_percentile is not None:
            mask_order = math.ceil(len(layer_mod) * mask_percentile)
        if mask_order == 0:
            grad_update[i].data = torch.zeros(layer.data.shape, device=layer.device)
        else:
            topk, indices = torch.topk(layer_mod, min(mask_order, len(layer_mod) - 1))
            grad_update[i].data[layer.data.abs() < topk[-1]] = 0
    return grad_update


# ---- verbatim helpers from rffl/utils/rffl_fixes.py ----------------------------------------------------------------
def gradient_position(i, N, A):
    if not 0 <= i < N + A:
        raise IndexError('participant index {} outside 0..{}'.format(i, N + A - 1))
    return A + i if i < N else i - N


def reward_position(i, N, A, corrected=True):
    return gradient_position(i, N, A) if corrected else i


def sizes_in_gradient_order(shard_sizes, N, A):
    """Reorder shard sizes from the honest-first order of RFFL_run.py ([honest_0..honest_{N-1}, adv_0..adv_{A-1}]) to the
    gradient-list order ([adv_0..adv_{A-1}, honest_0..honest_{N-1}]), so that entry p is the size of the model whose
    gradient is at position p. Works on lists and on 1-D torch tensors."""
    if len(shard_sizes) != N + A:
        raise ValueError('expected {} shard sizes, got {}'.format(N + A, len(shard_sizes)))
    order = [gradient_position_inverse(p, N, A) for p in range(N + A)]
    if hasattr(shard_sizes, 'index_select'):
        import torch
        return shard_sizes.index_select(0, torch.tensor(order, device=shard_sizes.device))
    return [shard_sizes[k] for k in order]


def gradient_position_inverse(p, N, A):
    """Reward-loop / shard-size index of the model whose gradient is at gradient-list position p."""
    if not 0 <= p < N + A:
        raise IndexError('gradient position {} outside 0..{}'.format(p, N + A - 1))
    return N + p if p < A else p - A


# ---- transcription of the RFFL_run.py server step --------------------------------------------------------------
def reference_round(gradients, rs, R_set, _round, N, A, shard_sizes, args, threshold, reward_index, round0_weights,
                    shapes):
    aggregated_gradient = [torch.zeros(s) for s in shapes]
    if _round == 0:
        round0_sizes = sizes_in_gradient_order(shard_sizes, N, A) if round0_weights == 'corrected' else shard_sizes
        weights = torch.div(round0_sizes, torch.sum(round0_sizes))
    else:
        weights = rs
    for gradient, weight in zip(gradients, weights):
        add_gradient_updates(aggregated_gradient, gradient, weight=weight)
    flat_aggre_grad = flatten(aggregated_gradient)
    phis = torch.zeros(N + A)
    for i, gradient in enumerate(gradients):
        phis[i] = F.cosine_similarity(flatten(gradient), flat_aggre_grad, 0, 1e-10)
    rs = args['alpha'] * rs + (1 - args['alpha']) * phis
    for i in range(N + A):
        if i not in R_set:
            rs[i] = 0
    rs = torch.div(rs, rs.sum())
    if _round >= 10:
        R_set_copy = dcopy(R_set)
        curr_threshold = threshold * (1.0 / len(R_set_copy))
        for i in range(N + A):
            if i in R_set_copy and rs[i] < curr_threshold:
                rs[i] = 0
                R_set.remove(i)
    rs = torch.div(rs, rs.sum())
    q_ratios = torch.div(rs, torch.max(rs))
    rewards = []
    for i in range(N + A):
        q_ratio = q_ratios[reward_position(i, N, A, corrected=(reward_index == 'corrected'))]
        rewards.append(mask_grad_update_by_order(aggregated_gradient, mask_percentile=q_ratio, mode='layer'))
    return aggregated_gradient, rs, R_set, q_ratios, phis, weights, rewards


SHAPES = [(8, 6), (8,), (3, 8), (3,)]
SIZES = [48, 8, 24, 3]


def make_gradients(N, A, t, gen):
    """Position order (adversaries first). Honest updates share a direction; adversaries are random; honest participant
    1 (position A + 1) is noisy so that someone is removed after round 10."""
    base = [torch.randn(s, generator=gen) for s in SHAPES]
    grads = []
    for p in range(N + A):
        if p < A:
            g = [torch.randn(s, generator=gen) * 2 for s in SHAPES]
        elif p == A + 1:
            g = [b * 0.2 + torch.randn(s, generator=gen) * 3 for b, s in zip(base, SHAPES)]
        else:
            g = [b + 0.3 * torch.randn(s, generator=gen) for b, s in zip(base, SHAPES)]
        grads.append(g)
    return grads


class TestRFFLPortTranscription(unittest.TestCase):
    def run_case(self, N, A, alpha, reward_index, round0, rounds=13):
        gen = torch.Generator().manual_seed(1000 * N + 10 * A + int(alpha * 100))
        shard_sizes = torch.tensor([float(100 + 37 * k) for k in range(N)] + [600.0] * A)   # honest first, unequal
        rs_ref, R_ref = torch.zeros(N + A), list(range(N + A))
        state = RFFLState(N + A)
        round0_w = torch.tensor(port_sizes(shard_sizes.tolist(), N, A) if round0 == 'corrected' else shard_sizes.tolist())
        round0_w = round0_w / round0_w.sum()
        removed_any = False
        for t in range(rounds):
            grads = make_gradients(N, A, t, gen)
            agg, rs_ref, R_ref, q_ref, phis_ref, w_ref, rewards = reference_round(
                grads, rs_ref, R_ref, t, N, A, shard_sizes, {'alpha': alpha}, 1.0 / 3.0, reward_index, round0, SHAPES)
            deltas = torch.stack([flatten(g) for g in grads])
            u, d = rffl_round(deltas, state, t, alpha, 1.0 / 3.0, round0_w)
            msg = 'N={} A={} alpha={} {} {} t={}'.format(N, A, alpha, reward_index, round0, t)
            torch.testing.assert_close(u, flatten(agg), rtol=1e-6, atol=1e-6, msg=msg)
            torch.testing.assert_close(d['weights'], w_ref, rtol=1e-6, atol=1e-7, msg=msg)
            torch.testing.assert_close(d['phis'], phis_ref, rtol=1e-5, atol=1e-6, msg=msg)
            torch.testing.assert_close(d['rs'], rs_ref, rtol=1e-5, atol=1e-6, msg=msg)
            torch.testing.assert_close(d['q'], q_ref, rtol=1e-5, atol=1e-6, msg=msg)
            self.assertEqual(d['active'], R_ref, msg)
            for i in range(N + A):
                pos = port_reward_position(i, N, A, corrected=(reward_index == 'corrected'))
                torch.testing.assert_close(mask_layerwise_topq(u, SIZES, d['q'][pos]), flatten(rewards[i]),
                                           rtol=1e-6, atol=1e-6, msg=msg + ' reward {}'.format(i))
            removed_any |= bool(d['removed'])
            if t < REMOVAL_START:
                self.assertEqual(d['removed'], [])
        return removed_any

    def test_all_modes_match_transcription(self):
        any_removal = False
        for A in (0, 1, 2):
            for alpha in (0.0, 0.95):
                for reward_index in ('corrected', 'released'):
                    for round0 in ('corrected', 'released'):
                        any_removal |= self.run_case(4, A, alpha, reward_index, round0)
        self.assertTrue(any_removal, 'no case removed anyone; the removal path was not exercised')

    def test_alpha_zero_is_memoryless(self):
        gen = torch.Generator().manual_seed(5)
        state = RFFLState(3)
        w0 = torch.full((3,), 1 / 3)
        for t in range(3):
            deltas = torch.stack([flatten(g) for g in make_gradients(3, 0, t, gen)])
            u, d = rffl_round(deltas, state, t, 0.0, 1 / 3, w0)
            torch.testing.assert_close(d['rs'], d['phis'] / d['phis'].sum())


class TestMaskAndIndices(unittest.TestCase):
    def test_mask_matches_rffl_function(self):
        gen = torch.Generator().manual_seed(0)
        layers = [torch.randn(s, generator=gen) for s in SHAPES]
        for q in (-0.2, 0.0, 0.01, 0.3, 0.5, 0.999, 1.0):
            torch.testing.assert_close(mask_layerwise_topq(flatten(layers), SIZES, torch.tensor(q)),
                                       flatten(mask_grad_update_by_order(layers, mask_percentile=torch.tensor(q),
                                                                         mode='layer')), msg=str(q))
        self.assertEqual(float(mask_layerwise_topq(flatten(layers), SIZES, 0.0).abs().sum()), 0.0)

    def test_corrected_reward_uses_own_reputation(self):
        for N in (1, 3, 10):
            for A in (0, 1, 2):
                owners = [('adv', j) for j in range(A)] + [('honest', i) for i in range(N)]
                for k in range(N + A):
                    receiver = ('honest', k) if k < N else ('adv', k - N)
                    self.assertEqual(owners[port_reward_position(k, N, A, True)], receiver)
                    if A == 0:
                        self.assertEqual(port_reward_position(k, N, A, False), port_reward_position(k, N, A, True))

    def test_initial_state_has_everyone(self):
        st = RFFLState(7)
        self.assertEqual(st.R_set, list(range(7)))
        self.assertEqual(float(st.rs.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
