"""Index fixes for RFFL_run.py (against upstream RFFL commit 1bd73d7).

Two orderings exist in RFFL_run.py:
- the per-round gradient list (and therefore phis, rs, q_ratios): adversaries first, then honest participants
  [adv_0 .. adv_{A-1}, honest_0 .. honest_{N-1}];
- the reward loop `for i in range(N+A)` (and shard_sizes): honest participants first, then adversaries
  (i < N: participant_models[i]; i >= N: adv_models[i-N]).

The released code (commit 1bd73d7) uses the reward-loop index i directly as a gradient-list position, so with A > 0
honest participant i receives the reward computed from the reputation of gradient i, which is adversary i for i < A.
"""


def gradient_position(i, N, A):
    """Gradient-list position of the model that the reward loop calls i."""
    if not 0 <= i < N + A:
        raise IndexError('participant index {} outside 0..{}'.format(i, N + A - 1))
    return A + i if i < N else i - N


def reward_position(i, N, A, corrected=True):
    """Position in q_ratios whose value is used as the reward of reward-loop participant i.

    corrected=True: the participant's own reputation. corrected=False: the released behaviour (position i).
    """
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


def initial_active_set(N, A):
    """Active (reputable) set at the start of a run: every honest participant and every adversary, by gradient-list
    position. RFFL_run.py creates it at the start of each run; the released code created it once at module level, so
    removals carried over between runs in the same process."""
    return list(range(N + A))
