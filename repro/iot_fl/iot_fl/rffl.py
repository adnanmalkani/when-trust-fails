"""RFFL round (Xu & Lyu), ported from rffl/RFFL_run.py on branch rffl-corrected @ 98d5f92 (IOT_PHASE2_PLAN §3.4).

Orderings, as in the released code:
- gradient list (positions p): malicious clients first, then honest clients. reputations rs, phis, q are per position.
- reward loop (index k): honest clients first (k < N_h), then malicious (k >= N_h). Shard sizes are in this order.

`reward_position`, `gradient_position` and `sizes_in_gradient_order` are copied from rffl/utils/rffl_fixes.py
(fixes A and B); `mask_layerwise_topq` is rffl/utils/utils.py mask_grad_update_by_order(mode='layer') on a flat vector
split into parameter tensors. With A = 0 every index mode gives the same result.

Kept as released: removal starts at round 10; threshold = threshold_coef / |R| checked after the first normalisation;
removed participants keep training and are evaluated, and receive q = 0, i.e. an all-zero reward; negative phi and
reputation values are not clipped; min(mask_order, len-1) in the top-k mask.
"""
import math
from copy import deepcopy as dcopy

import torch
import torch.nn.functional as F

REMOVAL_START = 10


def gradient_position(i, N, A):
    if not 0 <= i < N + A:
        raise IndexError('participant index {} outside 0..{}'.format(i, N + A - 1))
    return A + i if i < N else i - N


def reward_position(i, N, A, corrected=True):
    return gradient_position(i, N, A) if corrected else i


def sizes_in_gradient_order(sizes_honest_first, N, A):
    s = list(sizes_honest_first)
    if len(s) != N + A:
        raise ValueError('expected {} shard sizes, got {}'.format(N + A, len(s)))
    return s[N:] + s[:N]


def initial_active_set(N, A):
    return list(range(N + A))


def mask_layerwise_topq(u, sizes, q):
    """mask_grad_update_by_order(u, mask_percentile=q, mode='layer') on a flat vector split into parameter tensors."""
    q = max(0, float(q))
    out = []
    for layer in u.split(sizes):
        layer_mod = layer.abs()
        mask_order = math.ceil(len(layer_mod) * q)
        if mask_order == 0:
            out.append(torch.zeros_like(layer))
        else:
            topk, _ = torch.topk(layer_mod, min(mask_order, len(layer_mod) - 1))
            kept = layer.clone()
            kept[layer.abs() < topk[-1]] = 0
            out.append(kept)
    return torch.cat(out)


class RFFLState:
    def __init__(self, n_positions, device=None):
        self.rs = torch.zeros(n_positions, device=device)
        self.R_set = initial_active_set(n_positions, 0)   # all positions; created per run (fix C)


def exclude_rffl_clients(state, exclude_positions):
    """Cleanly remove client positions from RFFL's active set and renormalize state.rs over active clients."""
    removed = []
    for p in exclude_positions:
        if p in state.R_set:
            state.R_set.remove(p)
            removed.append(int(p))
        state.rs[p] = 0.0
    if state.R_set:
        active_idx = torch.tensor(state.R_set, dtype=torch.long, device=state.rs.device)
        s = state.rs[active_idx].sum()
        if float(s.item()) > 0.0:
            state.rs[active_idx] = state.rs[active_idx] / s
        else:
            state.rs[active_idx] = 1.0 / float(len(state.R_set))
    return removed


def apply_weight_cap(weights, active_positions, cap_c, total_clients):
    """Enforce W_i <= cap_c / total_clients on active_positions while keeping sum(W) == 1 via iterative proportional
    water-filling. Inactive positions receive 0. Does not mutate `weights`.

    If |active_positions| * (cap_c / total_clients) < 1 (infeasible on the simplex), relaxes minimally to uniform
    1 / |active_positions| over active_positions and sets infeasible=True.
    """
    if cap_c is None or cap_c <= 0:
        raise ValueError('cap_c must be > 0')
    if total_clients <= 0:
        raise ValueError('total_clients must be > 0')
    n = weights.shape[0]
    active = sorted(set(active_positions))
    nominal_cap = float(cap_c) / float(total_clients)
    out = torch.zeros_like(weights)
    mask = torch.zeros(n, dtype=torch.bool, device=weights.device)
    if not active:
        return out, {'n_capped': 0, 'infeasible': True, 'effective_cap': float('nan'), 'capped_mask': mask}
    k_act = len(active)
    active_set = set(active)
    # Infeasible when even giving every active client nominal_cap cannot reach sum == 1
    if k_act * nominal_cap < 1.0 - 1e-12:
        raw = weights[active].detach().cpu().double().clamp(min=0.0).numpy()
        raw_sum = float(raw.sum())
        w = (raw / raw_sum) if raw_sum > 0.0 else ([1.0 / k_act] * k_act)
        eff = 1.0 / k_act
        out[active] = eff
        for idx_pos, val in zip(active, w):
            if val > eff + 1e-12:
                mask[idx_pos] = True
        return out, {'n_capped': int(mask.sum()), 'infeasible': True, 'effective_cap': eff, 'capped_mask': mask}
    # Strict 0-ULP no-op fast path: when inactive positions are already 0, every active weight is in [0, nominal_cap],
    # and the active weights already sum to 1 (within float32 tolerance), return weights untouched.
    inactive = [p for p in range(n) if p not in active_set]
    inactive_zero = (not inactive) or bool((weights[inactive] == 0).all())
    act_vals = weights[active]
    if (inactive_zero and bool((act_vals >= 0).all()) and bool((act_vals <= nominal_cap).all())
            and abs(float(act_vals.sum()) - 1.0) <= 1e-5):
        return weights.clone(), {'n_capped': 0, 'infeasible': False, 'effective_cap': nominal_cap,
                                 'capped_mask': mask}
    raw = weights[active].detach().cpu().double().clamp(min=0.0).numpy()
    raw_sum = float(raw.sum())
    w = list((raw / raw_sum) if raw_sum > 0.0 else ([1.0 / k_act] * k_act))
    # Exact boundary (e.g. c = 1.0 with all N active): unique feasible point is uniform 1 / k_act
    if k_act * nominal_cap <= 1.0 + 1e-12:
        eff = 1.0 / k_act
        out[active] = eff
        for idx_pos, val in zip(active, w):
            if val > nominal_cap + 1e-12:
                mask[idx_pos] = True
        return out, {'n_capped': int(mask.sum()), 'infeasible': False, 'effective_cap': nominal_cap,
                     'capped_mask': mask}
    # Iterative proportional water-filling in float64
    capped = [False] * k_act
    for _ in range(k_act):
        new_cap = [i for i in range(k_act) if not capped[i] and w[i] > nominal_cap + 1e-12]
        if not new_cap:
            break
        for i in new_cap:
            w[i] = nominal_cap
            capped[i] = True
        free = [i for i in range(k_act) if not capped[i]]
        rem = 1.0 - nominal_cap * sum(capped)
        if not free:
            break
        free_sum = float(sum(w[i] for i in free))
        if free_sum > 0.0:
            scale = rem / free_sum
            for i in free:
                w[i] *= scale
        else:
            share = rem / len(free)
            for i in free:
                w[i] = share
    out[active] = torch.tensor(w, dtype=weights.dtype, device=weights.device)
    for idx_pos, is_c in zip(active, capped):
        if is_c:
            mask[idx_pos] = True
    return out, {'n_capped': int(mask.sum()), 'infeasible': False, 'effective_cap': nominal_cap, 'capped_mask': mask}


def rffl_round(deltas, state, t, alpha, threshold, round0_weights, weight_cap=None):
    """One server step. deltas: (n, d) clipped updates in gradient-list order. round0_weights: (n,) weights used at
    t == 0 (already normalised). If weight_cap is set (c > 0), caps the aggregation weights to c / n via iterative
    proportional water-filling without modifying state.rs or q. Updates state.rs / state.R_set in place.
    Returns (u, diag), where diag['weights'] holds the exact (post-cap if enabled) weights used to form u."""
    n = deltas.shape[0]
    weights = round0_weights if t == 0 else state.rs
    cap_diag = None
    if weight_cap is not None:
        weights, cap_diag = apply_weight_cap(weights, state.R_set, weight_cap, n)
    u = torch.zeros(deltas.shape[1], dtype=deltas.dtype, device=deltas.device)
    for p in range(n):                                  # add_gradient_updates, in list order
        u += deltas[p] * weights[p]
    phis = torch.zeros(n, dtype=deltas.dtype, device=deltas.device)
    for p in range(n):
        phis[p] = F.cosine_similarity(deltas[p], u, 0, 1e-10)
    rs = alpha * state.rs + (1 - alpha) * phis
    for p in range(n):
        if p not in state.R_set:
            rs[p] = 0
    rs = torch.div(rs, rs.sum())
    removed = []
    if t >= REMOVAL_START:
        R_copy = dcopy(state.R_set)
        curr_threshold = threshold * (1.0 / len(R_copy))
        for p in range(n):
            if p in R_copy and rs[p] < curr_threshold:
                rs[p] = 0
                state.R_set.remove(p)
                removed.append(p)
    rs = torch.div(rs, rs.sum())
    q = torch.div(rs, torch.max(rs))
    state.rs = rs
    return u, {'phis': phis, 'rs': rs, 'q': q, 'weights': weights.clone(), 'removed': removed,
               'active': list(state.R_set), 'cap': cap_diag}


def counterfactual_cos(deltas, weights, exclude_positions, eps=1e-10):
    """Diagnostic: cosine similarity of every update against the counterfactual aggregate computed after excluding
    `exclude_positions` (gradient-list positions of the attacker(s)).

    Pure / non-mutating: does not modify `deltas`, `weights`, or any RFFLState. Remaining weights are renormalised
    when their sum is positive (preserving direction without distorting `eps`); returns NaN if no positive weight
    remains or the counterfactual aggregate has zero norm.
    """
    n, d = deltas.shape
    excl = set(exclude_positions)
    keep = [p for p in range(n) if p not in excl]
    if not keep:
        return torch.full((n,), float('nan'), dtype=deltas.dtype, device=deltas.device)
    w_rem = sum((weights[p] for p in keep), torch.zeros((), dtype=weights.dtype, device=weights.device))
    if float(w_rem) <= 0.0:
        return torch.full((n,), float('nan'), dtype=deltas.dtype, device=deltas.device)
    u_cf = torch.zeros(d, dtype=deltas.dtype, device=deltas.device)
    for p in keep:
        u_cf = u_cf + deltas[p] * (weights[p] / w_rem)
    if float(torch.linalg.vector_norm(u_cf)) == 0.0:
        return torch.full((n,), float('nan'), dtype=deltas.dtype, device=deltas.device)
    cos_cf = torch.zeros(n, dtype=deltas.dtype, device=deltas.device)
    for p in range(n):
        cos_cf[p] = F.cosine_similarity(deltas[p], u_cf, 0, eps)
    return cos_cf
