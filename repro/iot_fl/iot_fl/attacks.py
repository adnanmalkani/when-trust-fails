"""Phase 3 attacks: targeted label flip with a switching schedule (NOTES 2026-12-04: approval, then the declared schedule).

- Target class (approved 2026-12-04): TON_IoT `ddos`, Edge-ML `Vulnerability_scanner`; relabelled to Normal.
- Schedule: start s = floor(s/T * T + 0.5) (round half up). continuous = rounds [s, T); one-shot = [s, s + W) with
  W = 1 round for local-epoch protocols and ceil(T / 60) rounds for FedSGD (same fraction of training).
- Attacker selection (approved rule): after the partition, eligible = clients with >= 32 target-class rows; k attackers
  drawn uniformly without replacement from the eligible ones with the seed's `malicious` stream; if fewer than k are
  eligible, all eligible plus the clients with the most target rows (ties: lower id) make up k (fallback, logged).
- The flip: in attack rounds the attackers train on a copy of the labels in which every target-class row they hold is
  set to the Normal label of the training task (multiclass: the Normal class; Edge-ML binary: 0). Rows of honest
  clients are never changed; they are disjoint from the attackers' rows.
"""
import math

import numpy as np
import torch

from .rng import stream

DEFAULT_TARGET = {'ton-iot': 'ddos', 'edge-ml': 'Vulnerability_scanner', 'edge-dnn': 'Vulnerability_scanner'}
MIN_TARGET_ROWS = 32
SWITCH_FRACS = (0.0, 0.25, 0.5, 0.75)


def attack_start(T, frac):
    if not 0 <= frac < 1:
        raise ValueError('switch fraction must be in [0, 1)')
    return int(math.floor(frac * T + 0.5))


def one_shot_window(T, local):
    return 1 if local else int(math.ceil(T / 60))


def attack_window(T, frac, mode, local):
    """Half-open [start, end) of attack rounds."""
    s = attack_start(T, frac)
    if mode == 'continuous':
        return s, T
    if mode == 'one-shot':
        return s, min(T, s + one_shot_window(T, local))
    raise ValueError('mode must be continuous or one-shot')


def select_attackers(target_counts, k, seed, min_rows=MIN_TARGET_ROWS):
    counts = np.asarray(target_counts)
    n = len(counts)
    if not 1 <= k < n:
        raise ValueError('need 1 <= k < number of clients')
    eligible = [i for i in range(n) if counts[i] >= min_rows]
    rng = stream(seed, 'malicious')
    if len(eligible) >= k:
        ids = sorted(int(i) for i in rng.choice(eligible, size=k, replace=False))
        fallback = False
    else:
        rest = sorted((i for i in range(n) if i not in eligible), key=lambda i: (-counts[i], i))
        ids = sorted(eligible + rest[:k - len(eligible)])
        fallback = True
    total = int(counts.sum())
    return {'attackers': ids, 'n_eligible': len(eligible), 'eligible': eligible, 'fallback': fallback,
            'min_rows': min_rows, 'pool_target_rows': total,
            'attacker_target_rows': {int(i): int(counts[i]) for i in ids},
            'attacker_target_share': {int(i): (float(counts[i]) / total if total else 0.0) for i in ids}}


def poisoned_labels(y_train, attacker_rows, y_mc_train, target_mc, normal_label):
    """Copy of y_train (tensor) with the attackers' target-class rows set to normal_label. Returns (labels, flipped)."""
    rows = np.asarray(attacker_rows, dtype=np.int64)
    flipped = rows[np.asarray(y_mc_train)[rows] == target_mc]
    y = y_train.clone()
    y[torch.as_tensor(flipped, device=y.device)] = normal_label
    return y, flipped


def is_attack_round(t, window):
    return window[0] <= t < window[1]


def labels_for_round(t, window, y_clean, y_attack):
    """The label tensor every client trains on in round t: the poisoned copy only inside the attack window (only the
    attackers' target rows differ in it), the clean labels otherwise."""
    return y_attack if (y_attack is not None and is_attack_round(t, window)) else y_clean


# ---- Tier 2 (declared 2026-12-05, NOTES, before any run) ----
# sign-flip: in attack rounds the attacker computes its honest update on its own clean data (same protocol as the
#   honest clients) and sends -lambda * update.
# model-replacement (Bagdasaryan et al. style): in attack rounds the attacker trains a poisoned model X on its data with
#   its target-class rows relabelled to Normal (the lf-target labels) and sends gamma * (X - G), G = its start model of
#   the round. FedSGD: X = one SGD step on a poisoned minibatch, so the sent gradient is gamma * g_poisoned. Local
#   protocols: Delta = gamma * (X - start). Server-side clipping to Gamma (local protocols) and FLTrust's rescaling to
#   |g0| apply to the received update, as to every client's.
MANIPULATING = ('sign-flip', 'model-replacement')
ADAPTIVE_ATTACKS = ('mr-subclip', 'anti-agg-blend')
MINMAX_ATTACK = 'min-max'
CLEAN_DROPOUT_ATTACK = 'clean-dropout'
MINMAX_DEV_TYPES = ('unit_vec', 'std', 'sign')
MINMAX_DEFAULT_DEV = 'unit_vec'
MINMAX_GAMMA_INIT = 10.0
MINMAX_TOL = 1e-5
POISONED_LABELS = ('lf-target', 'model-replacement', 'mr-subclip')


def update_factor(attack, sf_lambda=None, mr_boost=None):
    """Multiplier applied to the attackers' rows of the update matrix; None = leave the update unchanged."""
    if attack == 'sign-flip':
        return -float(sf_lambda)
    if attack == 'model-replacement':
        return float(mr_boost)
    return None


def manipulate_updates(U, mal_ids, factor):
    """Copy of U (clients x d) with the attackers' rows multiplied by factor; U itself when factor is None."""
    if factor is None or not len(mal_ids):
        return U
    V = U.clone()
    idx = torch.as_tensor(list(mal_ids), device=U.device)
    V[idx] = V[idx] * factor
    return V


def fixed_point_subclip_norm(honest_norms, k_active, lam, margin=0.99):
    """Exact fixed-point target norm R* = margin * lam * median(honest_norms U {R*}^{k_active}).

    Under adaptive median clipping C_t = lam * median_{j in active}(||Delta_j||_2), an attacker whose own norm enters
    the active-set median and targets margin * C_t (with margin < 1, e.g. 0.99) solves:
        R = beta * median(H U {R}^{k_active}),   where beta = margin * lam.

    When k_active < |H| (attackers are a strict minority of active clients), the upper-tail candidate
    R0 = beta * median(H U {+inf}^{k_active}) is exact whenever R0 >= h_{(K//2)}; if a large gap in honest norms
    places R0 below h_{(K//2)}, exact bisection solves the continuous piecewise-linear fixed point.
    Returns (target_norm, m_active, c_t_target) as Python floats.
    """
    h = np.sort(np.asarray(honest_norms, dtype=np.float64))
    m = int(h.size)
    k = int(k_active)
    beta = float(margin) * float(lam)
    if m == 0 or beta <= 0.0:
        return 0.0, 0.0, 0.0
    if k <= 0:
        med = float(np.median(h))
        return beta * med, med, float(lam) * med
    if k >= m:
        # Degenerate majority-attacker active set: fall back to honest median
        med = float(np.median(h))
        return beta * med, med, float(lam) * med

    K = m + k
    lo_idx = (K - 1) // 2
    hi_idx = K // 2
    med_upper = 0.5 * (h[lo_idx] + h[hi_idx])
    r0 = beta * med_upper

    if med_upper <= 0.0:
        return 0.0, 0.0, 0.0

    if r0 >= h[hi_idx]:
        r_star = r0
        m_active = med_upper
    else:
        # Continuous piecewise-linear root of f(r) = r - beta * median(H U {r}^k) = 0
        # f(0) <= 0 and f(hi) > 0 for hi = max(h[-1], r0) * max(2.0, beta) + 1.0
        def _med_with(r_val):
            comb = np.concatenate([h, np.full(k, r_val, dtype=np.float64)])
            return float(np.median(comb))

        lo_b = 0.0
        hi_b = max(float(h[-1]), r0, 1.0) * max(2.0, beta + 1.0)
        while hi_b - beta * _med_with(hi_b) <= 0.0:
            hi_b *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo_b + hi_b)
            if mid - beta * _med_with(mid) >= 0.0:
                hi_b = mid
            else:
                lo_b = mid
        r_star = 0.5 * (lo_b + hi_b)
        m_active = _med_with(r_star)

    c_t_target = float(lam) * m_active
    # Guarantee strict unclipped margin under clip_updates' (norm + 1e-7 <= C_t) in float32
    max_safe = max(0.0, c_t_target - 1e-5)
    r_star = min(r_star, max_safe)
    return float(r_star), float(m_active), float(c_t_target)


def apply_adaptive_attack(U, mal_ids, active_cids, attack, lam, blend_alpha=None, margin=0.99):
    """Construct defense-aware white-box updates strictly below C_t = lam * m_active.

    Supported attacks:
      - 'mr-subclip': exact poisoned MR direction (U[i] already trained on poisoned labels) scaled to R* = margin * C_t.
      - 'anti-agg-blend': untargeted cosine-preserving blend of attacker's benign unit direction u_benign and the
        negative unit mean of active honest updates (-u_bar_honest):
            d_i = (1 - blend_alpha) * u_benign_i + blend_alpha * (-u_bar_honest),
        renormalized and scaled to R* = margin * C_t.

    Returns (V, diag_dict) without mutating U.
    """
    if attack not in ADAPTIVE_ATTACKS:
        raise ValueError(f'Unknown adaptive attack: {attack}')
    if not len(mal_ids):
        return U, {'target_norm': 0.0, 'm_active': 0.0, 'c_t_target': 0.0}

    mal_set = set(int(c) for c in mal_ids)
    act_list = list(range(U.shape[0])) if active_cids is None else [int(c) for c in active_cids]
    active_honest = [c for c in act_list if c not in mal_set]
    active_mal = [c for c in act_list if c in mal_set]

    norms = torch.linalg.vector_norm(U, dim=1).detach().cpu().double().numpy()
    honest_norms = norms[active_honest] if active_honest else np.zeros(0, dtype=np.float64)
    target_norm, m_active, c_t_target = fixed_point_subclip_norm(
        honest_norms, k_active=len(active_mal), lam=lam, margin=margin,
    )

    V = U.clone()
    eps = 1e-12
    if attack == 'mr-subclip':
        for cid in mal_ids:
            vec = U[cid].double()
            nrm = float(torch.linalg.vector_norm(vec).item())
            if nrm > eps and target_norm > 0.0:
                V[cid] = (vec * (target_norm / nrm)).to(U.dtype)
            else:
                V[cid] = torch.zeros_like(U[cid])
    else:  # 'anti-agg-blend'
        if blend_alpha is None or not (0.0 <= float(blend_alpha) <= 1.0):
            raise ValueError('anti-agg-blend requires blend_alpha in [0, 1]')
        alpha = float(blend_alpha)
        if active_honest:
            h_mean = U[active_honest].double().mean(dim=0)
            h_nrm = float(torch.linalg.vector_norm(h_mean).item())
            u_bar_honest = (h_mean / h_nrm) if h_nrm > eps else torch.zeros_like(h_mean)
        else:
            u_bar_honest = torch.zeros(U.shape[1], dtype=torch.float64, device=U.device)
        for cid in mal_ids:
            b_vec = U[cid].double()
            b_nrm = float(torch.linalg.vector_norm(b_vec).item())
            u_benign = (b_vec / b_nrm) if b_nrm > eps else torch.zeros_like(b_vec)
            blended = (1.0 - alpha) * u_benign + alpha * (-u_bar_honest)
            bl_nrm = float(torch.linalg.vector_norm(blended).item())
            if bl_nrm > eps and target_norm > 0.0:
                V[cid] = (blended * (target_norm / bl_nrm)).to(U.dtype)
            else:
                V[cid] = torch.zeros_like(U[cid])

    return V, {'target_norm': target_norm, 'm_active': m_active, 'c_t_target': c_t_target}


def minmax_perturbation(H, dev_type=MINMAX_DEFAULT_DEV, eps=1e-12):
    """Compute Shejwalkar & Houmansadr (NDSS 2021, Sec. IV-A) perturbation vector Delta_p on float64 benign updates H.

    Returns (mean_H, delta_p) both as float64 1D tensors of shape (d,).
    Sign convention matches Eq. (6): Delta_m = mean(H) + gamma * Delta_p, where:
      - 'unit_vec' (authors' released-code default): -mean(H) / ||mean(H)||_2
      - 'std':  -std(H, dim=0)  (with Bessel unbiased=(|H|>1), near-zero coords clamped to 0)
      - 'sign': -sign(mean(H))
    If ||delta_p||_2 <= eps, returns zero delta_p so callers cleanly fall back to gamma = 0 (Delta_m = mean(H)).
    """
    if dev_type not in MINMAX_DEV_TYPES:
        raise ValueError(f'Unknown min-max dev_type: {dev_type!r} (expected one of {MINMAX_DEV_TYPES})')
    H64 = H.detach().double()
    mean_h = H64.mean(dim=0)
    if dev_type == 'unit_vec':
        nrm = float(torch.linalg.vector_norm(mean_h).item())
        delta_p = (-mean_h / nrm) if nrm > eps else torch.zeros_like(mean_h)
    elif dev_type == 'sign':
        delta_p = -torch.sign(mean_h)
    else:  # 'std'
        std_h = torch.std(H64, dim=0, unbiased=(H64.shape[0] > 1))
        std_h = torch.where(std_h > eps, std_h, torch.zeros_like(std_h))
        delta_p = -std_h
    if float(torch.linalg.vector_norm(delta_p).item()) <= eps:
        delta_p = torch.zeros_like(mean_h)
    return mean_h, delta_p


def minmax_attack(U, mal_ids, active_cids=None, dev_type=MINMAX_DEFAULT_DEV,
                  gamma_init=MINMAX_GAMMA_INIT, tol=MINMAX_TOL, eps=1e-12):
    """AGR-agnostic Min-Max attack (Shejwalkar & Houmansadr, NDSS 2021, Sec. IV-C Eq. 6 & Sec. IV-D Alg. 1).

    Threat model: full knowledge of active benign updates H in round t, zero knowledge of the server AGR.
    Finds the maximal gamma >= 0 (within tolerance `tol`) such that:
        Delta_m = mean(H) + gamma * Delta_p
        max_{i in H} ||Delta_m - Delta_i||_2 <= max_{i, j in H} ||Delta_i - Delta_j||_2.
    All malicious clients in `mal_ids` submit the identical malicious update Delta_m.
    Returns (V, diag_dict) without mutating U.
    """
    if not len(mal_ids):
        return U, {'gamma': 0.0, 'max_benign_dist': 0.0, 'max_mal_dist': 0.0, 'dev_type': dev_type}
    if gamma_init <= 0 or tol <= 0:
        raise ValueError('gamma_init and tol must be > 0')

    mal_set = set(int(c) for c in mal_ids)
    act_list = list(range(U.shape[0])) if active_cids is None else [int(c) for c in active_cids]
    active_honest = [c for c in act_list if c not in mal_set]
    if not active_honest:
        return U.clone(), {'gamma': 0.0, 'max_benign_dist': 0.0, 'max_mal_dist': 0.0, 'dev_type': dev_type}

    H = U[active_honest].detach().double()
    mean_h, delta_p = minmax_perturbation(H, dev_type=dev_type, eps=eps)
    # Exact pairwise squared distances in float64 (matching our_attack_dist and multi_krum precision)
    if H.shape[0] >= 2:
        pdist2 = torch.cdist(H, H, p=2.0, compute_mode='donot_use_mm_for_euclid_dist').pow(2)
        max_dist2 = float(pdist2.max().item())
    else:
        max_dist2 = 0.0

    dp_norm = float(torch.linalg.vector_norm(delta_p).item())
    if max_dist2 <= 0.0 or dp_norm <= eps:
        mal_vec = mean_h
        gamma_succ = 0.0
        max_mal_dist2 = float((H - mal_vec.unsqueeze(0)).pow(2).sum(dim=1).max().item())
    else:
        def _feasible(g_val):
            cand = mean_h + g_val * delta_p
            d2 = float((H - cand.unsqueeze(0)).pow(2).sum(dim=1).max().item())
            return d2 <= max_dist2, d2

        # Ensure Algorithm 1 precondition: initial gamma starts strictly above the feasible region
        g_start = float(gamma_init)
        while _feasible(g_start)[0] and g_start < 1e12:
            g_start *= 2.0

        # Algorithm 1 dyadic search (Shejwalkar & Houmansadr NDSS 2021, Sec. IV-D / our_attack_dist)
        # Invariant at top of loop: bracket width (upper_fail - gamma_succ) == 2 * step, so stopping when
        # 2 * step <= tol guarantees 0 <= gamma* - gamma_succ <= tol strictly.
        lamda = g_start
        step = g_start
        gamma_succ = 0.0
        while 2.0 * step > float(tol):
            ok, _ = _feasible(lamda)
            if ok:
                gamma_succ = lamda
                lamda = lamda + step * 0.5
            else:
                lamda = lamda - step * 0.5
            step *= 0.5

        mal_vec = mean_h + gamma_succ * delta_p
        max_mal_dist2 = float((H - mal_vec.unsqueeze(0)).pow(2).sum(dim=1).max().item())

    V = U.clone()
    mal_cast = mal_vec.to(dtype=U.dtype, device=U.device)
    for cid in mal_ids:
        V[int(cid)] = mal_cast
    return V, {
        'gamma': float(gamma_succ),
        'max_benign_dist': float(math.sqrt(max(0.0, max_dist2))),
        'max_mal_dist': float(math.sqrt(max(0.0, max_mal_dist2))),
        'dev_type': dev_type,
    }
