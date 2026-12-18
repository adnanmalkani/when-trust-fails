"""Server aggregation rules.

- fedavg and fltrust: copied unchanged from fltrust_pt/fltrust_pt/aggregation.py @ b216a91
  (the port of the MXNet demo nd_aggregation.py, same eps placement).
- coord_median: coordinate-wise statistical median (Yin et al., ICML 2018), using exact midpoint average for even N.
- trimmed_mean: coordinate-wise trimmed mean (Yin et al., ICML 2018) with explicit per-tail integer trim_k.
- multi_krum: Blanchard et al. (NeurIPS 2017) Multi-Krum with fixed server Byzantine budget f, standard N - f - 2
  closest neighbors, averaging the top m = N - f updates (or explicit m).
"""
import torch

EPS = 1e-9


def fedavg(U, n_samples):
    """g = sum_i n_i / sum(n) * g_i."""
    w = n_samples.to(U.dtype) / n_samples.sum()
    g = (w.unsqueeze(1) * U).sum(0)
    diag = {'weight': w, 'included': torch.ones_like(w, dtype=torch.bool), 'norm': torch.linalg.vector_norm(U, dim=1)}
    return g, diag


def fltrust(U, g0):
    """U: (n, d) client updates. g0: (d,) server (root) update. Returns (g, diag).

    c_i = cos(g_i, g0); TS_i = ReLU(c_i); weight_i = TS_i / sum(TS); each g_i rescaled to |g0|. If every TS_i is 0 the
    update is the zero vector (the demo's eps terms, kept as in the port)."""
    norms = torch.linalg.vector_norm(U, dim=1)
    n0 = torch.linalg.vector_norm(g0)
    cos = (U @ g0) / (n0 + EPS) / (norms + EPS)
    ts = torch.clamp(cos, min=0)
    weight = ts / (ts.sum() + EPS)
    scale = weight * n0 / (norms + EPS)
    g = (scale.unsqueeze(1) * U).sum(0)
    diag = {'cos': cos, 'ts': ts, 'weight': weight, 'included': ts > 0, 'norm': norms, 'server_norm': n0}
    return g, diag


def coord_median(U):
    """Coordinate-wise statistical median across rows of U: (n, d). Exact midpoint average when n is even.

    diag['weight'] reports each client's fraction of selected median coordinates (sums to 1.0).
    """
    n, d = U.shape
    if n < 1:
        raise ValueError('coord_median requires n >= 1')
    sorted_u, sorted_idx = torch.sort(U, dim=0)
    if n % 2 == 1:
        mid = n // 2
        g = sorted_u[mid]
        sel = sorted_idx[mid:mid + 1]
    else:
        lo, hi = n // 2 - 1, n // 2
        g = 0.5 * (sorted_u[lo] + sorted_u[hi])
        sel = sorted_idx[lo:hi + 1]
    counts = torch.bincount(sel.reshape(-1), minlength=n).to(U.dtype)
    w = counts / float(sel.numel())
    diag = {'weight': w, 'included': counts > 0, 'norm': torch.linalg.vector_norm(U, dim=1)}
    return g, diag


def trimmed_mean(U, trim_k):
    """Coordinate-wise trimmed mean removing `trim_k` smallest and `trim_k` largest values per coordinate.

    Parameterized by an explicit integer `trim_k` (never rounded down silently from a fraction).
    Requires 0 <= trim_k and 2 * trim_k < n.
    diag['weight'] reports each client's exact coordinate-inclusion share across the (n - 2 * trim_k) * d kept entries.
    """
    n, d = U.shape
    if not isinstance(trim_k, int) or trim_k < 0 or 2 * trim_k >= n:
        raise ValueError('trimmed_mean requires integer trim_k >= 0 with 2 * trim_k < n (got trim_k={}, n={})'.format(
            trim_k, n))
    sorted_u, sorted_idx = torch.sort(U, dim=0)
    if trim_k > 0:
        kept_u = sorted_u[trim_k:n - trim_k]
        kept_idx = sorted_idx[trim_k:n - trim_k]
    else:
        kept_u = sorted_u
        kept_idx = sorted_idx
    g = kept_u.mean(dim=0)
    counts = torch.bincount(kept_idx.reshape(-1), minlength=n).to(U.dtype)
    w = counts / float(kept_idx.numel())
    # Exact fraction of coordinates where each client's value lies inside the retained (untrimmed) range [lo, hi]
    lo_val = sorted_u[trim_k]
    hi_val = sorted_u[n - 1 - trim_k]
    in_range = (U >= lo_val.unsqueeze(0)) & (U <= hi_val.unsqueeze(0))
    kept_coord_frac = in_range.to(U.dtype).mean(dim=1)
    slot_coord_frac = counts / float(d)
    diag = {'weight': w, 'included': counts > 0, 'norm': torch.linalg.vector_norm(U, dim=1),
            'kept_coord_frac': kept_coord_frac, 'slot_coord_frac': slot_coord_frac}
    return g, diag


def multi_krum(U, f, m=None):
    """Blanchard et al. (2017) Multi-Krum with fixed server Byzantine budget f.

    Computes exact pairwise squared Euclidean distances in float64, scores each client by the sum of squared distances
    to its `k_nb = n - f - 2` closest other clients, selects the `m` (default `n - f`) lowest-scoring clients, and
    returns their unweighted mean.
    """
    n, d = U.shape
    if m is None:
        m = n - f
    if not isinstance(f, int) or f < 0:
        raise ValueError('multi_krum requires integer f >= 0, got {!r}'.format(f))
    k_nb = n - f - 2
    if k_nb < 1:
        raise ValueError('multi_krum requires n - f - 2 >= 1 (got n={}, f={})'.format(n, f))
    if not isinstance(m, int) or not (1 <= m <= n):
        raise ValueError('multi_krum requires integer m in [1, n] (got m={}, n={})'.format(m, n))
    u64 = U.detach().double()
    # Exact pairwise squared distances without ||a||^2 + ||b||^2 - 2 a.b cancellation
    dist2 = torch.cdist(u64, u64, p=2.0, compute_mode='donot_use_mm_for_euclid_dist').pow(2)
    dist2.fill_diagonal_(float('inf'))
    nearest, _ = torch.topk(dist2, k=k_nb, dim=1, largest=False)
    scores = nearest.sum(dim=1)
    selected = torch.argsort(scores, stable=True)[:m]
    g = U[selected].mean(dim=0)
    included = torch.zeros(n, dtype=torch.bool, device=U.device)
    included[selected] = True
    w = torch.zeros(n, dtype=U.dtype, device=U.device)
    w[selected] = 1.0 / float(m)
    diag = {'weight': w, 'included': included, 'norm': torch.linalg.vector_norm(U, dim=1),
            'krum_scores': scores.to(U.dtype), 'selected': selected}
    return g, diag
