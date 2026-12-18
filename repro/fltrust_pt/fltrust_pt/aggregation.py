"""Aggregation rules. Updates are flat gradient vectors; the global model does theta <- theta - lr * g."""
import torch

EPS = 1e-9


def fltrust(U, g0):
    """Port of nd_aggregation.fltrust (fltrust/nd_aggregation.py:20-39), same eps placement.

    U: (n, d) client updates (after any attack). g0: (d,) server update.
    Returns (g, diag) where diag holds per-client cos, ts, weight, included, norm, plus server_norm.
    """
    norms = torch.linalg.vector_norm(U, dim=1)
    n0 = torch.linalg.vector_norm(g0)
    cos = (U @ g0) / (n0 + EPS) / (norms + EPS)          # :27
    ts = torch.clamp(cos, min=0)                          # :31 ReLU
    weight = ts / (ts.sum() + EPS)                        # :32
    scale = weight * n0 / (norms + EPS)                   # :36 magnitude normalisation
    g = (scale.unsqueeze(1) * U).sum(0)                   # :39
    diag = {'cos': cos, 'ts': ts, 'weight': weight, 'included': ts > 0, 'norm': norms, 'server_norm': n0}
    return g, diag


def fedavg(U, n_samples):
    """FedAvg as defined in the paper (Sec. II-A-1): g = sum_i |D_i| / N * g_i. Not in the demo code."""
    w = n_samples.to(U.dtype) / n_samples.sum()
    g = (w.unsqueeze(1) * U).sum(0)
    diag = {'weight': w, 'included': torch.ones_like(w, dtype=torch.bool),
            'norm': torch.linalg.vector_norm(U, dim=1)}
    return g, diag
