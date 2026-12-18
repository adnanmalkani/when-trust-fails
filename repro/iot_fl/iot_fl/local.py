"""Local-epoch training for the local protocols (fedavg-local, rffl). IOT_PHASE2_PLAN §3.3, §4.

Every client runs E epochs of plain SGD (batch B, reshuffled each epoch from the 'minibatch' stream, learning rate
lr * lr_decay**k in the client's k-th epoch since the start of the run, as RFFL steps its ExponentialLR scheduler once
per epoch). The update is Delta_i = w_i(after) - w_i(before).

Two implementations with identical semantics:
- `loop_local_train`: one client at a time (reference).
- `vmap_local_train`: all clients in lock-step. Client i has ceil(n_i / B) steps per epoch; the loop runs
  max_i ceil(n_i / B) steps. A client with no batch left gets a zero update (masked). A short last batch is padded to B
  rows and the loss is the mean over its real rows only (row weights), so it equals the loop's mean over the short batch.

Minibatch orders are drawn on the CPU in client order, the same draws for both implementations.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


def epoch_orders(rng, client_idx, E):
    """Per client, E random permutations of its rows (global indices), drawn in client order then epoch order."""
    return [[c[rng.permutation(len(c))] for _ in range(E)] for c in client_idx]


def stacked_params(models):
    names = [n for n, _ in models[0].named_parameters()]
    return {n: torch.stack([dict(m.named_parameters())[n].detach() for m in models]) for n in names}


def flatten_params(p, names):
    """Stacked params dict -> (n_clients, d)."""
    n = next(iter(p.values())).shape[0]
    return torch.cat([p[k].reshape(n, -1) for k in names], 1)


def loop_local_train(model_fn, start, X, y, orders, B, lr, lr_decay, epoch0, class_weight=None):
    """start: (n_clients, d) flat start weights. model_fn() -> a fresh module of the right shape (on X's device).
    Returns (n_clients, d) flat weights after training."""
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    out = []
    for i, client_orders in enumerate(orders):
        m = model_fn()
        vector_to_parameters(start[i].clone(), m.parameters())
        params = list(m.parameters())
        for e, order in enumerate(client_orders):
            step_lr = lr * lr_decay ** (epoch0 + e)
            for s in range(0, len(order), B):
                idx = torch.as_tensor(order[s:s + B], device=X.device)
                loss = F.cross_entropy(m(X[idx]), y[idx], weight=class_weight, reduction='mean')
                gs = torch.autograd.grad(loss, params)
                with torch.no_grad():
                    for p, g in zip(params, gs):
                        p -= step_lr * g
        out.append(parameters_to_vector(m.parameters()).detach())
    return torch.stack(out)


class VmapLocalTrainer:
    def __init__(self, model, class_weight=None):
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        self.shapes = [p.shape for _, p in model.named_parameters()]
        self.sizes = [p.numel() for p in model.parameters()]
        cw = class_weight

        def loss_fn(p, x, t, w):
            ce = F.cross_entropy(functional_call(model, p, (x,)), t, reduction='none')
            eff_w = w * cw[t] if cw is not None else w
            denom = eff_w.sum()
            return (ce * eff_w).sum() / torch.where(denom > 0, denom, torch.ones_like(denom))

        self._g = vmap(grad(loss_fn), in_dims=(0, 0, 0, 0))

    def unflatten(self, flat):
        n = flat.shape[0]
        return {k: t.reshape(n, *shape) for k, t, shape in zip(self.names, flat.split(self.sizes, 1), self.shapes)}

    def __call__(self, start, X, y, orders, B, lr, lr_decay, epoch0):
        n = start.shape[0]
        p = self.unflatten(start.clone())
        dev = X.device
        E = len(orders[0])
        for e in range(E):
            step_lr = lr * lr_decay ** (epoch0 + e)
            steps = [math.ceil(len(orders[i][e]) / B) for i in range(n)]
            for s in range(max(steps)):
                idx = np.zeros((n, B), dtype=np.int64)
                w = np.zeros((n, B), dtype=np.float32)
                for i in range(n):
                    chunk = orders[i][e][s * B:(s + 1) * B]
                    idx[i, :len(chunk)] = chunk
                    w[i, :len(chunk)] = 1.0
                active = torch.as_tensor(w.sum(1) > 0, device=dev)
                idx_t = torch.as_tensor(idx, device=dev)
                G = self._g(p, X[idx_t], y[idx_t], torch.as_tensor(w, device=dev))
                with torch.no_grad():
                    for k in self.names:
                        mask = active.view(-1, *([1] * (p[k].dim() - 1))).to(p[k].dtype)
                        p[k] = p[k] - step_lr * mask * G[k]
        return flatten_params(p, self.names).detach()


def adaptive_clip_threshold(delta, active_ids, lam):
    """Round-specific adaptive clipping threshold C_t = lam * median_{j in active_ids}(||Delta_j||_2).

    Computed across all active clients in R_set without any knowledge of malicious identities. Uses the standard
    statistical midpoint median (average of the middle two norms when |active_ids| is even).
    Returns (C_t, median_active_norm) as Python floats.
    """
    if lam is None or lam <= 0:
        raise ValueError('adaptive clip lambda must be > 0')
    norms = torch.linalg.vector_norm(delta, dim=1)
    idx = sorted(set(active_ids)) if active_ids is not None else list(range(delta.shape[0]))
    if not idx:
        idx = list(range(delta.shape[0]))
    active_norms = norms[idx].detach().cpu().double().numpy()
    med = float(np.median(active_norms))
    return float(lam) * med, med


def clip_updates(delta, gamma):
    """RFFL's clipping, exactly (RFFL_run.py honest participants and adversaries): norm_value = |Delta| + 1e-7; if
    norm_value > gamma, Delta <- gamma * Delta / norm_value. gamma None = no clipping (tuning runs only).
    When gamma == 0 (e.g. adaptive median norm == 0), zero-norm updates stay unclipped and non-zero updates are
    zeroed cleanly with no NaN/Inf.
    Returns (clipped, norms_before, clipped_mask)."""
    norms = torch.linalg.vector_norm(delta, dim=1)
    if gamma is None:
        return delta, norms, torch.zeros_like(norms, dtype=torch.bool)
    norm_value = norms + 1e-7
    over = (norms > 0) if gamma == 0 else (norm_value > gamma)
    factor = torch.where(over, gamma / norm_value, torch.ones_like(norms))
    return delta * factor.unsqueeze(1), norms, over
