"""Client gradients for the FedSGD protocol (fedavg-sgd, fltrust).

Copied from fltrust_pt/fltrust_pt/clients.py @ b216a91 and changed to mean cross-entropy (decided 2026-12-02) and to
tabular inputs. The loop path is the reference; the vmap path computes all clients in one torch.func call.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


def flat_grad(model, params, X, y, class_weight=None):
    loss = F.cross_entropy(model(X), y, weight=class_weight, reduction='mean')
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])


def draw_minibatches(rng, client_idx, batch_size):
    """One minibatch per client, without replacement, drawn in client order from a numpy Generator on the CPU.
    client_idx: list of int64 numpy arrays (indices into the training arrays). Returns an (N, batch_size) int64 tensor."""
    return torch.from_numpy(np.stack([c[rng.choice(len(c), size=batch_size, replace=False)] for c in client_idx]))


def loop_client_grads(model, params, X, y, mb_idx, class_weight=None):
    return torch.stack([flat_grad(model, params, X[idx], y[idx], class_weight=class_weight) for idx in mb_idx])


class VmapClientGrads:
    """All clients in one vmapped grad call at shared parameters. chunk_size bounds memory (None = all at once)."""

    def __init__(self, model, chunk_size=None, class_weight=None):
        self.model = model
        self.names = [n for n, _ in model.named_parameters()]
        cw = class_weight

        def loss_fn(p, x, t):
            return F.cross_entropy(functional_call(model, p, (x,)), t, weight=cw, reduction='mean')

        self._g = vmap(grad(loss_fn), in_dims=(None, 0, 0), chunk_size=chunk_size)

    def __call__(self, X, y, mb_idx):
        p = {n: t.detach() for n, t in self.model.named_parameters()}
        G = self._g(p, X[mb_idx], y[mb_idx])
        n = mb_idx.shape[0]
        return torch.cat([G[name].reshape(n, -1) for name in self.names], 1)
