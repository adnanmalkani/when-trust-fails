"""Per-client gradients: Step A loop and Step B vmap.

Both return U of shape (n_clients, d): row i is the gradient of the *summed* cross-entropy over client i's minibatch
at the current global model (porting decision: matches MXNet loss.backward()). The vmap path is valid
because with R_l = 1 every client takes its gradient at the same weights (fltrust/test_byz_p.py:223-229).

Note on speed: PyTorch has no vmap batching rule for max_pool2d_backward, so that one op falls back to a per-client
loop. Measured on the M4 (100 clients x 32), the fallback was still fastest. A reshape+amax pool took ~2.5 s/iter and a
strided-slice+maximum pool ~330 ms/iter, against ~157 ms/iter for the fallback. So the standard nn.MaxPool2d is kept
and the warning is silenced.
"""
import warnings

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

warnings.filterwarnings('ignore', message='There is a performance drop because we have not yet implemented the '
                                          'batching rule for aten::max_pool2d_backward')


def flat_grad(model, params, X, y):
    loss = F.cross_entropy(model(X), y, reduction='sum')
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])


def draw_minibatches(train_rng, client_idx_t, batch_size):
    """One minibatch per client, drawn in client order. Both implementations call this, so the RNG stream is identical."""
    return torch.stack([c[torch.from_numpy(train_rng.choice(len(c), size=batch_size, replace=False))]
                        for c in client_idx_t])                                   # (n, batch_size) global indices


def loop_client_grads(model, params, X, y, mb_idx):
    """Step A: one autograd call per client."""
    return torch.stack([flat_grad(model, params, X[idx], y[idx]) for idx in mb_idx])


class VmapClientGrads:
    """Step B: all clients in one vmapped grad call. chunk_size bounds memory (None = all clients at once)."""

    def __init__(self, model, chunk_size=None):
        self.model = model                                   # live parameters are read from here every call
        self.names = [n for n, _ in model.named_parameters()]

        def loss_fn(p, x, t):
            return F.cross_entropy(functional_call(model, p, (x,)), t, reduction='sum')

        self._g = vmap(grad(loss_fn), in_dims=(None, 0, 0), chunk_size=chunk_size)

    def __call__(self, X, y, mb_idx):
        p = {n: t.detach() for n, t in self.model.named_parameters()}
        G = self._g(p, X[mb_idx], y[mb_idx])                      # X[mb_idx]: (n, b, 1, 28, 28)
        n = mb_idx.shape[0]
        return torch.cat([G[name].reshape(n, -1) for name in self.names], 1)
