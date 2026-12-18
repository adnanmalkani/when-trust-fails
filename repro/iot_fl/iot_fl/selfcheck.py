"""float32 vs float64 gradient self-check on the run's actual gradient path (adapted from fltrust_pt; NOTES 2026-12-01).

Compares the client gradients computed by the run's implementation and device (float32) with a float64 CPU loop on the
same minibatches. Limits: 1e-4 relative L2 for the whole gradient, 1e-3 per parameter tensor.
"""
import copy

import torch

from .clients import flat_grad, loop_client_grads

TOL, TENSOR_TOL = 1e-4, 1e-3


def compare(got, ref, sizes, names):
    got = got.detach().cpu().double()
    total = float((got - ref).norm() / ref.norm().clamp(min=1e-300))
    per = {}
    for name, g, r in zip(names, got.split(sizes, -1), ref.split(sizes, -1)):
        per[name] = float((g - r).norm() / r.norm().clamp(min=1e-300))
    worst = max(per, key=per.get)
    return {'total_rel_l2': total, 'worst_tensor': worst, 'worst_rel_l2': per[worst],
            'passed': total < TOL and per[worst] < TENSOR_TOL}


def fedsgd_selfcheck(model, grad_fn, X, y, mb_idx, root_idx=None, class_weight=None):
    """grad_fn(X, y, mb_idx) -> (N, d) on the run device. X, y, mb_idx (and root_idx) already on that device.
    With root_idx, the server's root-set gradient (FLTrust g0) is checked as well."""
    names = [n for n, _ in model.named_parameters()]
    sizes = [p.numel() for p in model.parameters()]
    U = grad_fn(X, y, mb_idx)
    m64 = copy.deepcopy(model).to('cpu').double()
    p64 = list(m64.parameters())
    cw64 = class_weight.detach().cpu().double() if class_weight is not None else None
    ref = loop_client_grads(m64, p64, X.cpu().double(), y.cpu(), mb_idx.cpu(), class_weight=cw64)
    res = {'clients': compare(U, ref, sizes, names)}
    if root_idx is not None:
        g0 = flat_grad(model, list(model.parameters()), X[root_idx], y[root_idx], class_weight=class_weight)
        r0 = flat_grad(m64, p64, X.cpu().double()[root_idx.cpu()], y.cpu()[root_idx.cpu()], class_weight=cw64)
        res['root'] = compare(g0, r0, sizes, names)
    res['passed'] = all(v['passed'] for v in res.values())
    res['total_rel_l2'] = max(v['total_rel_l2'] for k, v in res.items() if k != 'passed')
    if not res['passed']:
        raise RuntimeError('gradient self-check failed: {}'.format(res))
    return res


def local_selfcheck(model, trainer, X, y, client_idx, B, lr, lr_decay, root_idx=None, root_B=None, class_weight=None):
    """Local protocols: one epoch of the run's local trainer (float32, run device) on short client orders chosen so that
    clients need different numbers of steps, the last batches are short and some clients are masked, vs the float64
    per-client loop on the CPU. Compares the updates Delta = w_after - w_start.
    With root_idx (fltrust-local), the server's root local update is checked against float64 as well."""
    from torch.nn.utils import parameters_to_vector
    from .local import loop_local_train
    names = [n for n, _ in model.named_parameters()]
    sizes = [p.numel() for p in model.parameters()]
    wanted = [2 * B + 7, B + 5, B, 3]
    n = min(len(client_idx), len(wanted))
    orders = [[client_idx[i][:min(len(client_idx[i]), wanted[i])]] for i in range(n)]
    w0 = parameters_to_vector(model.parameters()).detach()
    start = w0.unsqueeze(0).repeat(n, 1)
    W = trainer(start, X, y, orders, B, lr, lr_decay, 0)
    m64 = copy.deepcopy(model).to('cpu').double()
    start64 = start.cpu().double()
    cw64 = class_weight.detach().cpu().double() if class_weight is not None else None
    W64 = loop_local_train(lambda: copy.deepcopy(m64), start64, X.cpu().double(), y.cpu(), orders, B, lr, lr_decay, 0,
                           class_weight=cw64)
    res = compare(W - start, W64 - start64, sizes, names)
    res['steps_per_client'] = [-(-len(o[0]) // B) for o in orders]
    out = {'local': res}
    if root_idx is not None:
        rB = B if root_B is None else root_B
        r_order = [[root_idx]]
        r_start = w0.unsqueeze(0)
        Wr = trainer(r_start, X, y, r_order, rB, lr, lr_decay, 0)
        r_start64 = r_start.cpu().double()
        Wr64 = loop_local_train(lambda: copy.deepcopy(m64), r_start64, X.cpu().double(), y.cpu(), r_order, rB, lr,
                                lr_decay, 0, class_weight=cw64)
        r_res = compare(Wr - r_start, Wr64 - r_start64, sizes, names)
        r_res['steps'] = -(-len(root_idx) // rB)
        out['root'] = r_res
    out['passed'] = all(v['passed'] for v in out.values())
    out['total_rel_l2'] = max(v['total_rel_l2'] for k, v in out.items() if k != 'passed')
    if not out['passed']:
        raise RuntimeError('local-training self-check failed: {}'.format(out))
    return out
