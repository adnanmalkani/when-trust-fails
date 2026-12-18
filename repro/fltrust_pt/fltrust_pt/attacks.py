"""Attacks on client updates. The first f rows of U are the malicious clients (nd_aggregation.py:10)."""
import torch


def no_attack(U, f, server=None, generator=None):
    return U


def trim_attack(U, f, server=None, generator=None):
    """Port of byzantine.trim_attack (fltrust/byzantine.py:7-19), Fang et al. full-knowledge Trim attack.

    U: (n, d) honest client updates; rows 0..f-1 are overwritten. Statistics are taken over all client rows
    (including the malicious clients' own honest updates) and, if `server` is given, the server update too.
    That is what the demo does, because the server update is last in the list passed to byz()
    (nd_aggregation.py:16). Pass server=None for the paper's threat model (Sec. III).
    """
    if f == 0:
        return U
    S = U if server is None else torch.cat([U, server.unsqueeze(0)], 0)
    maximum = S.amax(0)                                    # :11
    minimum = S.amin(0)                                    # :12
    direction = torch.sign(S.sum(0))                       # :13
    directed = (direction > 0).to(U.dtype) * minimum + (direction < 0).to(U.dtype) * maximum  # :14
    pos = (direction * directed > 0).to(U.dtype)
    neg = (direction * directed < 0).to(U.dtype)
    U = U.clone()
    for i in range(f):                                     # :16-18, one b ~ 1 + U[0,1) per client and coordinate
        # drawn on CPU from the CPU generator, then moved: identical noise on every device
        b = (1. + torch.rand(directed.shape, generator=generator, dtype=U.dtype)).to(U.device)
        U[i] = directed * (pos / b + neg * b)
    return U


ATTACKS = {'no': no_attack, 'trim_attack': trim_attack}
