"""FLTrust root set, carved per seed from the train split before client partitioning.

The default is equal quotas per class (the fltrust_pt `stratified` mode with no bias). When `size` does not divide by
the number of classes, the remainder goes to classes chosen at random by the seed. `bias_class`/`p` give a
class-biased root (FLTrust Table V style; needed later for step 7): `bias_class` gets round(p * size), and the rest
is spread equally over the other classes.

Root and client pool are disjoint, and together they are the whole train split. The test and validation splits are
separate arrays, so the root can never overlap them.
"""
import numpy as np

ROOT_STREAM = 1  # stream tag so the root draw is independent of other per-seed streams


def root_quota(num_classes, size, rng, bias_class=None, p=None):
    q = np.zeros(num_classes, dtype=np.int64)
    others = np.arange(num_classes)
    if bias_class is not None:
        q[bias_class] = int(round(p * size))
        others = others[others != bias_class]
    rest = size - q.sum()
    q[others] += rest // len(others)
    extra = rng.permutation(others)[: rest % len(others)]
    q[extra] += 1
    return q


def stratified_quota(y_train, num_classes, size, rng):
    """Prevalence-proportional quotas matching y_train class frequencies via largest-remainder rounding, guaranteeing
    at least 1 example for every present class when size >= number of present classes."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=num_classes)
    present = np.flatnonzero(counts > 0)
    if size < len(present):
        raise ValueError('root size {} smaller than number of present classes {}'.format(size, len(present)))
    exact = counts.astype(np.float64) * (float(size) / float(counts.sum()))
    q = np.floor(exact).astype(np.int64)
    # Guarantee >= 1 for every present class
    for c in present:
        if q[c] == 0:
            q[c] = 1
    # Adjust total to equal size using largest-remainder order (deterministic tie-break via rng)
    tie = rng.random(num_classes)
    rem = exact - np.floor(exact)
    while int(q.sum()) < size:
        cands = [int(c) for c in present if q[c] < counts[c]]
        if not cands:
            raise ValueError('not enough rows to fill root size {}'.format(size))
        best = max(cands, key=lambda c: (rem[c], tie[c]))
        q[best] += 1
        rem[best] = -1.0
    while int(q.sum()) > size:
        cands = [int(c) for c in present if q[c] > 1]
        best = min(cands, key=lambda c: (rem[c], tie[c]))
        q[best] -= 1
        rem[best] = 2.0
    return q


def carve_root(y_train, num_classes, seed, size=100, bias_class=None, p=None, mode='balanced'):
    """Return (root_pos, pool_pos): sorted positions into the train split.
    mode='balanced': equal quotas per class (default, unchanged); supports bias_class/p.
    mode='stratified': prevalence-proportional quotas matching y_train class frequencies."""
    rng = np.random.default_rng([seed, ROOT_STREAM])
    if mode == 'balanced':
        quota = root_quota(num_classes, size, rng, bias_class, p)
    elif mode == 'stratified':
        if bias_class is not None or p is not None:
            raise ValueError('bias_class/p only apply to mode="balanced"')
        quota = stratified_quota(y_train, num_classes, size, rng)
    else:
        raise ValueError('mode must be "balanced" or "stratified", got {!r}'.format(mode))
    root = []
    for c in range(num_classes):
        cand = np.flatnonzero(y_train == c)
        if len(cand) < quota[c]:
            raise ValueError('class {} has {} train rows, root quota {}'.format(c, len(cand), quota[c]))
        root.append(rng.choice(cand, size=quota[c], replace=False))
    root = np.sort(np.concatenate(root))
    pool = np.setdiff1d(np.arange(len(y_train)), root)
    return root, pool
