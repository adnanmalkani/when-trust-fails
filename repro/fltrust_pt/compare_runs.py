"""Compare two run folders (e.g. Step A loop/CPU vs Step B vmap/MPS, same seed and settings).

Primary criterion: |test_err_A - test_err_B| <= tol at every common evaluation (default 0.005).
Supporting evidence (reported, not part of the verdict): round-1 agreement of the per-client logs. Round 1 is computed
from identical weights and minibatches, so it isolates implementation/numerics from trajectory divergence.

Usage: python compare_runs.py RUN_A RUN_B [--tol 0.005]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def read(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return rows[0], np.array(rows[1:], dtype=float)


def compare(a, b, tol=0.005, verbose=True):
    a, b = Path(a), Path(b)
    _, ta = read(a / 'test.csv')
    _, tb = read(b / 'test.csv')
    common = sorted(set(ta[:, 0]) & set(tb[:, 0]))
    if not common:
        raise ValueError('no common evaluation iterations')
    ea = {r[0]: r[1] for r in ta}
    eb = {r[0]: r[1] for r in tb}
    diffs = [(int(it), ea[it], eb[it], abs(ea[it] - eb[it])) for it in common]
    ok = all(d[3] <= tol for d in diffs)
    out = {'pass': ok, 'max_abs_diff': max(d[3] for d in diffs), 'evals': diffs}

    support = {}
    for name in ('cos', 'weight', 'norm', 'root_loss'):
        fa, fb = a / '{}.csv'.format(name), b / '{}.csv'.format(name)
        if fa.exists() and fb.exists():
            xa, xb = read(fa)[1][:, 1:], read(fb)[1][:, 1:]
            r1 = np.abs(xa[0] - xb[0]).max()
            scale = max(np.abs(xa[0]).max(), 1e-12)
            per_round = np.abs(xa - xb).max(1) / np.maximum(np.abs(xa).max(1), 1e-12)
            first_div = int(np.argmax(per_round > 1e-3)) + 1 if (per_round > 1e-3).any() else None
            support[name] = {'round1_max_abs': float(r1), 'round1_max_rel': float(r1 / scale),
                             'first_round_rel_diff_gt_1e-3': first_div}
    fa, fb = a / 'included.csv', b / 'included.csv'
    if fa.exists() and fb.exists():
        ia, ib = read(fa)[1][:, 1:], read(fb)[1][:, 1:]
        support['included'] = {'round1_identical': bool((ia[0] == ib[0]).all()),
                               'rounds_identical_frac': float((ia == ib).all(1).mean())}
    out['support'] = support

    if verbose:
        print('A:', a)
        print('B:', b)
        print('  iter   err_A    err_B    |diff|')
        for it, x, y, d in diffs:
            print('  {:5d}  {:.4f}   {:.4f}   {:.4f}{}'.format(it, x, y, d, '' if d <= tol else '  > tol'))
        for k, v in support.items():
            print('  {:9s} {}'.format(k, v))
        print('  -> {} (max |diff| {:.4f}, tol {})'.format('PASS' if ok else 'FAIL', out['max_abs_diff'], tol))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_a')
    p.add_argument('run_b')
    p.add_argument('--tol', type=float, default=0.005)
    a = p.parse_args()
    sys.exit(0 if compare(a.run_a, a.run_b, a.tol)['pass'] else 1)


if __name__ == '__main__':
    main()
