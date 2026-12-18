"""Aggregate seeds of one setting: mean/std of final-iteration and best test error, and a verdict vs a paper target.

Rule (decided 2026-11-30): reproduced if the 3-seed mean is within +-0.02 of the paper value; for collapse cells
(paper value >= 0.85, i.e. the paper's 0.90) the mean must be >= 0.85. The std is the sample std (ddof=1).

Usage: python summarize.py <setting_dir containing seed*/> [--target 0.11] [--min-seeds 3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOL, COLLAPSE = 0.02, 0.85


def verdict(mean, target):
    if target >= COLLAPSE:
        return 'REPRODUCED' if mean >= COLLAPSE else 'NOT reproduced', '>= {}'.format(COLLAPSE)
    return ('REPRODUCED' if abs(mean - target) <= TOL else 'NOT reproduced'), '{} +- {}'.format(target, TOL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('setting_dir')
    p.add_argument('--target', type=float, default=None, help='paper test error for this cell')
    p.add_argument('--min-seeds', type=int, default=3)
    a = p.parse_args()
    root = Path(a.setting_dir)
    seeds = sorted(root.glob('seed*'))
    done, incomplete = [], []
    for s in seeds:
        f = s / 'summary.json'
        (done if f.exists() else incomplete).append(s)
    if incomplete:
        print('incomplete (no summary.json, excluded):', ', '.join(s.name for s in incomplete))
    if not done:
        sys.exit('no complete seeds under {}'.format(root))
    rows = [dict(json.loads((s / 'summary.json').read_text()), seed=s.name) for s in done]
    out = {'setting_dir': str(root), 'n_seeds': len(rows), 'seeds': [r['seed'] for r in rows]}
    for key in ('final_test_err', 'best_test_err'):
        v = np.array([r[key] for r in rows])
        out[key] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else None, 'values': v.tolist()}
        line = '{:15s} mean {:.4f}  std {}  values {}'.format(
            key, v.mean(), '{:.4f}'.format(v.std(ddof=1)) if len(v) > 1 else 'n/a', ['{:.4f}'.format(x) for x in v])
        if a.target is not None:
            res, rule = verdict(v.mean(), a.target)
            out[key]['verdict'] = res
            line += '  -> {} (target {})'.format(res, rule)
        print(line)
    if len(rows) < a.min_seeds:
        print('WARNING: only {} seed(s); the reproduction rule needs {}'.format(len(rows), a.min_seeds))
    out['target'] = a.target
    (root / 'seeds_summary.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
