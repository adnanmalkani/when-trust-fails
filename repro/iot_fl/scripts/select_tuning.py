"""Apply the seed-0 tuning selection rules to IOT_results/tuning.

    .venv/bin/python scripts/select_tuning.py ton-iot
Reads validation balanced accuracy only. Prints every candidate and the selection; writes nothing.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'IOT_results' / 'tuning'
TIE = 0.001


def val_curve(run):
    rounds, vals = [], []
    with open(run / 'test.csv') as f:
        for row in csv.DictReader(f):
            if row['split'] == 'val':
                rounds.append(int(row['round']))
                vals.append(float(row['balanced_accuracy']))
    return np.array(rounds), np.array(vals)


def runs(ds, algo):
    task = 'multiclass' if ds == 'ton-iot' else 'binary'
    base = ROOT / ds / 'v1' / task / algo / 'none' / 'N10_iid'
    out = []
    for summ in sorted(base.glob('*/seed0/summary.json')):
        run = summ.parent
        st = json.loads((run / 'settings.json').read_text())
        out.append((run, st))
    return out


def pick(cands):
    """cands: list of (score, lr, E, ...). Highest score; ties within TIE -> smaller lr, then smaller E."""
    best = max(c[0] for c in cands)
    tied = [c for c in cands if c[0] >= best - TIE]
    return sorted(tied, key=lambda c: (c[1], c[2]))[0]


def fedsgd(ds, T_max=5000):
    """Post-hoc extension (NOTES 2026-12-03): scored on the T_max-round runs; T candidates = multiples of 250 <= T_max."""
    print('== {} fedavg-sgd ({} rounds, eval every 25)'.format(ds, T_max))
    cands = []
    for run, st in runs(ds, 'fedavg-sgd'):
        r, v = val_curve(run)
        if r[-1] != T_max:
            continue                                   # the earlier 2000-round runs are superseded
        last5 = v[-5:].mean()
        ts = [T for T in range(250, T_max + 1, 250) if abs(v[(r <= T)][-5:].mean() - last5) <= 0.01]
        cands.append((last5, st['lr'], 0, min(ts), run))
        print('  lr {:<6g} val bal_acc mean(last 5) {:.4f} | T rule -> {} | max {:.4f} @ {}'.format(
            st['lr'], last5, min(ts), v.max(), r[v.argmax()]))
    c = pick(cands)
    print('  SELECTED lr {:g}, T {}  (score {:.4f})'.format(c[1], c[3], c[0]))
    return {'lr': c[1], 'T': c[3], 'score': c[0]}


def local(ds):
    print('== {} fedavg-local (100 rounds, eval every round, unclipped)'.format(ds))
    cands = []
    for run, st in runs(ds, 'fedavg-local'):
        r, v = val_curve(run)
        if r[-1] != 100:
            print('  skip incomplete', run)
            continue
        s100 = v[(r >= 96) & (r <= 100)].mean()
        s60 = v[(r >= 56) & (r <= 60)].mean()
        T = 60 if abs(s60 - s100) <= 0.01 else 100
        cands.append((s100, st['lr'], st['E'], T, run))
        print('  lr {:<5g} E {} val bal_acc mean(96-100) {:.4f} mean(56-60) {:.4f} -> T {} | max {:.4f} @ {}'.format(
            st['lr'], st['E'], s100, s60, T, v.max(), r[v.argmax()]))
    c = pick(cands)
    norms = np.loadtxt(c[4] / 'norm.csv', delimiter=',', skiprows=1)[:, 1:]
    gamma = float(np.percentile(norms, 90))
    print('  SELECTED lr {:g}, E {}, T {}  (score {:.4f}); Gamma = p90 of {} honest pre-clip norms = {:.4f} '
          '(median {:.4f}, max {:.4f})'.format(c[1], c[2], c[3], c[0], norms.size, gamma, np.median(norms), norms.max()))
    return {'lr': c[1], 'E': c[2], 'T': c[3], 'score': c[0], 'gamma': gamma, 'run': str(c[4])}


if __name__ == '__main__':
    ds = sys.argv[1]
    res = {'fedsgd': fedsgd(ds), 'local': local(ds)}
    print(json.dumps(res, indent=1))
