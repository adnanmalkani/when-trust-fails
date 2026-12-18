"""Root-bias instability analysis. Read-only on run folders; no effect on runs.

Everything is derived from what every run already logs:
- settings.json `root_class_counts` -> per-class root composition;
- clients.csv `malicious` (the first nbyz clients) and label histograms;
- cos.csv (cosine of each client's received update with g0), ts.csv (trust score = ReLU(cos)) -> per-round cosine
  distributions for honest / malicious clients and the fraction of clients at zero trust;
- norm.csv `server` -> root-update norm |g0| per round;
- test.csv -> collapse and collapse onset.

Collapse (predeclared collapse rule): FedAvg no-attack mean final test error 0.1147
-> a run has collapsed if its final test error > 0.3147 (balanced accuracy < 0.6853; the FMNIST test set is balanced).
Onset = the first evaluation iteration from which the error stays above the threshold until the end.
"""
import csv
import json
from pathlib import Path

import numpy as np

FEDAVG_NO_ATTACK_MEAN_ERR = 0.1147
COLLAPSE_DROP = 0.20
COLLAPSE_ERR = FEDAVG_NO_ATTACK_MEAN_ERR + COLLAPSE_DROP      # 0.3147
QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)


def read_matrix(path):
    """CSV with header iter,c0..c{n-1}[,server] -> (iters, matrix of client columns, server column or None)."""
    with open(path) as f:
        rows = list(csv.reader(f))
    head, body = rows[0], np.array(rows[1:], dtype=float)
    cols = [i for i, h in enumerate(head) if h.startswith('c') and h[1:].isdigit()]
    server = body[:, head.index('server')] if 'server' in head else None
    return body[:, 0].astype(int), body[:, cols], server


def collapse_onset(iters, errs, threshold=COLLAPSE_ERR):
    """First evaluation iteration from which every later error (inclusive) is > threshold; None otherwise."""
    onset = None
    for it, e in zip(iters, errs):
        if e > threshold:
            if onset is None:
                onset = int(it)
        else:
            onset = None
    return onset


def collapse(run_dir, threshold=COLLAPSE_ERR):
    with open(Path(run_dir) / 'test.csv') as f:
        rows = list(csv.DictReader(f))
    iters = [int(r['iter']) for r in rows]
    errs = [float(r['test_err']) for r in rows]
    final = errs[-1]
    return {'final_test_err': final, 'threshold': threshold, 'collapsed': bool(final > threshold),
            'onset_iter': collapse_onset(iters, errs, threshold) if final > threshold else None}


def malicious_mask(run_dir):
    with open(Path(run_dir) / 'clients.csv') as f:
        return np.array([int(r['malicious']) for r in csv.DictReader(f)], dtype=bool)


def trust_rounds(run_dir):
    """Per round: fraction of all / honest / malicious clients at zero trust, cosine quantiles for honest and malicious
    clients, |g0|. Returns a dict of equal-length numpy arrays (keys listed in TRUST_COLUMNS)."""
    d = Path(run_dir)
    mal = malicious_mask(d)
    it, cos, _ = read_matrix(d / 'cos.csv')
    it2, ts, _ = read_matrix(d / 'ts.csv')
    it3, _, g0 = read_matrix(d / 'norm.csv')
    if not (np.array_equal(it, it2) and np.array_equal(it, it3)):
        raise ValueError('iteration columns differ between cos/ts/norm in {}'.format(d))
    zero = ts == 0
    out = {'iter': it, 'frac_zero_all': zero.mean(1), 'frac_zero_honest': zero[:, ~mal].mean(1),
           'frac_zero_malicious': zero[:, mal].mean(1) if mal.any() else np.full(len(it), np.nan),
           'all_zero': zero.all(1).astype(int), 'root_norm': g0}
    for name, m in (('honest', ~mal), ('malicious', mal)):
        for q in QUANTILES:
            key = 'cos_{}_q{:g}'.format(name, q * 100)
            out[key] = np.quantile(cos[:, m], q, axis=1) if m.any() else np.full(len(it), np.nan)
    return out


TRUST_COLUMNS = ['iter', 'frac_zero_all', 'frac_zero_honest', 'frac_zero_malicious', 'all_zero', 'root_norm'] + \
    ['cos_{}_q{:g}'.format(n, q * 100) for n in ('honest', 'malicious') for q in QUANTILES]


def write_trust_rounds(run_dir, path):
    t = trust_rounds(run_dir)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(TRUST_COLUMNS)
        for i in range(len(t['iter'])):
            w.writerow([int(t['iter'][i])] + ['{:.6g}'.format(float(t[k][i])) for k in TRUST_COLUMNS[1:]])


def root_composition(run_dir):
    s = json.loads((Path(run_dir) / 'settings.json').read_text())
    counts = np.array(s['root_class_counts'], dtype=int)
    return {'counts': counts.tolist(), 'shares': (counts / counts.sum()).tolist(), 'p': s['p']}
