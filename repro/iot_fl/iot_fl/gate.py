"""Leakage gate. It blocks FL runs.

For every final feature on its own, and for every source column that maps to more than one feature (one-hot levels,
value + missing indicator) as a group: fit DecisionTreeClassifier(max_depth=4, random_state=0) on train + validation,
score on test, for the binary and the multiclass label. A unit reaching accuracy >= 0.99 on either task is flagged.

gate_status.json records the processed-data hash and the flags. `check_gate` (to be called by the FL runner) refuses
unless the hash matches and every flagged unit has a `reviewed` entry in gate_status.json.

Raw columns kept in step 3 are not tested separately: a tree on one column is invariant to the monotone per-column
transforms used (signed log1p, standardisation), so their result equals the per-feature result.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

from .preprocess import data_hash

THRESHOLD = 0.99
MAX_DEPTH = 4


def load_processed(d):
    d = Path(d)
    arr = {}
    for a in ('X', 'y_mc', 'y_bin'):
        for s in ('train', 'val', 'test'):
            arr[f'{a}_{s}'] = np.load(d / f'{a}_{s}.npy')
    names = json.loads((d / 'feature_names.json').read_text())
    groups = json.loads((d / 'feature_groups.json').read_text())
    return arr, names, groups


def _score(cols, Xf, yf, Xt, yt):
    tree = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=0).fit(Xf[:, cols], yf)
    pred = tree.predict(Xt[:, cols])
    return accuracy_score(yt, pred), balanced_accuracy_score(yt, pred)


def gate_units(names, groups):
    units = [(n, 'feature', [j]) for j, n in enumerate(names)]
    units += [(src, 'group', idx) for src, idx in groups.items() if len(idx) > 1]
    return units


def run_gate(d, threshold=THRESHOLD, reference=True, log=print):
    d = Path(d)
    arr, names, groups = load_processed(d)
    Xf = np.concatenate([arr['X_train'], arr['X_val']])
    Xt = arr['X_test']
    ys = {'bin': (np.concatenate([arr['y_bin_train'], arr['y_bin_val']]), arr['y_bin_test']),
          'mc': (np.concatenate([arr['y_mc_train'], arr['y_mc_val']]), arr['y_mc_test'])}
    base = {t: float(pd.Series(yt).value_counts(normalize=True).iloc[0]) for t, (_, yt) in ys.items()}
    rows = []
    for unit, kind, cols in gate_units(names, groups):
        r = {'unit': unit, 'kind': kind, 'n_columns': len(cols)}
        for t, (yf, yt) in ys.items():
            r[f'acc_{t}'], r[f'bal_acc_{t}'] = _score(cols, Xf, ys[t][0], Xt, yt)
            r[f'majority_{t}'] = base[t]
        r['flag'] = bool(r['acc_bin'] >= threshold or r['acc_mc'] >= threshold)
        rows.append(r)
    rep = pd.DataFrame(rows).sort_values(['flag', 'acc_mc', 'acc_bin'], ascending=False)
    rep.to_csv(d / 'gate_report.csv', index=False, float_format='%.5f')

    flagged = rep.loc[rep['flag'], 'unit'].tolist()
    h = data_hash(d)
    status_path = d / 'gate_status.json'
    reviewed = {}
    if status_path.exists():
        old = json.loads(status_path.read_text())
        if old.get('data_hash') == h:
            reviewed = {k: v for k, v in old.get('reviewed', {}).items() if k in flagged}
    status = {'data_hash': h, 'threshold': threshold, 'max_depth': MAX_DEPTH, 'n_units': len(rep),
              'flagged': flagged, 'reviewed': reviewed,
              'passed': all(f in reviewed for f in flagged)}
    status_path.write_text(json.dumps(status, indent=1))

    if reference:
        ref = {}
        for t, (yf, yt) in ys.items():
            tree = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=0).fit(Xf, yf)
            lr = LogisticRegression(max_iter=2000).fit(Xf, yf)
            ref[t] = {'majority': base[t],
                      'tree_depth4_all_features': {'acc': accuracy_score(yt, tree.predict(Xt)),
                                                   'bal_acc': balanced_accuracy_score(yt, tree.predict(Xt))},
                      'logreg_all_features': {'acc': accuracy_score(yt, lr.predict(Xt)),
                                              'bal_acc': balanced_accuracy_score(yt, lr.predict(Xt))}}
        (d / 'gate_reference.json').write_text(json.dumps(ref, indent=1))
    log('{}: {} units tested, {} flagged{}'.format(d, len(rep), len(flagged),
                                                  (': ' + ', '.join(flagged)) if flagged else ''))
    return rep, status


def check_gate(d):
    """For the FL runner: raise unless the gate passed for exactly this processed data."""
    d = Path(d)
    p = d / 'gate_status.json'
    if not p.exists():
        raise RuntimeError('{}: no gate_status.json; run leakage_gate.py first'.format(d))
    st = json.loads(p.read_text())
    if st['data_hash'] != data_hash(d):
        raise RuntimeError('{}: processed data changed since the gate ran; rerun leakage_gate.py'.format(d))
    unreviewed = [f for f in st['flagged'] if f not in st.get('reviewed', {})]
    if unreviewed:
        raise RuntimeError('{}: leakage gate flagged features without review: {}'.format(d, unreviewed))
    return st
