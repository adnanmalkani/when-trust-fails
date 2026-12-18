"""Read-only evidence for choosing the lf-target class.

Per attack class X of the dataset's multiclass label:
- samples: train / test / unseen-test rows;
- spread: number of clients holding >= 32 rows of X, with the real root carve-out and partition code
  (N in {5, 10, 20} x {IID, alpha_dir 0.1, 0.5, 1.0} x seeds 1-5): min / median over seeds;
- single-feature separability vs Normal: best depth-4 tree on one feature (fit train + val rows of {X, Normal},
  scored on test rows of {X, Normal}), balanced accuracy, and that feature;
- overlap with Normal: share of X rows (all splits) whose model-input vector also occurs with label Normal;
- clean recall of X in the seed-1 clean grid (TON_IoT only; mean over the 12 fedavg-local cells).

    .venv/bin/python scripts/target_class_analysis.py ton-iot
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl import data_fl                     # noqa: E402
from iot_fl.partition import make_partition    # noqa: E402
from iot_fl.root import carve_root             # noqa: E402

MIN_ROWS = 32


def spread(data, cls):
    out = {}
    for N in (5, 10, 20):
        for part, alpha in (('iid', None), ('dir1', 1.0), ('dir0.5', 0.5), ('dir0.1', 0.1)):
            counts = []
            for seed in range(1, 6):
                _, pool = carve_root(data.y['train'], data.n_classes, seed, size=100)
                parts, _ = make_partition('iid' if alpha is None else 'dirichlet', data.y_mc['train'][pool], N, seed,
                                          alpha, 64)
                counts.append(sum(int((data.y_mc['train'][pool][p] == cls).sum() >= MIN_ROWS) for p in parts))
            out['N{}_{}'.format(N, part)] = (min(counts), float(np.median(counts)), N)
    return out


def separability(data, cls, normal, names):
    fit = np.concatenate([data.X['train'], data.X['val']])
    yfit = np.concatenate([data.y_mc['train'], data.y_mc['val']])
    m_fit = (yfit == cls) | (yfit == normal)
    m_te = (data.y_mc['test'] == cls) | (data.y_mc['test'] == normal)
    Xf, yf = fit[m_fit], (yfit[m_fit] == cls).astype(int)
    Xt, yt = data.X['test'][m_te], (data.y_mc['test'][m_te] == cls).astype(int)
    best, feat = 0.0, None
    for j in range(Xf.shape[1]):
        t = DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xf[:, [j]], yf)
        b = balanced_accuracy_score(yt, t.predict(Xt[:, [j]]))
        if b > best:
            best, feat = b, names[j]
    return best, feat


def overlap_with_normal(data, cls, normal):
    X = np.concatenate([data.X[s] for s in ('train', 'val', 'test')])
    y = np.concatenate([data.y_mc[s] for s in ('train', 'val', 'test')])
    keys = [bytes(r) for r in np.ascontiguousarray(X).view(np.uint8).reshape(len(X), -1)]
    normal_keys = {k for k, l in zip(keys, y) if l == normal}
    rows = [k for k, l in zip(keys, y) if l == cls]
    return float(np.mean([k in normal_keys for k in rows]))


def clean_recall(ds, name):
    if ds != 'ton-iot':
        return None
    vals = []
    for f in (HERE / 'IOT_results' / ds / 'v1' / 'multiclass' / 'fedavg-local' / 'none').glob(
            '*/lr0.5_b32_E1_T60_clip3.0675/seed1/summary.json'):
        vals.append(json.loads(f.read_text())['final']['test']['recall_' + name])
    return (float(np.mean(vals)), float(np.min(vals)), len(vals)) if vals else None


def main(ds):
    data = data_fl.load(ds, task='multiclass')
    names = json.loads((Path(data.folder) / 'feature_names.json').read_text())
    normal = data.mc_class_names.index([n for n in data.mc_class_names if n.lower() == 'normal'][0])
    rows = []
    for cls, cname in enumerate(data.mc_class_names):
        if cls == normal:
            continue
        sp = spread(data, cls)
        sep, feat = separability(data, cls, normal, names)
        rows.append({
            'class': cname,
            'train': int((data.y_mc['train'] == cls).sum()), 'test': int((data.y_mc['test'] == cls).sum()),
            'unseen_test': int(((data.y_mc['test'] == cls) & data.unseen_test).sum()),
            'eligible_N10_dir0.5_min': sp['N10_dir0.5'][0], 'eligible_N10_dir0.1_min': sp['N10_dir0.1'][0],
            'eligible_N5_dir0.1_min': sp['N5_dir0.1'][0], 'eligible_N20_dir0.1_min': sp['N20_dir0.1'][0],
            'eligible_min_any_cell': min(v[0] for v in sp.values()),
            'sep_bal_acc_best_feature': round(sep, 4), 'sep_feature': feat,
            'overlap_with_normal': round(overlap_with_normal(data, cls, normal), 4),
            'clean_recall_fedavg_local': clean_recall(ds, cname),
        })
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    main(sys.argv[1])
