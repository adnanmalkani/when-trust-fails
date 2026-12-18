"""Block 3: Edge-IIoTset centralized upper-bound & contradictory-duplicate consolidation audit.

Evaluates 5 centralized model families on the leakage-controlled v1 feature set (binary & multiclass):
  1. Logistic Regression
  2. Tuned Decision Tree (hyperparameters tuned strictly on train -> val, refitted on train+val)
  3. Random Forest
  4. HistGradientBoosting
  5. MLP matching the FL architecture (`iot_fl.model.make_mlp`)

Runs all 5 models under three training-data regimes (NEVER modifying test inputs or test ground-truth labels):
  - `original`: full train+val untouched
  - `drop_conflicts`: remove all train+val records whose feature vector appears with > 1 distinct label in train+val
  - `majority_consolidate`: relabel contradictory duplicate vectors in train+val to their training-set majority label

Saves versioned CSV tables and a formatted summary report to `--out-dir`
(default: ../../logs/block3_edge_centralized).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import iot_fl  # noqa: F401
from iot_fl import data_fl, provenance
from iot_fl.model import make_mlp
from iot_fl.rng import torch_generator


def row_group_ids(X):
    """Assign an integer group ID to every distinct float32 feature vector in X (exact byte equality)."""
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    raw = X_c.view(np.uint8).reshape(len(X_c), -1)
    # Void view for fast np.unique across rows
    row_view = raw.view(np.dtype((np.void, raw.shape[1]))).ravel()
    _, inv = np.unique(row_view, return_inverse=True)
    return inv.astype(np.int64)


def analyze_conflicts(X, y):
    """Exact counts and shares of contradictory duplicate feature vectors and affected records."""
    gid = row_group_ids(X)
    y = np.asarray(y, dtype=np.int64)
    n_rows = len(y)
    n_vec = int(gid.max()) + 1 if n_rows else 0
    order = np.argsort(gid, kind='mergesort')
    g_s = gid[order]
    y_s = y[order]
    starts = np.flatnonzero(np.concatenate(([True], g_s[1:] != g_s[:-1])))
    ends = np.concatenate((starts[1:], [n_rows]))
    conflict_vec_mask = np.zeros(n_vec, dtype=bool)
    majority_label = np.zeros(n_vec, dtype=np.int64)
    n_ties = 0
    for s, e in zip(starts, ends):
        g = int(g_s[s])
        ys = y_s[s:e]
        vals, cnts = np.unique(ys, return_counts=True)
        if len(vals) > 1:
            conflict_vec_mask[g] = True
            m = cnts.max()
            winners = vals[cnts == m]
            if len(winners) > 1:
                n_ties += 1
            majority_label[g] = int(winners[0])   # deterministic tie-break: smallest class index
        else:
            majority_label[g] = int(vals[0])
    conflict_row_mask = conflict_vec_mask[gid]
    n_conf_vec = int(conflict_vec_mask.sum())
    n_conf_rows = int(conflict_row_mask.sum())
    # Accuracy-optimal empirically observed upper bound under the leakage-controlled feature representation on (X, y)
    acc_opt_pred = majority_label[gid]
    return {
        'gid': gid,
        'conflict_vec_mask': conflict_vec_mask,
        'conflict_row_mask': conflict_row_mask,
        'majority_label': majority_label,
        'n_rows': n_rows,
        'n_vectors': n_vec,
        'n_conflict_vectors': n_conf_vec,
        'conflict_vector_share': float(n_conf_vec / n_vec) if n_vec else 0.0,
        'n_conflict_rows': n_conf_rows,
        'conflict_row_share': float(n_conf_rows / n_rows) if n_rows else 0.0,
        'n_majority_ties': int(n_ties),
        'empirical_upper_acc_opt_accuracy': float((acc_opt_pred == y).mean()) if n_rows else float('nan'),
        'empirical_upper_acc_opt_ba': float(balanced_accuracy_score(y, acc_opt_pred)) if n_rows else float('nan'),
        'empirical_upper_acc_opt_macro_f1': float(f1_score(y, acc_opt_pred, average='macro', zero_division=0)) if n_rows else float('nan'),
    }


def ba_optimal_lookup_ceiling(X, y, n_classes):
    """Empirical balanced-accuracy-optimal lookup upper bound on (X, y): predict argmax_c P(y=c|x) / P(y=c)."""
    gid = row_group_ids(X)
    y = np.asarray(y, dtype=np.int64)
    priors = np.bincount(y, minlength=n_classes).astype(np.float64)
    priors = np.where(priors > 0, priors / len(y), 1.0)
    n_vec = int(gid.max()) + 1
    counts = np.zeros((n_vec, n_classes), dtype=np.float64)
    np.add.at(counts, (gid, y), 1.0)
    scores = counts / priors[None, :]
    pred = np.argmax(scores, axis=1)[gid]
    return {
        'empirical_upper_ba_opt_ba': float(balanced_accuracy_score(y, pred)),
        'empirical_upper_ba_opt_accuracy': float(accuracy_score(y, pred)),
        'empirical_upper_ba_opt_macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
    }


def apply_regime(X_tv, y_tv, regime):
    """Apply conflict-handling regime STRICTLY on training (train+val) data. Never touches test data.

    Returns (X_out, y_out, regime_info).
    """
    info = analyze_conflicts(X_tv, y_tv)
    if regime == 'original':
        return X_tv.copy(), y_tv.copy(), {
            'regime': regime, 'train_rows_before': len(y_tv), 'train_rows_after': len(y_tv),
            'removed_rows': 0, 'relabeled_rows': 0,
            'conflict_vectors_before': info['n_conflict_vectors'],
            'conflict_rows_before': info['n_conflict_rows'],
            'conflict_vectors_after': info['n_conflict_vectors'],
            'conflict_rows_after': info['n_conflict_rows'],
            'majority_ties': 0,
        }
    elif regime == 'drop_conflicts':
        keep = ~info['conflict_row_mask']
        X_new, y_new = X_tv[keep].copy(), y_tv[keep].copy()
        post = analyze_conflicts(X_new, y_new)
        assert post['n_conflict_vectors'] == 0 and post['n_conflict_rows'] == 0
        return X_new, y_new, {
            'regime': regime, 'train_rows_before': len(y_tv), 'train_rows_after': len(y_new),
            'removed_rows': int((~keep).sum()), 'relabeled_rows': 0,
            'conflict_vectors_before': info['n_conflict_vectors'],
            'conflict_rows_before': info['n_conflict_rows'],
            'conflict_vectors_after': post['n_conflict_vectors'],
            'conflict_rows_after': post['n_conflict_rows'],
            'majority_ties': 0,
        }
    elif regime == 'majority_consolidate':
        y_new = info['majority_label'][info['gid']].copy()
        relabeled = int((y_new != y_tv).sum())
        post = analyze_conflicts(X_tv, y_new)
        assert post['n_conflict_vectors'] == 0 and post['n_conflict_rows'] == 0
        return X_tv.copy(), y_new, {
            'regime': regime, 'train_rows_before': len(y_tv), 'train_rows_after': len(y_new),
            'removed_rows': 0, 'relabeled_rows': relabeled,
            'conflict_vectors_before': info['n_conflict_vectors'],
            'conflict_rows_before': info['n_conflict_rows'],
            'conflict_vectors_after': post['n_conflict_vectors'],
            'conflict_rows_after': post['n_conflict_rows'],
            'majority_ties': info['n_majority_ties'],
        }
    else:
        raise ValueError('unknown regime {!r}'.format(regime))


def eval_predictions(y_true, y_pred, class_names, normal_idx):
    labels = list(range(len(class_names)))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    norm_mask = (y_true == normal_idx)
    norm_fpr = float((y_pred[norm_mask] != normal_idx).mean()) if norm_mask.any() else float('nan')
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        'normal_fpr': norm_fpr,
        'per_class_recall': {class_names[i]: float(rec[i]) for i in range(len(class_names))},
        'support_test': {class_names[i]: int((y_true == i).sum()) for i in range(len(class_names))},
    }


def train_eval_mlp(X_tr, y_tr, X_te, n_classes, epochs=60, lr=0.3, batch_size=256, lr_decay=0.977, seed=0):
    """Centralized MLP with the exact architecture of `iot_fl.model.make_mlp`."""
    torch.manual_seed(seed)
    model = make_mlp(X_tr.shape[1], n_classes, torch_generator(seed))
    Xt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64))
    Xte = torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float32))
    rng = np.random.default_rng(seed)
    n = len(Xt)
    for ep in range(epochs):
        cur_lr = lr * (lr_decay ** ep)
        perm = torch.from_numpy(rng.permutation(n))
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            model.zero_grad()
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p -= cur_lr * p.grad
    model.eval()
    with torch.no_grad():
        preds = torch.cat([model(Xte[i:i + 65536]).argmax(1) for i in range(0, len(Xte), 65536)]).numpy()
    return preds


def tune_decision_tree(X_tr, y_tr, X_val, y_val, regime, smoke=False):
    """Tune DecisionTreeClassifier strictly on train -> val (never touching test)."""
    X_t, y_t, _ = apply_regime(X_tr, y_tr, regime)
    depths = (6, 12) if smoke else (4, 8, 12, 16, 24, None)
    leaves = (1, 10) if smoke else (1, 5, 20)
    best_score, best_cfg = -1.0, (12, 5)
    for d in depths:
        for lf in leaves:
            clf = DecisionTreeClassifier(max_depth=d, min_samples_leaf=lf, random_state=0)
            clf.fit(X_t, y_t)
            pred_v = clf.predict(X_val)
            score = 0.5 * (balanced_accuracy_score(y_val, pred_v) + f1_score(y_val, pred_v, average='macro', zero_division=0))
            if score > best_score:
                best_score = score
                best_cfg = (d, lf)
    return {'max_depth': best_cfg[0], 'min_samples_leaf': best_cfg[1], 'val_score': float(best_score)}


def run_audit(datasets_root, out_dir, version='v1', threads=4, smoke=False):
    t0 = time.time()
    torch.set_num_threads(max(1, threads))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tasks = ('binary', 'multiclass')
    regimes = ('original', 'drop_conflicts', 'majority_consolidate')

    conflict_rows = []
    lookup_rows = []
    model_rows = []
    recall_rows = []
    summary_all = {
        'dataset': 'edge-ml', 'version': version, 'smoke': bool(smoke),
        'provenance': provenance.collect(HERE, 0, torch.device('cpu')),
        'tasks': {},
    }

    for task in tasks:
        data = data_fl.load('edge-ml', version=version, task=task, datasets_root=datasets_root)
        X_tr, y_tr = data.X['train'], data.y['train']
        X_va, y_va = data.X['val'], data.y['val']
        X_te, y_te = data.X['test'], data.y['test']
        y_te_snapshot = y_te.copy()
        X_tv = np.concatenate([X_tr, X_va], axis=0)
        y_tv = np.concatenate([y_tr, y_va], axis=0)
        X_all = np.concatenate([X_tv, X_te], axis=0)
        y_all = np.concatenate([y_tv, y_te], axis=0)

        task_summary = {'class_names': data.class_names, 'n_features': int(X_tr.shape[1]), 'conflicts': {}, 'regimes': {}}
        for sname, Xs, ys in (('train_val', X_tv, y_tv), ('test', X_te, y_te), ('all', X_all, y_all)):
            ci = analyze_conflicts(Xs, ys)
            ba_opt = ba_optimal_lookup_ceiling(Xs, ys, data.n_classes)
            rec_c = {
                'task': task, 'split': sname,
                'n_rows': ci['n_rows'], 'n_vectors': ci['n_vectors'],
                'n_conflict_vectors': ci['n_conflict_vectors'],
                'conflict_vector_share': ci['conflict_vector_share'],
                'n_conflict_rows': ci['n_conflict_rows'],
                'conflict_row_share': ci['conflict_row_share'],
                'n_majority_ties': ci['n_majority_ties'],
            }
            conflict_rows.append(rec_c)
            rec_l = {
                'task': task, 'split': sname,
                'empirical_upper_acc_opt_accuracy': ci['empirical_upper_acc_opt_accuracy'],
                'empirical_upper_acc_opt_ba': ci['empirical_upper_acc_opt_ba'],
                'empirical_upper_acc_opt_macro_f1': ci['empirical_upper_acc_opt_macro_f1'],
                **ba_opt,
            }
            lookup_rows.append(rec_l)
            task_summary['conflicts'][sname] = {**rec_c, **rec_l}

        for regime in regimes:
            X_fit, y_fit, rinfo = apply_regime(X_tv, y_tv, regime)
            dt_cfg = tune_decision_tree(X_tr, y_tr, X_va, y_va, regime, smoke=smoke)
            models = [
                ('LogisticRegression', lambda: LogisticRegression(
                    max_iter=200 if smoke else 1000, random_state=0), {'max_iter': 200 if smoke else 1000}),
                ('DecisionTree_tuned', lambda cfg=dt_cfg: DecisionTreeClassifier(
                    max_depth=cfg['max_depth'], min_samples_leaf=cfg['min_samples_leaf'], random_state=0), dt_cfg),
                ('RandomForest', lambda: RandomForestClassifier(
                    n_estimators=20 if smoke else 200, max_depth=24, min_samples_leaf=2,
                    n_jobs=threads, random_state=0),
                 {'n_estimators': 20 if smoke else 200, 'max_depth': 24, 'min_samples_leaf': 2}),
                ('HistGradientBoosting', lambda: HistGradientBoostingClassifier(
                    max_iter=30 if smoke else 200, random_state=0),
                 {'max_iter': 30 if smoke else 200}),
                ('MLP_FL_arch', None, {'hidden': [128, 64], 'epochs': 5 if smoke else 60, 'lr': 0.3,
                                       'batch_size': 256, 'lr_decay': 0.977}),
            ]
            reg_res = {'info': rinfo, 'models': {}}
            for mname, factory, mparams in models:
                tm0 = time.time()
                if mname == 'MLP_FL_arch':
                    pred = train_eval_mlp(X_fit, y_fit, X_te, data.n_classes,
                                          epochs=mparams['epochs'], lr=mparams['lr'],
                                          batch_size=mparams['batch_size'], lr_decay=mparams['lr_decay'], seed=0)
                else:
                    clf = factory()
                    clf.fit(X_fit, y_fit)
                    pred = clf.predict(X_te)
                # Guard: test ground truth is never altered
                assert np.array_equal(y_te, y_te_snapshot)
                ev = eval_predictions(y_te, pred, data.class_names, data.normal_idx)
                wall = time.time() - tm0
                reg_res['models'][mname] = {**ev, 'params': mparams, 'wall_s': wall}
                model_rows.append({
                    'task': task, 'regime': regime, 'model': mname,
                    'train_rows_before': rinfo['train_rows_before'],
                    'train_rows_after': rinfo['train_rows_after'],
                    'removed_rows': rinfo['removed_rows'],
                    'relabeled_rows': rinfo['relabeled_rows'],
                    'n_train_classes': int(len(np.unique(y_fit))),
                    'missing_train_classes': ';'.join(
                        data.class_names[i] for i in range(data.n_classes) if i not in set(y_fit.tolist())),
                    'accuracy': ev['accuracy'],
                    'balanced_accuracy': ev['balanced_accuracy'],
                    'macro_f1': ev['macro_f1'],
                    'normal_fpr': ev['normal_fpr'],
                    'params_json': json.dumps(mparams),
                    'wall_s': round(wall, 2),
                })
                for cname in data.class_names:
                    recall_rows.append({
                        'task': task, 'regime': regime, 'model': mname,
                        'class_name': cname,
                        'support_test': ev['support_test'][cname],
                        'recall': ev['per_class_recall'][cname],
                    })
                print(f'[{task:10s} | {regime:20s} | {mname:20s}] '
                      f'BA={ev["balanced_accuracy"]:.4f} F1={ev["macro_f1"]:.4f} Acc={ev["accuracy"]:.4f} ({wall:.1f}s)',
                      flush=True)
            task_summary['regimes'][regime] = reg_res
        summary_all['tasks'][task] = task_summary

    summary_all['wall_s'] = time.time() - t0

    def write_csv(path, rows):
        if not rows:
            return
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(out / 'conflict_counts.csv', conflict_rows)
    write_csv(out / 'lookup_bounds.csv', lookup_rows)
    write_csv(out / 'model_metrics.csv', model_rows)
    write_csv(out / 'per_class_recall.csv', recall_rows)
    (out / 'summary.json').write_text(json.dumps(summary_all, indent=2))

    # Build human-readable summary report
    lines = ['=== Block 3: Edge-IIoTset Centralized Upper-Bound & Duplicate-Consolidation Audit (v1) ===', '']
    lines.append('1. Contradictory Duplicate Feature-Vector Counts & Empirically Observed Upper Bounds '
                 '(Leakage-Controlled Feature Representation):')
    lines.append(f'{"task":<11} {"split":<10} {"rows":>7} {"vecs":>6} {"conf_v":>7} {"conf_v%":>8} '
                 f'{"conf_r":>7} {"conf_r%":>8} {"AccOpt_Acc":>10} {"AccOpt_BA":>9} {"BAOpt_BA":>9}')
    for c, l in zip(conflict_rows, lookup_rows):
        lines.append(f'{c["task"]:<11} {c["split"]:<10} {c["n_rows"]:>7d} {c["n_vectors"]:>6d} '
                     f'{c["n_conflict_vectors"]:>7d} {100*c["conflict_vector_share"]:>7.2f}% '
                     f'{c["n_conflict_rows"]:>7d} {100*c["conflict_row_share"]:>7.2f}% '
                     f'{l["empirical_upper_acc_opt_accuracy"]:>10.4f} {l["empirical_upper_acc_opt_ba"]:>9.4f} '
                     f'{l["empirical_upper_ba_opt_ba"]:>9.4f}')
    lines.append('')
    for task in tasks:
        lines.append(f'2. Centralized Models on Untouched Test Split — {task.upper()}:')
        lines.append(f'{"regime":<21} {"model":<21} {"tr_rows":>7} {"rem/rel":>8} {"Acc":>7} {"BA":>7} {"MacF1":>7} {"NFPR":>7}')
        for r in [x for x in model_rows if x['task'] == task]:
            chg = r['removed_rows'] if r['regime'] == 'drop_conflicts' else r['relabeled_rows']
            miss = f' [missing: {r["missing_train_classes"]}]' if r.get('missing_train_classes') else ''
            lines.append(f'{r["regime"]:<21} {r["model"]:<21} {r["train_rows_after"]:>7d} {chg:>8d} '
                         f'{r["accuracy"]:>7.4f} {r["balanced_accuracy"]:>7.4f} {r["macro_f1"]:>7.4f} {r["normal_fpr"]:>7.4f}{miss}')
        lines.append('')
        # Per-class recall for the best model (highest macro-F1 on original) across all 3 regimes
        orig_rows = [x for x in model_rows if x['task'] == task and x['regime'] == 'original']
        best_m = max(orig_rows, key=lambda x: x['macro_f1'])['model']
        lines.append(f'   Per-class recall ({task}, best original model = {best_m} vs MLP_FL_arch):')
        cnames = summary_all['tasks'][task]['class_names']
        lines.append(f'   {"class":<24} {"supp":>5} {"orig_best":>9} {"drop_best":>9} {"cons_best":>9} '
                     f'{"orig_MLP":>9} {"drop_MLP":>9} {"cons_MLP":>9}')
        rec_idx = {(x['regime'], x['model'], x['class_name']): x['recall']
                   for x in recall_rows if x['task'] == task}
        supp_idx = {x['class_name']: x['support_test']
                    for x in recall_rows if x['task'] == task and x['regime'] == 'original' and x['model'] == best_m}
        for cname in cnames:
            lines.append(f'   {cname:<24} {supp_idx[cname]:>5d} '
                         f'{rec_idx[("original", best_m, cname)]:>9.4f} '
                         f'{rec_idx[("drop_conflicts", best_m, cname)]:>9.4f} '
                         f'{rec_idx[("majority_consolidate", best_m, cname)]:>9.4f} '
                         f'{rec_idx[("original", "MLP_FL_arch", cname)]:>9.4f} '
                         f'{rec_idx[("drop_conflicts", "MLP_FL_arch", cname)]:>9.4f} '
                         f'{rec_idx[("majority_consolidate", "MLP_FL_arch", cname)]:>9.4f}')
        lines.append('')
    lines.append(f'Elapsed: {summary_all["wall_s"]:.1f}s | Outputs: {out}')
    report = '\n'.join(lines) + '\n'
    (out / 'report.txt').write_text(report)
    print('\n' + report)
    return summary_all


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--datasets-root', default=str(HERE.parent / 'datasets'))
    p.add_argument('--out-dir', default=str(HERE.parent.parent / 'logs' / 'block3_edge_centralized'))
    p.add_argument('--version', default='v1')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--smoke', action='store_true', help='fast reduced-iteration smoke test')
    a = p.parse_args(argv)
    run_audit(a.datasets_root, a.out_dir, version=a.version, threads=a.threads, smoke=a.smoke)


if __name__ == '__main__':
    main()
