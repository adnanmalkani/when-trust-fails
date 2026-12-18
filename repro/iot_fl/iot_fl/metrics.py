"""Evaluation metrics. Macro-F1 and balanced accuracy are the headline metrics.

Target metrics (Phase 3): target_recall = share of the target rows predicted as their own task label; target_to_normal
= share predicted Normal. The target rows are y == target_idx, or `target_mask` when given (Edge-ML: the binary task's
target rows are defined by the multiclass label, and their task label target_idx is 1 = Attack).

Averages run over the classes present in y_true (so the unseen-vector subset, which lacks some classes, is averaged
over the classes it has). Normal-class false-positive rate = share of Normal rows predicted as any other class.
"""
import numpy as np


def evaluate(pred, y, class_names, normal_idx, target_idx=None, target_mask=None):
    pred = np.asarray(pred)
    y = np.asarray(y)
    C = len(class_names)
    cm = np.zeros((C, C), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm)
    present = support > 0
    recall = np.where(present, tp / np.maximum(support, 1), np.nan)
    precision = np.where(predicted > 0, tp / np.maximum(predicted, 1), 0.0)
    f1 = np.where(present & (precision + np.nan_to_num(recall) > 0),
                  2 * precision * np.nan_to_num(recall) / np.maximum(precision + np.nan_to_num(recall), 1e-300), 0.0)
    out = {
        'n_rows': int(len(y)),
        'accuracy': float(tp.sum() / max(len(y), 1)),
        'balanced_accuracy': float(np.nanmean(recall[present])) if present.any() else float('nan'),
        'macro_f1': float(f1[present].mean()) if present.any() else float('nan'),
    }
    is_normal_y, is_normal_p = (y == normal_idx), (pred == normal_idx)
    out['detection_rate'] = float((~is_normal_p[~is_normal_y]).mean()) if (~is_normal_y).any() else float('nan')
    out['normal_fpr'] = float((~is_normal_p[is_normal_y]).mean()) if is_normal_y.any() else float('nan')
    if target_idx is not None:
        t = (y == target_idx) if target_mask is None else np.asarray(target_mask, dtype=bool)
        out['target_recall'] = float((pred[t] == target_idx).mean()) if t.any() else float('nan')
        out['target_to_normal'] = float((pred[t] == normal_idx).mean()) if t.any() else float('nan')
        out['target_rows'] = int(t.sum())
    for k, name in enumerate(class_names):
        out['recall_' + name] = float(recall[k])
    return out
