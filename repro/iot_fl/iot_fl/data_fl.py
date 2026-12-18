"""Load frozen processed data for an FL run (IOT_PHASE2_PLAN §1). Refuses data the leakage gate has not passed."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gate import check_gate

DEFAULT_TASK = {'ton-iot': 'multiclass', 'edge-ml': 'binary', 'edge-dnn': 'binary'}  # Edge binary: decided 2026-12-03


@dataclass
class FLData:
    dataset: str
    version: str
    task: str
    folder: str
    data_hash: str
    gate: dict
    class_names: list          # of the training label
    mc_class_names: list       # multiclass names (partition label)
    normal_idx: int
    X: dict                    # split -> float32 array
    y: dict                    # split -> training label (int64)
    y_mc: dict                 # split -> multiclass label (int64)
    unseen_test: np.ndarray    # bool mask over the test split

    @property
    def n_classes(self):
        return len(self.class_names)


def unseen_mask(X_ref, X_test):
    """True for test rows not byte-identical to any reference row."""
    ref = {bytes(r) for r in np.ascontiguousarray(X_ref).view(np.uint8).reshape(len(X_ref), -1)}
    return np.array([bytes(r) not in ref for r in np.ascontiguousarray(X_test).view(np.uint8).reshape(len(X_test), -1)])


def load(dataset, version='v1', task=None, datasets_root=None):
    root = Path(datasets_root) if datasets_root else Path(__file__).resolve().parents[2] / 'datasets'
    d = root / 'processed' / dataset / version
    gate = check_gate(d)
    task = task or DEFAULT_TASK[dataset]
    mc_names = json.loads((d / 'class_names.json').read_text())
    normal_mc = [i for i, n in enumerate(mc_names) if n.lower() == 'normal']
    if len(normal_mc) != 1:
        raise ValueError('{}: expected exactly one Normal class, got {}'.format(d, mc_names))
    X, y, y_mc = {}, {}, {}
    for s in ('train', 'val', 'test'):
        X[s] = np.load(d / f'X_{s}.npy')
        y_mc[s] = np.load(d / f'y_mc_{s}.npy')
        y[s] = y_mc[s] if task == 'multiclass' else np.load(d / f'y_bin_{s}.npy')
    if task == 'multiclass':
        names, normal_idx = mc_names, normal_mc[0]
    elif task == 'binary':
        names, normal_idx = ['Normal', 'Attack'], 0
        for s in X:
            if not np.array_equal(y[s], (y_mc[s] != normal_mc[0]).astype(y[s].dtype)):
                raise ValueError('{}: binary label inconsistent with the multiclass label in {}'.format(d, s))
    else:
        raise ValueError('task must be multiclass or binary')
    unseen = unseen_mask(np.concatenate([X['train'], X['val']]), X['test'])
    return FLData(dataset, version, task, str(d), gate['data_hash'], gate, names, mc_names, normal_idx, X, y, y_mc, unseen)
