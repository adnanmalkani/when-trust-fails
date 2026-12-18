"""Preprocess one dataset into ../datasets/processed/<dataset>/<version>/.

    .venv/bin/python -u preprocess_data.py --dataset edge-ml
    .venv/bin/python -u preprocess_data.py --dataset ton-iot

Refuses to write into an existing folder unless --overwrite (which deletes that folder first).
Run leakage_gate.py on the output before any FL run.
"""
import argparse
import shutil
from pathlib import Path

import iot_fl  # noqa: F401  (NNPACK guard)
from iot_fl.preprocess import run
from iot_fl.specs import SPECS

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=sorted(SPECS))
    p.add_argument('--datasets-root', default=str(HERE.parent / 'datasets'))
    p.add_argument('--version', default='v1')
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    out = Path(a.datasets_root) / 'processed' / a.dataset / a.version
    if out.exists():
        if not a.overwrite:
            raise SystemExit('{} exists; pass --overwrite to replace it'.format(out))
        shutil.rmtree(out)
    run(SPECS[a.dataset], a.datasets_root, out, split_seed=a.split_seed)


if __name__ == '__main__':
    main()
