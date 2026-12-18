"""Run the leakage gate on a processed-data folder.

    .venv/bin/python -u leakage_gate.py ../datasets/processed/edge-ml/v1

Writes gate_report.csv, gate_status.json and gate_reference.json into that folder. Exit code 2 if any unit is flagged
and not yet reviewed (recorded under "reviewed" in gate_status.json).
"""
import argparse
import sys

import iot_fl  # noqa: F401  (NNPACK guard)
from iot_fl.gate import run_gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('processed_dir')
    p.add_argument('--no-reference', action='store_true', help='skip the all-feature tree / logistic regression ceiling')
    a = p.parse_args()
    rep, status = run_gate(a.processed_dir, reference=not a.no_reference)
    cols = ['unit', 'kind', 'acc_bin', 'bal_acc_bin', 'acc_mc', 'bal_acc_mc', 'flag']
    print(rep[cols].head(15).to_string(index=False, float_format=lambda x: '%.4f' % x))
    sys.exit(0 if status['passed'] else 2)


if __name__ == '__main__':
    main()
