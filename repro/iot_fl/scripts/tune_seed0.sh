#!/bin/bash
# Seed-0 tuning on validation.
# Usage: scripts/tune_seed0.sh <dataset> <fedsgd|local>   (run from the iot_fl folder). Never overwrites.
set -euo pipefail
ds=$1; part=$2
out=IOT_results/tuning
common="--dataset $ds --N 10 --partition iid --seed 0 --out $out"
if [ "$part" = fedsgd ]; then
  for lr in 0.01 0.03 0.1 0.3 1.0; do
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u run_fl.py $common --algorithm fedavg-sgd --lr $lr --rounds 2000 --eval-every 25
  done
elif [ "$part" = local ]; then
  for E in 1 3; do for lr in 0.01 0.03 0.1 0.3; do
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u run_fl.py $common --algorithm fedavg-local --lr $lr --E $E --rounds 100 --clip none --eval-every 1
  done; done
elif [ "$part" = fedsgd5000 ]; then   # post-hoc extension (NOTES 2026-12-03): T 5000; Edge-ML also lr 3.0
  lrs="0.01 0.03 0.1 0.3 1.0"; [ "$ds" = edge-ml ] && lrs="$lrs 3.0"
  for lr in $lrs; do
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u run_fl.py $common --algorithm fedavg-sgd --lr $lr --rounds 5000 --eval-every 25
  done
elif [ "$part" = local-extend ]; then  # post-hoc extension (NOTES 2026-12-03): lr 0.5, 1.0
  for E in 1 3; do for lr in 0.5 1.0; do
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u run_fl.py $common --algorithm fedavg-local --lr $lr --E $E --rounds 100 --clip none --eval-every 1
  done; done
else
  echo "part must be fedsgd, local, fedsgd5000 or local-extend" >&2; exit 2
fi
