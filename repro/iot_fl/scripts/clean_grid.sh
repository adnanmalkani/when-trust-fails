#!/bin/bash
# Clean grid, TON_IoT, one seed (IOT_PHASE2_PLAN §11.3): N in {5,10,20} x {IID, alpha_dir 0.1, 0.5, 1.0} x
# {fedavg-sgd, fltrust, fedavg-local, rffl}, no attack. Hyperparameters from the seed-0 tuning (NOTES 2026-12-03):
#   FROZEN (NOTES 2026-12-03, final tuning): FedSGD lr 0.1, T 4250, eval every 25.
#   Local: lr 0.5, E 1, T 60, Gamma 3.0675, eval every round. RFFL alpha_rep 0.95.
# Usage (from iot_fl): scripts/clean_grid.sh <seed>. Skips any run whose summary.json exists; never overwrites.
set -uo pipefail
seed=${1:?seed}
out=IOT_results
fails=0
for N in 5 10 20; do
  for part in iid 0.1 0.5 1.0; do
    if [ "$part" = iid ]; then P="--partition iid"; tagp=iid; else P="--partition dirichlet --alpha-dir $part"; tagp=dir$part; fi
    for alg in fedavg-sgd fltrust fedavg-local rffl; do
      case $alg in
        fedavg-sgd|fltrust) H="--lr 0.1 --rounds 4250 --eval-every 25" ;;
        fedavg-local|rffl)  H="--lr 0.5 --E 1 --rounds 60 --clip 3.0675 --eval-every 1" ;;
      esac
      echo "=== $(date +%H:%M:%S) N=$N $tagp $alg seed $seed"
      PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -u run_fl.py --dataset ton-iot --algorithm $alg --N $N $P $H \
        --seed $seed --out $out || { echo "FAILED or exists: N=$N $tagp $alg"; fails=$((fails+1)); }
    done
  done
done
echo "done; failures/skips: $fails"
