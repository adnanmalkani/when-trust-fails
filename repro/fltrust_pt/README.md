# fltrust_pt

PyTorch port of the FLTrust demo (`../fltrust/`, MXNet), for reproducing FLTrust (NDSS 2021) on Fashion-MNIST.

## Setup
```
uv venv --python python3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
Data is downloaded once to the shared `../datasets/` (outside every git repo).

## Run
```
.venv/bin/python -u run_fltrust.py --seed 1                               # FLTrust, no attack, demo defaults
.venv/bin/python -u run_fltrust.py --seed 1 --byz_type trim_attack
.venv/bin/python -u run_fltrust.py --seed 1 --aggregation fedavg
```
`--seed` is required (≥ 0). Defaults reproduce the demo. These flags select the paper's version of each mismatch:
`--root-sampling uniform`, `--server-batch 32`, `--attacker-sees-server 0`.

Results go to `FLTRUST_results/fmnist/<aggregation>/<attack>/<setting>/seed<k>/`. Each run folder contains:
- `test.csv`: test error every `--eval-every` iterations (default 50).
- Per-round, per-client CSVs: `cos`, `ts`, `weight`, `included`, `norm` (the last column of `norm.csv` is the server update norm).
  FedAvg writes only `weight`, `included` and `norm`.
- `root_loss.csv`: mean cross-entropy on the full root set at each round's pre-update model (diagnostic; also for FedAvg).
- `clients.csv`, `settings.json`.
- `summary.json` with the final and best test error. It is written last, so a run folder without it is incomplete.

Existing run folders are never overwritten unless you pass `--overwrite`.

## Step B: batched clients on the GPU
```
.venv/bin/python -u run_fltrust.py --seed 1 --impl vmap --device mps
```
- `--impl vmap` computes all 100 client gradients in one `torch.func.vmap(grad(...))` call. Each row is the same
  summed-loss gradient as `--impl loop` (Step A, the default).
- Minibatch draws, init and attack noise come from the same CPU-side seeded streams, so a seed means the same run on
  any device. Results are equal up to float rounding, not bit-identical.
- `--vmap-chunk K` bounds memory by processing K clients at a time.
- The run folder name does not include `--impl`/`--device`; both are recorded in `settings.json`.

Equivalence check (Step A loop/CPU vs Step B vmap/MPS, plus a vmap/CPU control; about 5 min):
```
.venv/bin/python check_equivalence.py --seed 1 --niter 50 --eval-every 10
```
It writes to `FLTRUST_results/_equiv/`. `compare_runs.py RUN_A RUN_B` compares any two run folders.

## Seeds → verdict
```
.venv/bin/python summarize.py FLTRUST_results/fmnist/fltrust/no/<setting> --target 0.11
```
This reports the mean and std (ddof = 1) of the final and best test error. A cell counts as reproduced if the mean is within ±0.02 of the target,
or ≥ 0.85 for collapse cells.

## Gradient correctness (NNPACK)
NNPACK is disabled when `fltrust_pt` is imported: on this Mac its CPU convolution backward gave conv-bias gradients
30–60% off. Every run starts with a float32-vs-float64 gradient self-check on its actual
client and server gradient paths and aborts if they disagree. The limits are 1e-4 relative L2 for the whole gradient
and 1e-3 per tensor. The result and `nnpack_enabled` are recorded in `settings.json`.
`tests/test_gradients_f64.py` checks the same on real FashionMNIST batches. It must fail with
`FLTRUST_PT_ALLOW_NNPACK=1` and pass without it; that variable is for this test only, never for real runs.

## Tests
```
.venv/bin/python -m unittest discover -s tests -v
```
