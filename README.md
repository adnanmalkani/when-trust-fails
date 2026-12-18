# When Trust Fails: A Mechanistic Study of Trust-Aware Federated Learning for IoT Intrusion Detection

Code, unit tests, preprocessing and leakage-control gates, analysis scripts, and summary logs for the IEEE Transactions on Information Forensics and Security (TIFS) submission:

> **When Trust Fails: A Mechanistic Study of Trust-Aware Federated Learning for IoT Intrusion Detection**
> Adnan Malkani and Arnab Kumar Biswas

## Repository Structure

```text
.
├── repro/iot_fl/           # Core IoT FL runner, aggregators, attacks, defenses, preprocessing, tests, and table/figure scripts
│   ├── iot_fl/             # RFFL, RFFL-Shared, FLTrust/FLTrust-Loc, FedAvg, UA+AC, Median, Trim-Mean, Multi-Krum, attacks, partitions
│   ├── scripts/            # Analysis scripts, centralized Edge-IIoTset audit, and LaTeX table / PDF figure generators
│   ├── tests/              # Automated unit tests (175+ tests covering aggregators, attacks, clipping, caps, partitions, leakage)
│   ├── preprocess_data.py  # Leakage-controlled preprocessing for TON-IoT and Edge-IIoTset
│   ├── leakage_gate.py     # Automated leakage verification gate run before any FL training
│   ├── run_fl.py           # Single-run deterministic FL entry point with float64 gradient verification
│   └── run_grid.py         # Multi-lane grid executor with non-overwrite protection
├── repro/fltrust_pt/       # Clean-room PyTorch FLTrust implementation for the FashionMNIST root-bias precursor
├── patches/rffl/           # Minimal indexing, round-0 weighting, and active-set patch against upstream RFFL (commit 1bd73d7)
├── docs/                   # Verification record for AGR-agnostic Min-Max and predeclared attacker-excluded control plan
├── logs/                   # Frozen summary CSVs and JSON audits used to regenerate manuscript tables and figures
├── requirements.txt        # Pinned Python 3.10.15 dependencies
└── LICENSE                 # MIT License with third-party attribution notes
```

## Environment Setup

Verified on Python 3.10.15 (CPU, macOS arm64; deterministic seeding across PyTorch, NumPy, and Python `random`).

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Float64 Gradient Self-Check and NNPACK Guard

On PyTorch 2.14.1 CPU builds, NNPACK convolution backward passes can silently produce incorrect float32 gradients. Every entry point (`repro/iot_fl/run_fl.py`, `repro/fltrust_pt/run_fltrust.py`, and `patches/rffl/rffl_1bd73d7_fixes.patch`) disables NNPACK (`torch.backends.nnpack.set_flags(False)`) and runs a deterministic float32-vs-float64 gradient self-check before training starts, aborting if total relative L2 error exceeds `1e-4` or worst-tensor relative L2 error exceeds `1e-3`.

## Third-Party Datasets (Not Redistributed)

Raw third-party datasets are not redistributed in this repository. Obtain them from their official public releases:

1. **TON-IoT Network Dataset** (Alsaedi et al., IEEE Access 2020; Moustafa, IEEE Access 2021):
   `https://research.unsw.edu.au/projects/toniot-datasets` (`train_test_network.csv`)
2. **Edge-IIoTset** (Ferrag et al., IEEE Access 2022):
   `https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications` (`DNN-EdgeIIoT-dataset.csv`)
3. **FashionMNIST** (Xiao et al., 2017) and **MNIST**:
   Downloaded automatically via `torchvision.datasets` when running `repro/fltrust_pt/`.

After placing the raw CSV files under `repro/datasets/raw/`, run preprocessing and the leakage gate:

```bash
python repro/iot_fl/preprocess_data.py --dataset ton-iot --raw repro/datasets/raw/train_test_network.csv --out repro/datasets/processed
python repro/iot_fl/leakage_gate.py --dataset ton-iot --version v1 --root repro/datasets/processed

python repro/iot_fl/preprocess_data.py --dataset edge-ml --raw repro/datasets/raw/DNN-EdgeIIoT-dataset.csv --out repro/datasets/processed
python repro/iot_fl/leakage_gate.py --dataset edge-ml --version v1 --root repro/datasets/processed
```

## Running Unit Tests

```bash
python -m unittest discover -s repro/iot_fl/tests -v
python -m unittest discover -s repro/fltrust_pt/tests -v
python -m unittest discover -s patches/rffl -v
```

## Reproducing Manuscript Tables and Figures

### Random Seeds and Protocol Discipline

- **Reporting seeds:** `1, 2, 3, 4, 5` across all evaluated grids.
- **Tuning seed:** `0` only (used strictly to set static clipping bound `Gamma = 3.0675` on TON-IoT and CPB blend weight `alpha_blend = 0.25`; excluded from all reporting counts).
- **Bootstrap CIs:** Two-stage cluster-aware hierarchical bootstrap (`10,000` replicates, seed `42`).

### Regenerating All Main Tables (Tables II to VIII) and Supplementary Tables (Tables S1 to S18)

All main-text tables (`tab1_experimental_setup.tex` through `tab7_clean_dropout_summary.tex`) and supplementary tables (`tabS1` through `tabS12`) can be regenerated directly from the summary CSVs in `logs/` (plus the seed-0 tuning run logs included in the Zenodo reproducibility archive for Table S18):

```bash
python repro/iot_fl/scripts/build_tifs_tables.py out/tables
python repro/iot_fl/scripts/build_supplement_tables.py out/tables
```

### Regenerating All Main Figures (Figures 1 to 6)

Figures 1 to 6 can be regenerated directly from `logs/` plus the per-run trajectory logs bundled in the Zenodo reproducibility archive (`repro/iot_fl/IOT_results/`):

```bash
python repro/iot_fl/scripts/build_tifs_figures.py out/figures
```

### Running Full Experiments From Scratch

Use `repro/iot_fl/run_grid.py --list-grids` to inspect all registered grids (`tier1-ton`, `tier2-ton`, `tier3-edge`, `tier4-ton`, `task1-cf-mr`, `task2-ton-n10`, `task3-fltrust-ton`, `task4-edge-fltrust`, `block1-defenses-scale`, `block2-rffl-aggonly`, `block4-ton-srcip`, `block5-fltrust-scale-multi`, `block6-robust-baselines`, `block6-gapfill-misspec`, `block7a-wcap-unif`, `block7b-adaptive`, `block8-minmax`, `block9-clean-dropout`), and execute any grid with non-overwrite protection:

```bash
python repro/iot_fl/run_grid.py --grid block8-minmax --seeds 1 2 3 4 5 --lanes 4 --threads 2
```

For the centralized Edge-IIoTset duplicate and upper-bound audit:

```bash
python repro/iot_fl/scripts/block3_edge_centralized.py
```

For the FashionMNIST root-bias precursor:

```bash
python repro/fltrust_pt/run_fltrust.py --help
python repro/fltrust_pt/scripts/root_bias_analysis.py
```

## License and Attribution

Released under the MIT License (see `LICENSE`). Upstream attribution for RFFL (CC0 1.0 Universal, commit `1bd73d7`), FLTrust (Cao et al., NDSS 2021), and Min-Max (Shejwalkar and Houmansadr, NDSS 2021) is documented in `LICENSE` and `patches/rffl/ATTRIBUTION.md`.
