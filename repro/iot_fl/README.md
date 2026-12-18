# iot_fl

Federated intrusion detection on Edge-IIoTset and TON_IoT (FedAvg, FLTrust, RFFL). Plan and decisions:
the manuscript Experimental Setup and Supplementary Material.

**Status:** preprocessing + leakage gate only. No FL code yet.

## Setup
```
uv venv --python python3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
Raw data is in `../datasets/raw/` and processed data goes to `../datasets/processed/`, both outside every git repo.
NNPACK is disabled on import (copied from `fltrust_pt` @ `b216a91`).

## Preprocess, then gate
```
.venv/bin/python -u preprocess_data.py --dataset edge-ml      # also: ton-iot, edge-dnn (robustness check only)
.venv/bin/python -u leakage_gate.py ../datasets/processed/edge-ml/v1
```
**`preprocess_data.py`**:
- verifies the raw SHA-256 and row count;
- removes exact duplicates;
- drops columns by role (`iot_fl/specs.py`; every raw column must have exactly one role);
- canonicalises placeholders row-wise;
- removes **no** further rows (decision 2026-12-02, revised). Instead it reports diagnostics in `manifest.json`: the
  conflict rate (share of rows whose feature vector also occurs with a different label), the implied accuracy ceiling,
  and the share of test feature vectors that also occur in train + val;
- splits 80/20 (stratified, split seed 0), then takes 10% of train as validation;
- fits one-hot vocabularies, constant-column removal and signed-log1p + standardisation on train + val only.

Outputs per folder:
- `X_/y_mc_/y_bin_/idx_{train,val,test}.npy`;
- `feature_names.json`, `feature_groups.json`, `class_names.json`;
- `transform_params.json`;
- `manifest.json`, with row and class counts at every step and the code commit.

The output folder is never overwritten without `--overwrite`.

**`leakage_gate.py`**:
- Tests every feature, and every multi-column source as a group, with a depth-4 decision tree fitted on train + val and
  scored on test, for both the binary and the multiclass label.
- A unit reaching accuracy ≥ 0.99 is flagged, and the script exits with code 2.
- `gate_status.json` stores the processed-data hash. `iot_fl.gate.check_gate()` (for the FL runner) refuses data that
  changed after the gate ran, and any flag without a `reviewed` entry recorded in gate_status.json.

The FLTrust root set (100 rows, equal per-class quota) is carved per seed from train by `iot_fl/root.py`. It is
disjoint from the client pool, and validation and test are separate splits.

## Tests
```
.venv/bin/python -m unittest discover -s tests -v
```
