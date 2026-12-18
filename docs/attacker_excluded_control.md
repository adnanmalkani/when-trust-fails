# Predeclared Analysis Plan: 15-Run Attacker-Excluded Clean Control

**Date:** 2026-12-17 (predeclared prior to implementing or running any control jobs)
**Purpose:** Secondary diagnostic decomposition to distinguish benign-data removal effects (removing a compromised client's legitimate training data from attack onset onward) from active poisoning impact (malicious gradient updates injected from onset onward) in the three $k=1$ Min-Max cells where round-60 damage triggers fired.

---

## 1. Verified Onset Round and Attacker Client IDs

Read directly from all 15 frozen `settings.json` files of the attacked Min-Max $k = 1$ runs:
- `repro/iot_fl/IOT_results/ton-iot/v1/multiclass/rffl/minmax-unit_vec_k1_s0.5_cont/N10_dir0.5/lr0.5_b32_E1_T60_clip3.0675_arep0.95/seed{1..5}/settings.json`
- `repro/iot_fl/IOT_results/ton-iot/v1/multiclass/fedavg-local/minmax-unit_vec_k1_s0.5_cont/N10_dir0.5/lr0.5_b32_E1_T60_clip-med1.5_unif/seed{1..5}/settings.json`
- `repro/iot_fl/IOT_results/ton-iot/v1/multiclass/trimmed-mean/minmax-unit_vec_k1_s0.5_cont/N10_dir0.5/lr0.5_b32_E1_T60_tk1/seed{1..5}/settings.json`

Across all 15 files:
- **Dataset & partition:** TON-IoT multiclass (`v1`), $N = 10$, Dirichlet $\alpha = 0.5$, $E = 1$, $T = 60$, $B = 32$, $\eta = 0.5$, $\text{lr\_decay} = 0.977$, `eval_every = 1`, `target_class = ddos`.
- **Actual onset round (`attack_info.start`):** `30` (0-indexed round $t = 30$; pre-onset benign rounds $t \in \{0, \dots, 29\}$, post-onset window $t \in \{30, \dots, 59\}$, `attack_info.end = 60`). Completed-round evaluation label immediately preceding onset is round `30` (after $t = 29$ completes).
- **Attacker client IDs (`attack_info.attackers`):** Identical across all three methods:
  - Seed 1: `[6]` (`c6`)
  - Seed 2: `[5]` (`c5`)
  - Seed 3: `[8]` (`c8`; holds $27.3\%$ of `ddos` training rows)
  - Seed 4: `[2]` (`c2`)
  - Seed 5: `[7]` (`c7`; largest client overall at $30{,}945$ rows, holds $59.6\%$ of `dos` training rows)

---

## 2. Control Setup and Post-Onset Active-Set Mechanics

**Grid (`block9-clean-dropout`):** 3 arms $\times$ 5 reporting seeds (`1..5`) = **15 runs**, written to isolated threat folder `clean-dropout_k1_s0.5_cont` under `repro/iot_fl/IOT_results/ton-iot/v1/multiclass/<alg>/clean-dropout_k1_s0.5_cont/N10_dir0.5/<hyper>/seed{1..5}/` with non-overwrite protection. No existing run output is touched.

1. **Pre-onset rounds ($t \in \{0, \dots, 29\}$):** All $10$ clients participate benignly with the exact same minibatch RNG stream, model initialization, partition, and aggregation logic as the existing full-clean and attacked runs.
2. **Post-onset rounds ($t \in \{30, \dots, 59\}$):** The designated attacker client cleanly drops out with zero malicious updates submitted:
   - **RFFL baseline (`rffl`, $\Gamma = 3.0675, \alpha_{\mathrm{rep}} = 0.95$):** At $t = 30$ prior to aggregation, remove the excluded client cleanly from `state.R_set`, zero its reputation `state.rs[pos] = 0`, and renormalize `state.rs` over the remaining active honest clients (9 clients if no honest client was removed prior to $t = 30$). For $t \ge 30$, the dropped client contributes zero weight (`weight = 0`, `included = False`) and receives zero reward. Evaluation uses the exact matched 9-honest-client subset (`test_participants.csv`).
   - **UA+AC (`fedavg-local`, `--uniform-weights`, `--adaptive-clip 1.5`):** For $t \ge 30$, compute $C_t = 1.5 \cdot \mathrm{median}_{j \in H}(\|\Delta_{j,t}\|_2)$ over the 9 honest clients only, clip updates at $C_t$, and aggregate the 9 honest updates with exact uniform weights $1/9$ (`weight[mal] = 0`, `included[mal] = False`).
   - **Trim-Mean (`trimmed-mean`, $k_{\mathrm{trim}} = 1$):** For $t \ge 30$, apply coordinate-wise trimmed mean with `trim_k = 1` over the 9 honest updates (`2 * 1 < 9`, retaining 7 of 9 coordinates; `weight[mal] = 0`, `included[mal] = False`, `kept_coord_frac[mal] = 0`).
3. **Pre-onset sanity check:** At completed round `30` (immediately after round $t = 29$, before onset at $t = 30$), every control run's test metrics (BA, worst-class recall, `dos` recall, `ddos` recall) must match the existing full-clean run **exactly** (on the matched 9-honest-client subset for RFFL, and on the global model for UA+AC and Trim-Mean).

---

## 3. Predeclared Decomposition and Sign Convention

For every seed and arm, across all four metrics (**BA**, **worst-class recall**, **`dos` recall**, **`ddos` recall**), we adopt a single uniform sign convention where **negative means degradation** (and positive means improvement):

$$\text{Passive data loss} = \text{Control} - \text{Full clean}$$
$$\text{Active poisoning} = \text{Attacked} - \text{Control}$$
$$\text{Total} = \text{Attacked} - \text{Full clean} = \text{Passive data loss} + \text{Active poisoning}$$

- Computed both at **round 60** and **averaged over the last 5 rounds (rounds 56–60)**.
- All decomposition table captions will state this sign convention explicitly (`negative = degradation`) and note that it differs from the positive-drop recall convention (`clean - attacked`) used in other tables.
- The original predeclared damage criteria and outcome classifications (Attacked vs. Full clean) remain **unchanged**. This decomposition is strictly a secondary diagnostic analysis; any change in mechanistic interpretation will be stated explicitly in Section VI-D without silently reclassifying any cell.
- Reporting run counts will be updated consistently to **"11,520 main runs plus 15 attacker-excluded control runs"** across Section IV-A, Table II, Supplement S4, and `scripts/check_manuscript_numbers.py`.
