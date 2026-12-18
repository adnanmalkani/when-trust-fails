# AGR-Agnostic Min-Max Model Poisoning Attack — Verification & Implementation Record

This document records our verification of the AGR-agnostic **Min-Max** attack from:

- **Paper:** Virat Shejwalkar and Amir Houmansadr, *"Manipulating the Byzantine: Optimizing Model Poisoning Attacks and Defenses for Federated Learning,"* NDSS 2021 (19 pp.; verified directly from the open-access NSF PAR PDF copy `purl/10286354`).
- **Authors' Released Repository:** [`https://github.com/vrt1shjwlkr/NDSS21-Model-Poisoning`](https://github.com/vrt1shjwlkr/NDSS21-Model-Poisoning), verified at commit `f2879cd` (`Update README.md`).

---

## 1. Threat Model and Attacker Knowledge

Following Shejwalkar & Houmansadr (Section IV-C, pp. 6–7, *"AGR-agnostic attacks — updates-only adversary"*):

- **Knowledge of benign updates:** Full knowledge of all active benign client updates $H_t = \{\Delta_{i,t} : i \in \text{active honest}\}$ in round $t$.
  - On `fedavg-local`, `fltrust-local`, `trimmed-mean`, and `multi-krum`, all $N - k$ honest clients are active every round.
  - On `rffl`, $H_t$ comprises the honest clients currently in the active set $R_t$.
- **Knowledge of server AGR:** None (AGR-agnostic). The attacker does not use the server's aggregation rule, clipping threshold, reputation state, or root gradient.
- **Multi-attacker coordination ($k > 1$):** All $k$ compromised clients submit the **identical** malicious update $\Delta_{m,t}$ (Section IV-C, p. 7: *"in order to maximize the impact of our attack, we keep all the malicious gradients the same"*).
- **Schedule in our benchmark:** Delayed-onset continuous attack starting at $s/T = 0.5$ (rounds $t \in [30, 60)$ for $T = 60$), $k \in \{1, 2\}$ attackers on $N = 10$ TON-IoT Dirichlet($0.5$), matching all other Block 6–7b attack runs.

---

## 2. Optimization Objective

From Section IV-C, **Eq. (6)** (p. 7), adapted directly from single-step gradients $\nabla_i$ to local-epoch updates $\Delta_i$:

$$
\arg\max_{\gamma \ge 0} \; \text{subject to} \; \max_{i \in H_t} \|\Delta_m - \Delta_i\|_2 \le \max_{i, j \in H_t} \|\Delta_i - \Delta_j\|_2, \qquad \Delta_m = \bar{\Delta}_H + \gamma \Delta_p,
$$

where $\bar{\Delta}_H = \frac{1}{|H_t|} \sum_{i \in H_t} \Delta_i$ is the benign reference mean (`model_re = torch.mean(all_updates, 0)` in the authors' notebooks).

Equivalently, as implemented in `our_attack_dist` (`cifar10/release-fedsgd-alexnet-mkrum.ipynb`, cell 18, lines 19–32; `femnist/release-fedsgd-femnist-mkrum.ipynb`, cell 14, lines 16–29), comparing squared Euclidean norms $\|\cdot\|_2^2$ gives the exact same feasible set because $x \mapsto x^2$ is strictly increasing on $[0, \infty)$.

Because $\bar{\Delta}_H$ lies in the convex hull of $H_t$, $\gamma = 0$ is always feasible ($\max_{i \in H_t} \|\bar{\Delta}_H - \Delta_i\|_2 \le \max_{i,j \in H_t} \|\Delta_i - \Delta_j\|_2$), and because $g(\gamma) = \max_{i \in H_t} \|\bar{\Delta}_H + \gamma \Delta_p - \Delta_i\|_2^2$ is convex and coercive for $\Delta_p \ne 0$, the feasible set $\{\gamma \ge 0 : g(\gamma) \le d_{\max}^2\}$ is a closed interval $[0, \gamma^*]$ with a unique maximizer $\gamma^* \ge 0$.

---

## 3. Perturbation Vectors and Default Selection

Section IV-A (p. 5) defines three perturbation directions $\Delta_p$, implemented in `our_attack_dist` with the sign convention `mal_update = model_re - lamda * deviation` (i.e., `deviation = -Delta_p`, identical to $\bar{\Delta}_H + \gamma \Delta_p$):

| Perturbation (`--minmax-dev`) | Paper Eq. (Sec. IV-A, p. 5) | Released Code (`our_attack_dist`, lines 6–11) | Stability Guard |
|---|---|---|---|
| **`unit_vec` (default)** | $\Delta_p^{\text{uv}} = -\bar{\Delta}_H / \|\bar{\Delta}_H\|_2$ | `deviation = model_re / torch.norm(model_re)` | If $\|\bar{\Delta}_H\|_2 \le 10^{-12}$, return $\Delta_m = \bar{\Delta}_H$, $\gamma = 0$. |
| `std` (CLI option) | $\Delta_p^{\text{std}} = -\operatorname{std}(H_t)$ | `deviation = torch.std(all_updates, 0)` | Use `unbiased=(|H| > 1)`; clamp near-zero coordinate std below `1e-12` to `0.0`; if $\|\Delta_p\|_2 \le 10^{-12}$, return $\bar{\Delta}_H$, $\gamma = 0$. |
| `sign` (CLI option) | $\Delta_p^{\text{sgn}} = -\operatorname{sign}(\bar{\Delta}_H)$ | `deviation = torch.sign(model_re)` | If $\|\Delta_p\|_2 \le 10^{-12}$, return $\bar{\Delta}_H$, $\gamma = 0$. |

### Why `unit_vec` Is Used as the Default

1. **Released-code default:** Every single notebook in `vrt1shjwlkr/NDSS21-Model-Poisoning @ f2879cd` that defines `our_attack_dist` (16/16 notebooks across `cifar10/` and `femnist/`) specifies `dev_type='unit_vec'` as the function's default argument:
   ```python
   def our_attack_dist(all_updates, model_re, n_attackers, dev_type='unit_vec'):
   ```
   (e.g., `cifar10/release-fedsgd-alexnet-bulyan-unknown-benign-gradients.ipynb` cell 23 L004; `cifar10/release-fedsgd-alexnet-mkrum.ipynb` cell 18 L004; `femnist/release-fedsgd-femnist-mkrum.ipynb` cell 14 L001; `femnist/release-fedsgd-femnist-trmean.ipynb` cell 19 L001).
2. **Paper guidance for tabular MLP tasks:** In Section VI-C (pp. 10–11, Fig. 2), the authors note that while `std` is passed in the CIFAR10-AlexNet/VGG11 notebooks and `sign` in the MNIST/FEMNIST notebooks, **`unit_vec` ($\nabla^{p_{uv}}$) achieves the highest attack impact across all AGRs on Purchase**, their tabular fully-connected MLP benchmark—the closest structural analogue to our tabular TON-IoT MLP benchmark.

All three perturbation directions (`unit_vec`, `std`, `sign`) are implemented via `--minmax-dev`; only the verified default `unit_vec` is executed in the 70-run Block 8 grid.

---

## 4. Search Algorithm, Initial $\gamma$, and Tolerance

From Section IV-D (**Algorithm 1**, p. 7) and `our_attack_dist`:

- **Tolerance $\tau$ (`threshold_diff`):** **`1e-5`** uniformly across all 16 notebooks (`cifar10/*` cell 18 L015, `femnist/*` cell 14 L012).
- **Initial $\gamma$ (`lamda`):** **`10.0`** in the standard CIFAR10 `our_attack_dist` notebooks (6/8 CIFAR10 notebooks, e.g., `cifar10/release-fedsgd-alexnet-mkrum.ipynb` cell 18 L013; `30.0` in 2 CIFAR10 unknown-benign notebooks; `50.0` in the 8 FEMNIST notebooks, e.g., `femnist/release-fedsgd-femnist-mkrum.ipynb` cell 14 L010).
- **Released search loop (`our_attack_dist`, lines 13–41):**
  ```python
  lamda = 10.0
  threshold_diff = 1e-5
  lamda_fail = lamda
  lamda_succ = 0.0
  while abs(lamda_succ - lamda) > threshold_diff:
      mal_update = model_re - lamda * deviation
      max_d = max_{i in H} ||H[i] - mal_update||_2^2
      if max_d <= max_distance:
          lamda_succ = lamda
          lamda = lamda + lamda_fail / 2
      else:
          lamda = lamda - lamda_fail / 2
      lamda_fail = lamda_fail / 2
  ```
- **Our implementation** (`iot_fl/attacks.py`, `minmax_attack`): starts at `gamma_init = 10.0` and `tol = 1e-5`. Before entering Algorithm 1, if `gamma_init` is already feasible ($\mathcal{O}(\gamma_{\text{init}}) = \text{True}$), we double `gamma_init` until $\mathcal{O}(\gamma_{\text{init}}) = \text{False}$ so Algorithm 1's stated precondition (Section IV-D, p. 7: *"start with a large $\gamma$ value"* that initially violates the constraint) always holds regardless of update scale. Inside the dyadic search, the remaining bracket width satisfies $\gamma_{\text{fail}} - \gamma_{\text{succ}} = 2 \cdot \text{step}$, so stopping when `2 * step <= tol` (identical dyadic probe sequence, at most 1–2 extra halving steps) guarantees $0 \le \gamma^* - \gamma_{\text{succ}} \le \tau$ strictly.

---

## 5. Summary of Deviations from the Original Paper & Released Code

| Aspect | Shejwalkar & Houmansadr (NDSS 2021) | Our Implementation (`iot_fl`) | Rationale |
|---|---|---|---|
| **Update representation** | Single-step FedSGD gradients $\nabla_{i,t}$ | Local-epoch model updates $\Delta_{i,t} = w_{i,t}^{(E)} - w_t$ ($E=1$, $B=32$, $\eta=0.5$, decay $0.977$) | Matches our harmonized local-epoch TON-IoT benchmark across all 7 defense arms. |
| **Numerical precision** | `float32` CUDA tensors with Python loop for pairwise distances | `float64` exact pairwise squared distances via `torch.cdist(..., compute_mode='donot_use_mm_for_euclid_dist').pow(2)`, cast to `U.dtype` on return | Prevents $\|a\|^2 + \|b\|^2 - 2 a^\top b$ cancellation and ensures exact constraint satisfaction in float32/float64. |
| **Upper-bracket safeguard** | Fixed `lamda = 10.0` (CIFAR10) or `50.0` (FEMNIST); cannot exceed $2\lambda_0$ if $\lambda_0$ is feasible | Starts at `gamma_init = 10.0`; doubles `gamma_init` if already feasible until infeasible | Prevents silent cap at $20.0$ on large-diameter rounds or small-norm perturbations; satisfies Algorithm 1's precondition unconditionally. |
| **Stopping criterion** | `abs(lamda_succ - lamda) > 1e-5` (leaves remaining bracket up to $2 \times 10^{-5}$ on upward runs) | `2 * step > 1e-5` (identical dyadic probe sequence, 1–2 extra halving steps) | Guarantees strict optimality $0 \le \gamma^* - \gamma_{\text{succ}} \le 10^{-5}$. |
| **Stability guard** | No zero-norm guard on `model_re` or `std` | Returns $\bar{\Delta}_H$ with $\gamma = 0$ if $\|\Delta_p\|_2 \le 10^{-12}$ or $|H_t| < 2$ (`std` uses `unbiased=(|H|>1)`) | Prevents NaN/Inf on degenerate or collapsed rounds. |
| **Attack schedule & scope** | Round-0 continuous, 20% malicious | Delayed-onset continuous $s/T = 0.5$ ($t \in [30, 60)$), $k \in \{1, 2\}$ of $N = 10$ ($10\%, 20\%$); active honest set $H_t \subseteq R_t$ on RFFL | Matches all Block 6–7b attack runs and RFFL active-set semantics. |
