# Attribution for RFFL Minimal Patch

- **Upstream Repository:** https://github.com/XinyiYS/Robust-and-Fair-Federated-Learning
- **Reference Commit:** `1bd73d7af8e5faf825018778e7a21412fa6584d0`
- **Upstream License:** CC0 1.0 Universal (Public Domain Dedication)
- **Paper:** Xinyi Xu and Lingjuan Lyu, "A Reputation Mechanism Is All You Need: Collaborative Fairness and Adversarial Robustness in Federated Learning," ICML Workshop on Federated Learning for User Privacy and Data Confidentiality, 2021.

## Contents

- `rffl_1bd73d7_fixes.patch`: Unified diff against `RFFL_run.py` at commit `1bd73d7` implementing:
  - Fix A: reward-loop index mapping (`reward_position`) so each participant receives its own reputation-based reward rather than the adversary-shifted index.
  - Fix B: round-0 aggregation weight reordering (`sizes_in_gradient_order`) so each gradient is weighted by its own normalized shard size.
  - Fix C: per-run active-set initialization (`initial_active_set`) so client removals do not leak across sequential runs in the same process.
  - Gradient self-check guard against float64 with NNPACK disabled, plus per-run provenance logging.
- `rffl_fixes.py`: Standalone indexing and active-set helper functions used by the patch.
- `test_rffl_fixes.py`: Unit tests verifying Fix A, Fix B, Fix C, and patch integrity.
