"""Named job grids for run_grid.py. Each returns a list of run_fl.py argv lists.

Frozen hyperparameters selected strictly on seed 0.
"""
TON_FEDSGD = ['--lr', '0.1', '--rounds', '4250', '--eval-every', '25']
TON_LOCAL = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--clip', '3.0675', '--eval-every', '1']
PARTITIONS = {'iid': ['--partition', 'iid'], '0.1': ['--partition', 'dirichlet', '--alpha-dir', '0.1'],
              '0.5': ['--partition', 'dirichlet', '--alpha-dir', '0.5'],
              '1.0': ['--partition', 'dirichlet', '--alpha-dir', '1.0']}


def clean_ton(seeds, out='IOT_results'):
    """TON_IoT clean grid (same jobs as scripts/clean_grid.sh), no attack, RFFL at alpha_rep 0.95."""
    jobs = []
    for seed in seeds:
        for N in (5, 10, 20):
            for part in ('iid', '0.1', '0.5', '1.0'):
                for alg in ('fedavg-sgd', 'fltrust', 'fedavg-local', 'rffl'):
                    h = TON_FEDSGD if alg in ('fedavg-sgd', 'fltrust') else TON_LOCAL
                    jobs.append(['--dataset', 'ton-iot', '--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h,
                                 '--seed', str(seed), '--out', out])
    return jobs


def lanes_bench(out):
    """Short throughput batch (seed 0): 12 local-epoch jobs at 20 rounds + 6 FedSGD jobs at 1000 rounds."""
    local = ['--lr', '0.5', '--E', '1', '--rounds', '20', '--clip', '3.0675', '--eval-every', '1']
    fedsgd = ['--lr', '0.1', '--rounds', '1000', '--eval-every', '25']
    jobs = []
    for N in (5, 10, 20):
        for part in ('iid', '0.1'):
            for alg in ('fedavg-local', 'rffl'):
                jobs.append(['--dataset', 'ton-iot', '--algorithm', alg, '--N', str(N), *PARTITIONS[part], *local,
                             '--seed', '0', '--out', out])
        for alg in ('fedavg-sgd', 'fltrust'):
            jobs.append(['--dataset', 'ton-iot', '--algorithm', alg, '--N', str(N), *PARTITIONS['iid'], *fedsgd,
                         '--seed', '0', '--out', out])
    return jobs


GRIDS = {'clean-ton': clean_ton}


SWITCH_FRACS = ('0', '0.25', '0.5', '0.75')
MODES = ('continuous', 'one-shot')
AREPS_N10 = ('0', '0.5', '0.9', '0.95', '0.99')       # alpha_rep sweep only at N = 10 (decision 2026-12-04)


def _variants(N):
    """(algorithm, extra args) per N: FedAvg (both protocols), FLTrust, RFFL x alpha_rep."""
    areps = AREPS_N10 if N == 10 else ('0.95',)
    return ([('fedavg-sgd', TON_FEDSGD), ('fltrust', TON_FEDSGD), ('fedavg-local', TON_LOCAL)] +
            [('rffl', TON_LOCAL + ['--alpha-rep', r]) for r in areps])


def tier1_ton(seeds, out='IOT_results'):
    """Tier 1 reduced (decisions 2026-12-04): TON_IoT, 1 attacker, lf-target ddos -> Normal, s/T x {continuous,
    one-shot}, N {5, 10, 20} x {IID, alpha_dir 0.1, 0.5, 1.0}; per seed the clean references first, then the attacks.
    Per seed 64 clean + 512 attack jobs."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--seed', str(seed), '--out', out]
        for N in (5, 10, 20):
            for part in ('iid', '0.1', '0.5', '1.0'):
                for alg, h in _variants(N):
                    jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h, *base])
        for N in (5, 10, 20):
            for part in ('iid', '0.1', '0.5', '1.0'):
                for frac in SWITCH_FRACS:
                    for mode in MODES:
                        for alg, h in _variants(N):
                            jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h,
                                         '--attack', 'lf-target', '--switch-frac', frac, '--attack-mode', mode, *base])
    return jobs


def smoke_phase3(out):
    """Phase 3 smoke: TON_IoT, seed 0, N = 10, alpha_dir 0.5, s/T 0.5 continuous, the four algorithms + matching clean."""
    jobs = []
    for alg, h in (('fedavg-sgd', TON_FEDSGD), ('fltrust', TON_FEDSGD), ('fedavg-local', TON_LOCAL),
                   ('rffl', TON_LOCAL + ['--alpha-rep', '0.95'])):
        base = ['--dataset', 'ton-iot', '--algorithm', alg, '--N', '10', *PARTITIONS['0.5'], *h, '--seed', '0',
                '--out', out]
        jobs.append(base)
        jobs.append(base + ['--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous'])
    return jobs


GRIDS['tier1-ton'] = tier1_ton

# ---- Tier 3 / Tier 4 (decided 2026-12-05; NOTES) ----
EDGE_FEDSGD = ['--lr', '0.3', '--rounds', '1500', '--eval-every', '25']
EDGE_LOCAL = ['--lr', '0.3', '--E', '1', '--rounds', '60', '--clip', '0.3227', '--eval-every', '1']
AREPS_T34 = ('0.5', '0.95', '0.99')    # chosen from the Tier 1 stability data (NOTES 2026-12-05)


def _variants_t34(fedsgd, local):
    return ([('fedavg-sgd', fedsgd), ('fltrust', fedsgd), ('fedavg-local', local)] +
            [('rffl', local + ['--alpha-rep', r]) for r in AREPS_T34])


def _attack_grid(dataset, seeds, out, cells, variants, extra=()):
    """Per seed: the clean references of every (N, partition, variant), then the attacks (s/T x mode).
    cells: list of (N, partition key, n_attackers)."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', dataset, '--seed', str(seed), '--out', out, *extra]
        for N, part, _ in cells:
            for alg, h in variants:
                jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h, *base])
        for N, part, k in cells:
            for frac in SWITCH_FRACS:
                for mode in MODES:
                    for alg, h in variants:
                        jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h, '--attack', 'lf-target',
                                     '--n-attackers', str(k), '--switch-frac', frac, '--attack-mode', mode, *base])
    return jobs


def tier3_edge(seeds, out='IOT_results'):
    """Tier 3 (reduced): Edge-ML binary, 1 attacker, lf-target Vulnerability_scanner -> Normal, IID + alpha_dir 0.5,
    N 5/10/20, s/T x {continuous, one-shot}; FedAvg (both protocols), FLTrust, RFFL at alpha_rep {0.5, 0.95, 0.99}.
    Per seed 36 clean + 288 attack jobs."""
    cells = [(N, part, 1) for N in (5, 10, 20) for part in ('iid', '0.5')]
    return _attack_grid('edge-ml', seeds, out, cells, _variants_t34(EDGE_FEDSGD, EDGE_LOCAL))


def tier4_ton(seeds, out='IOT_results'):
    """Tier 4 (reduced): TON_IoT lf-target ddos -> Normal with ~20% attackers (1 of 5, 2 of 10, 4 of 20), IID +
    alpha_dir 0.5, s/T x {continuous, one-shot}; same variants as Tier 3. Per seed 36 clean + 288 attack jobs; the
    clean references and the N = 5 runs of FedAvg / FLTrust / RFFL 0.95 are Tier 1 runs (same folders, skipped as
    done), so 232 per seed are new."""
    cells = [(N, part, k) for N, k in ((5, 1), (10, 2), (20, 4)) for part in ('iid', '0.5')]
    return _attack_grid('ton-iot', seeds, out, cells, _variants_t34(TON_FEDSGD, TON_LOCAL))


GRIDS['tier3-edge'] = tier3_edge
GRIDS['tier4-ton'] = tier4_ton

# ---- Tier 2 (sign-flip, model replacement; declared 2026-12-05) ----
TIER2_ATTACKS = (('sign-flip', []), ('model-replacement', []))      # lambda 1, gamma N (defaults)


def _variants_t2(N, attack):
    """sign-flip at N = 10: the full alpha_rep sweep (the alpha_rep test); otherwise RFFL at {0.5, 0.95, 0.99}."""
    areps = AREPS_N10 if (attack == 'sign-flip' and N == 10) else AREPS_T34
    return ([('fedavg-sgd', TON_FEDSGD), ('fltrust', TON_FEDSGD), ('fedavg-local', TON_LOCAL)] +
            [('rffl', TON_LOCAL + ['--alpha-rep', r]) for r in areps])


def tier2_ton(seeds, out='IOT_results'):
    """Tier 2: TON_IoT, 1 attacker (the Tier 1 attacker of each cell), sign-flip and model replacement, IID + alpha_dir
    0.5, N 5/10/20, s/T x {continuous, one-shot}. Clean references are Tier 1 / Tier 4 runs (same folders, listed first
    so a dry run shows them as done). Per seed 608 attack jobs."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--seed', str(seed), '--out', out]
        refs = []
        for attack, _ in TIER2_ATTACKS:
            for N in (5, 10, 20):
                for alg, h in _variants_t2(N, attack):
                    for part in ('iid', '0.5'):
                        j = ['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h, *base]
                        if j not in refs:
                            refs.append(j)
        jobs += refs
        for attack, extra in TIER2_ATTACKS:
            for N in (5, 10, 20):
                for part in ('iid', '0.5'):
                    for frac in SWITCH_FRACS:
                        for mode in MODES:
                            for alg, h in _variants_t2(N, attack):
                                jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS[part], *h,
                                             '--attack', attack, *extra, '--switch-frac', frac, '--attack-mode', mode,
                                             *base])
    return jobs


def smoke_tier2(seeds=(0,), out='IOT_results/_smoke'):
    """Tier 2 smoke (Adnan 2026-12-05): TON_IoT, seed 0, N = 10, IID, s/T 0.5 continuous, sign-flip on FedAvg (both
    protocols), FLTrust and RFFL at alpha_rep {0, 0.5, 0.9, 0.95, 0.99}, plus the matching clean runs. 16 jobs."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', *PARTITIONS['iid'], '--seed', str(seed), '--out', out]
        for alg, h in _variants_t2(10, 'sign-flip'):
            jobs.append(['--algorithm', alg, *h, *base])
            jobs.append(['--algorithm', alg, *h, *base, '--attack', 'sign-flip', '--switch-frac', '0.5',
                         '--attack-mode', 'continuous'])
    return jobs


GRIDS['tier2-ton'] = tier2_ton
GRIDS['smoke-tier2'] = smoke_tier2


def task1_cf_mr(seeds, out='IOT_results'):
    """Task 1 focused diagnostic grid: RFFL scaled model replacement (continuous, gamma = N, k = 1) with counterfactual
    cosine logging (--tag cfdiag so existing Tier 2 folders stay untouched and can be parity-checked).
    N in {5, 10, 20} x {iid, dir0.5} x alpha_rep 0.95 x s/T in {0, 0.5} (60 runs over 5 seeds), plus alpha_rep in
    {0.5, 0.99} at N = 10, s/T = 0.5 (20 runs). Total: 16 runs/seed (80 over seeds 1-5)."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--algorithm', 'rffl', *TON_LOCAL, '--attack', 'model-replacement',
                '--attack-mode', 'continuous', '--seed', str(seed), '--out', out, '--tag', 'cfdiag']
        for N in (5, 10, 20):
            for part in ('iid', '0.5'):
                for frac in ('0', '0.5'):
                    jobs.append(['--N', str(N), *PARTITIONS[part], '--alpha-rep', '0.95', '--switch-frac', frac, *base])
        for part in ('iid', '0.5'):
            for arep in ('0.5', '0.99'):
                jobs.append(['--N', '10', *PARTITIONS[part], '--alpha-rep', arep, '--switch-frac', '0.5', *base])
    return jobs


GRIDS['task1-cf-mr'] = task1_cf_mr


WCAP_CS = ('1', '1.5', '2', '3')
ADAPT_LAMS = ('1', '1.5', '2', '3')
TON_LOCAL_NOCLIP = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']


def task2_ton_n10(seeds, out='IOT_results'):
    """Task 2 focused 10-client TON-IoT grid: 4 weight caps (c in {1, 1.5, 2, 3} at static Gamma) + 4 adaptive clips
    (lambda in {1, 1.5, 2, 3} replacing static Gamma). Per seed:
      - Clean (24): {iid, dir0.5} x alpha_rep 0.95 (16) + dir0.5 x alpha_rep 0.5 (8).
      - Scaled model replacement (continuous, gamma = 10, k = 1; 40):
        {iid, dir0.5} x alpha_rep 0.95 x s/T in {0, 0.5} (32) + dir0.5 x alpha_rep 0.5 x s/T 0.5 (8, Task 1 runaway).
    Total: 64 runs/seed = 320 runs over seeds 1-5."""
    configs = ([TON_LOCAL + ['--weight-cap', c] for c in WCAP_CS] +
               [TON_LOCAL_NOCLIP + ['--adaptive-clip', lam] for lam in ADAPT_LAMS])
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--algorithm', 'rffl', '--N', '10', '--seed', str(seed), '--out', out]
        # Clean references for every config
        for part, arep in (('iid', '0.95'), ('0.5', '0.95'), ('0.5', '0.5')):
            for cfg in configs:
                jobs.append([*PARTITIONS[part], *cfg, '--alpha-rep', arep, *base])
        # Scaled model replacement runs
        for part, arep, fracs in (('iid', '0.95', ('0', '0.5')),
                                  ('0.5', '0.95', ('0', '0.5')),
                                  ('0.5', '0.5', ('0.5',))):
            for frac in fracs:
                for cfg in configs:
                    jobs.append([*PARTITIONS[part], *cfg, '--alpha-rep', arep,
                                 '--attack', 'model-replacement', '--switch-frac', frac,
                                 '--attack-mode', 'continuous', *base])
    return jobs


GRIDS['task2-ton-n10'] = task2_ton_n10


def task3_fltrust_ton(seeds, out='IOT_results', root_batch='drop-last'):
    """Task 3: FLTrust protocol harmonization on 10-client TON-IoT (E in {1, 3, 5}, IID + dir0.5, 5 seeds).
    Supports both equal-round (T = 60) and exact equal-local-step (60 local epochs: T = 60, 20, 12) comparisons
    against RFFL & FedAvg-local, plus approx. FedSGD-step checkpoints (t = 10, 3, 2).
    Per seed (42 runs/seed -> 210 runs over seeds 1-5):
      - Clean fltrust-local (E in {1, 3, 5}, T = 60): 6 runs/seed (30 total)
      - Clean fedavg-local reference (E in {3, 5}, T = 60): 4 runs/seed (20 total)
      - Attacked fltrust-local (k = 1, continuous):
        - model-replacement s/T = 0 at T = 60 (E in {1, 3, 5}): 6 runs/seed (30 total; serves both equal-round & step)
        - model-replacement & sign-flip s/T = 0.5 at T = 60 (E in {1, 3, 5}): 12 runs/seed (60 total)
        - model-replacement & sign-flip s/T = 0.5 at equal-step (E=3 T=20, E=5 T=12): 8 runs/seed (40 total)
        - lf-target s/T = 0.5 at equal-step (E=1 T=60, E=3 T=20, E=5 T=12): 6 runs/seed (30 total)
    """
    rb = ['--root-batch', root_batch] if root_batch != 'drop-last' else []
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', '--lr', '0.5', '--eval-every', '1', '--seed', str(seed),
                '--out', out]
        # Clean fltrust-local (T = 60 for E in {1, 3, 5})
        for part in ('iid', '0.5'):
            for E in ('1', '3', '5'):
                jobs.append(['--algorithm', 'fltrust-local', *PARTITIONS[part], '--E', E, '--rounds', '60', *rb, *base])
        # Clean fedavg-local at E in {3, 5} (E = 1 already exists from Tier 1)
        for part in ('iid', '0.5'):
            for E in ('3', '5'):
                jobs.append(['--algorithm', 'fedavg-local', *PARTITIONS[part], '--E', E, '--rounds', '60',
                             '--clip', '3.0675', *base])
        # Attacked fltrust-local
        for part in ('iid', '0.5'):
            # MR s/T = 0 at T = 60 (covers both equal-round and equal-step prefixes)
            for E in ('1', '3', '5'):
                jobs.append(['--algorithm', 'fltrust-local', *PARTITIONS[part], '--E', E, '--rounds', '60', *rb,
                             '--attack', 'model-replacement', '--switch-frac', '0', '--attack-mode', 'continuous',
                             *base])
            # MR & SF s/T = 0.5 at T = 60 (equal-round)
            for attack in ('model-replacement', 'sign-flip'):
                for E in ('1', '3', '5'):
                    jobs.append(['--algorithm', 'fltrust-local', *PARTITIONS[part], '--E', E, '--rounds', '60', *rb,
                                 '--attack', attack, '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
            # MR & SF s/T = 0.5 at equal-step (E=3 T=20, E=5 T=12)
            for attack in ('model-replacement', 'sign-flip'):
                for E, T in (('3', '20'), ('5', '12')):
                    jobs.append(['--algorithm', 'fltrust-local', *PARTITIONS[part], '--E', E, '--rounds', T, *rb,
                                 '--attack', attack, '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
            # lf-target s/T = 0.5 at equal-step (E=1 T=60, E=3 T=20, E=5 T=12)
            for E, T in (('1', '60'), ('3', '20'), ('5', '12')):
                jobs.append(['--algorithm', 'fltrust-local', *PARTITIONS[part], '--E', E, '--rounds', T, *rb,
                             '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
    return jobs


GRIDS['task3-fltrust-ton'] = task3_fltrust_ton


def task4_edge_fltrust(seeds, out='IOT_results'):
    """Task 4: Edge-IIoTset binary FLTrust diagnostics (5 seeds, IID + dir0.5).
    Tests root sampling mode ({balanced, stratified}), root size ({100, 250, 500}), and inverse-frequency class
    weighting ({none, inverse}) on published FedSGD FLTrust (N=10 plus N=5 fragile draw check) and harmonized
    fltrust-local (E=1, N=10), plus clean class-weighted FedAvg references.
    Per seed (70 total entries; 4 already exist from Tier 3 -> 66 new/seed = 330 new runs over seeds 1-5)."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'edge-ml', '--seed', str(seed), '--out', out]
        # 1. Published FedSGD FLTrust at N=10: clean {balanced, stratified} x {none, inverse} x root {100, 250, 500}
        for part in ('iid', '0.5'):
            for rmode in ('balanced', 'stratified'):
                for cw in ('none', 'inverse'):
                    for rsz in ('100', '250', '500'):
                        j = ['--algorithm', 'fltrust', '--N', '10', *PARTITIONS[part], *EDGE_FEDSGD,
                             '--root-size', rsz, '--root-mode', rmode, '--class-weights', cw, *base]
                        jobs.append(j)
            # Clean class-weighted FedAvg-SGD reference (unweighted already exists from Tier 3)
            jobs.append(['--algorithm', 'fedavg-sgd', '--N', '10', *PARTITIONS[part], *EDGE_FEDSGD,
                         '--class-weights', 'inverse', *base])
            # Targeted label flip (Vulnerability_scanner -> Normal, s/T=0.5 continuous) at N=10, root {100, 500}
            for rmode in ('balanced', 'stratified'):
                for cw in ('none', 'inverse'):
                    for rsz in ('100', '500'):
                        jobs.append(['--algorithm', 'fltrust', '--N', '10', *PARTITIONS[part], *EDGE_FEDSGD,
                                     '--root-size', rsz, '--root-mode', rmode, '--class-weights', cw,
                                     '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous',
                                     *base])
            # N=5 fragile-draw check: stratified x {none, inverse} at root 100 (clean + lf-target s/T=0.5 continuous)
            for cw in ('none', 'inverse'):
                jobs.append(['--algorithm', 'fltrust', '--N', '5', *PARTITIONS[part], *EDGE_FEDSGD,
                             '--root-size', '100', '--root-mode', 'stratified', '--class-weights', cw, *base])
                jobs.append(['--algorithm', 'fltrust', '--N', '5', *PARTITIONS[part], *EDGE_FEDSGD,
                             '--root-size', '100', '--root-mode', 'stratified', '--class-weights', cw,
                             '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
        # 2. Harmonized fltrust-local (E=1, T=60, lr=0.3, drop-last) at N=10
        edge_ft_loc = ['--lr', '0.3', '--E', '1', '--rounds', '60', '--eval-every', '1']
        for part in ('iid', '0.5'):
            for rmode in ('balanced', 'stratified'):
                for cw in ('none', 'inverse'):
                    jobs.append(['--algorithm', 'fltrust-local', '--N', '10', *PARTITIONS[part], *edge_ft_loc,
                                 '--root-size', '100', '--root-mode', rmode, '--class-weights', cw, *base])
                    jobs.append(['--algorithm', 'fltrust-local', '--N', '10', *PARTITIONS[part], *edge_ft_loc,
                                 '--root-size', '100', '--root-mode', rmode, '--class-weights', cw,
                                 '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
            # Stratified root 500 clean check under fltrust-local
            jobs.append(['--algorithm', 'fltrust-local', '--N', '10', *PARTITIONS[part], *edge_ft_loc,
                         '--root-size', '500', '--root-mode', 'stratified', '--class-weights', 'none', *base])
            # Clean class-weighted FedAvg-local reference
            jobs.append(['--algorithm', 'fedavg-local', '--N', '10', *PARTITIONS[part], *EDGE_LOCAL,
                         '--class-weights', 'inverse', *base])
    return jobs


GRIDS['task4-edge-fltrust'] = task4_edge_fltrust


# ---- Overnight Final Grids (Blocks 1, 2, 4, 5) ----

DEF_WCAP1 = TON_LOCAL + ['--weight-cap', '1']
DEF_ADAP15 = TON_LOCAL_NOCLIP + ['--adaptive-clip', '1.5']
DEF_COMBO = TON_LOCAL_NOCLIP + ['--adaptive-clip', '1.5', '--weight-cap', '1']
THREE_DEFS = (DEF_WCAP1, DEF_ADAP15, DEF_COMBO)


def _dedup_jobs(jobs):
    seen, out = set(), []
    for j in jobs:
        k = tuple(j)
        if k not in seen:
            seen.add(k)
            out.append(j)
    return out


def block1_defenses_scale(seeds, out='IOT_results'):
    """Block 1: Task 2 defense scaling (N in {5, 20}), combined wcap-1 + adap-1.5 at N=10, sign-flip check, and
    dir0.1 heterogeneity check across 5 seeds. Includes the missing undefended N=10 dir0.1 MR s/T=0.5 baseline."""
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--algorithm', 'rffl', '--seed', str(seed), '--out', out]
        # 1. N in {5, 20} x {iid, dir0.5} at alpha_rep=0.95: clean, MR s/T in {0, 0.5}, SF s/T=0.5
        for N in (5, 20):
            for part in ('iid', '0.5'):
                for cfg in THREE_DEFS:
                    cb = ['--N', str(N), *PARTITIONS[part], *cfg, '--alpha-rep', '0.95', *base]
                    jobs.append(cb)
                    for frac in ('0', '0.5'):
                        jobs.append([*cb, '--attack', 'model-replacement', '--switch-frac', frac,
                                     '--attack-mode', 'continuous'])
                    jobs.append([*cb, '--attack', 'sign-flip', '--switch-frac', '0.5',
                                 '--attack-mode', 'continuous'])
        # 2. N = 10 combined wcap-1 + adap-1.5
        for part in ('iid', '0.5'):
            cb = ['--N', '10', *PARTITIONS[part], *DEF_COMBO, '--alpha-rep', '0.95', *base]
            jobs.append(cb)
            for frac in ('0', '0.5'):
                jobs.append([*cb, '--attack', 'model-replacement', '--switch-frac', frac,
                             '--attack-mode', 'continuous'])
        # N = 10 dir0.5 alpha_rep=0.5 combined clean + runaway MR s/T=0.5
        cb_run = ['--N', '10', *PARTITIONS['0.5'], *DEF_COMBO, '--alpha-rep', '0.5', *base]
        jobs.append(cb_run)
        jobs.append([*cb_run, '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        # 3. N = 10 continuous sign-flip at s/T=0.5 across {iid, dir0.5} at alpha_rep=0.95
        for part in ('iid', '0.5'):
            for cfg in THREE_DEFS:
                jobs.append(['--N', '10', *PARTITIONS[part], *cfg, '--alpha-rep', '0.95',
                             '--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
        # 4. dir0.1 heterogeneity check at alpha_rep=0.95: clean for N in {5, 10, 20}; MR s/T=0.5 for N=10 (+baseline)
        for N in (5, 10, 20):
            for cfg in THREE_DEFS:
                jobs.append(['--N', str(N), *PARTITIONS['0.1'], *cfg, '--alpha-rep', '0.95', *base])
        for cfg in (TON_LOCAL, *THREE_DEFS):
            jobs.append(['--N', '10', *PARTITIONS['0.1'], *cfg, '--alpha-rep', '0.95',
                         '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
    return _dedup_jobs(jobs)


def block2_rffl_aggonly(seeds, out='IOT_results'):
    """Block 2: RFFL aggregation-only ablation (rffl-agg) on TON-IoT across 5 seeds.
    Includes the missing undefended full-RFFL N=10 dir0.1 sign-flip s/T=0.5 reference."""
    jobs = []
    for seed in seeds:
        base_agg = ['--dataset', 'ton-iot', '--algorithm', 'rffl-agg', '--seed', str(seed), '--out', out]
        # 1. N in {5, 10, 20} x {iid, dir0.5} at alpha_rep=0.95: clean + MR s/T in {0, 0.5}
        for N in (5, 10, 20):
            for part in ('iid', '0.5'):
                cb = ['--N', str(N), *PARTITIONS[part], *TON_LOCAL, '--alpha-rep', '0.95', *base_agg]
                jobs.append(cb)
                for frac in ('0', '0.5'):
                    jobs.append([*cb, '--attack', 'model-replacement', '--switch-frac', frac,
                                 '--attack-mode', 'continuous'])
        # 2. N = 10 across {iid, dir0.5, dir0.1} at alpha_rep=0.95: clean + SF s/T=0.5 + LF s/T=0.5
        for part in ('iid', '0.5', '0.1'):
            cb = ['--N', '10', *PARTITIONS[part], *TON_LOCAL, '--alpha-rep', '0.95', *base_agg]
            jobs.append(cb)
            for atk in ('sign-flip', 'lf-target'):
                jobs.append([*cb, '--attack', atk, '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        # Missing full-RFFL reference for N=10 dir0.1 sign-flip s/T=0.5 (clean & LF already exist from Tier 1)
        jobs.append(['--dataset', 'ton-iot', '--algorithm', 'rffl', '--N', '10', *PARTITIONS['0.1'],
                     *TON_LOCAL, '--alpha-rep', '0.95', '--attack', 'sign-flip', '--switch-frac', '0.5',
                     '--attack-mode', 'continuous', '--seed', str(seed), '--out', out])
        # 3. N = 10 dir0.5 alpha_rep=0.5 runaway cell (clean + MR s/T=0.5)
        cb_run = ['--N', '10', *PARTITIONS['0.5'], *TON_LOCAL, '--alpha-rep', '0.5', *base_agg]
        jobs.append(cb_run)
        jobs.append([*cb_run, '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'])
        # 4. adap-1.5 and wcap-1 on N=10 dir0.5 alpha_rep=0.95 (clean + MR s/T=0.5)
        for cfg in (DEF_ADAP15, DEF_WCAP1):
            cb_d = ['--N', '10', *PARTITIONS['0.5'], *cfg, '--alpha-rep', '0.95', *base_agg]
            jobs.append(cb_d)
            jobs.append([*cb_d, '--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'])
    return _dedup_jobs(jobs)


def block4_ton_srcip(seeds, out='IOT_results'):
    """Block 4: Naturalistic source-IP partition on TON-IoT (N=9 retained clients with >=500 rows & >=2 classes).
    All 7 methods use --root-size 100 --root-mode stratified so client pools and attacker IDs match identically."""
    methods = [
        ('fedavg-local', TON_LOCAL),
        ('rffl', TON_LOCAL + ['--alpha-rep', '0.95']),
        ('rffl', DEF_ADAP15 + ['--alpha-rep', '0.95']),
        ('rffl', DEF_WCAP1 + ['--alpha-rep', '0.95']),
        ('rffl', DEF_COMBO + ['--alpha-rep', '0.95']),
        ('rffl-agg', TON_LOCAL + ['--alpha-rep', '0.95']),
        ('fltrust-local', TON_LOCAL_NOCLIP),
    ]
    conditions = [
        [],
        ['--attack', 'model-replacement', '--switch-frac', '0', '--attack-mode', 'continuous'],
        ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
    ]
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '9', '--partition', 'src-ip',
                '--root-size', '100', '--root-mode', 'stratified', '--seed', str(seed), '--out', out]
        for cond in conditions:
            for alg, h in methods:
                jobs.append(['--algorithm', alg, *h, *cond, *base])
    return _dedup_jobs(jobs)


def block5_fltrust_scale_multi(seeds, out='IOT_results'):
    """Block 5: Harmonized fltrust-local (E=1, T=60, drop-last) scaling to N in {5, 20} x {iid, dir0.5} & N=10 dir0.1,
    plus supplementary 20% multi-attacker check at k=2 of 10 and k=4 of 20 on dir0.5 (alpha_rep=0.95)."""
    ft_e1 = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    ft_conds = [
        [],
        ['--attack', 'model-replacement', '--switch-frac', '0', '--attack-mode', 'continuous'],
        ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
    ]
    scale_cells = [(5, 'iid'), (5, '0.5'), (20, 'iid'), (20, '0.5'), (10, '0.1')]
    multi_methods = [
        ('rffl', TON_LOCAL + ['--alpha-rep', '0.95']),
        ('rffl', DEF_ADAP15 + ['--alpha-rep', '0.95']),
        ('rffl', DEF_WCAP1 + ['--alpha-rep', '0.95']),
        ('rffl', DEF_COMBO + ['--alpha-rep', '0.95']),
        ('fltrust-local', ft_e1),
    ]
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--seed', str(seed), '--out', out]
        # 1. Matched clean fedavg-local references (already exist on disk -> auto-skipped, listed to guarantee coverage)
        for N, part in scale_cells:
            jobs.append(['--algorithm', 'fedavg-local', '--N', str(N), *PARTITIONS[part], *TON_LOCAL, *base])
        # 2. Harmonized fltrust-local E=1 scaling across 5 cells x 5 conditions
        for N, part in scale_cells:
            for cond in ft_conds:
                jobs.append(['--algorithm', 'fltrust-local', '--N', str(N), *PARTITIONS[part], *ft_e1, *cond, *base])
        # 3. Supplementary 20% multi-attacker check: k=2 of 10 and k=4 of 20 on dir0.5, MR & SF at s/T=0.5
        for N, k in ((10, 2), (20, 4)):
            for atk in ('model-replacement', 'sign-flip'):
                for alg, h in multi_methods:
                    jobs.append(['--algorithm', alg, '--N', str(N), *PARTITIONS['0.5'], *h,
                                 '--attack', atk, '--n-attackers', str(k), '--switch-frac', '0.5',
                                 '--attack-mode', 'continuous', *base])
    return _dedup_jobs(jobs)


GRIDS['block1-defenses-scale'] = block1_defenses_scale
GRIDS['block2-rffl-aggonly'] = block2_rffl_aggonly
GRIDS['block4-ton-srcip'] = block4_ton_srcip
GRIDS['block5-fltrust-scale-multi'] = block5_fltrust_scale_multi


def block6_robust_baselines(seeds, out='IOT_results'):
    """Extended non-trust robust baselines (coord-median, trimmed-mean, multi-krum) on TON-IoT local-epoch protocol
    (E=1, T=60, lr=0.5, lr_decay=0.977, B=32) across 5 seeds:
      - Single-attacker suite (300 runs): N=10 {iid, dir0.5, dir0.1} (root=100 balanced) & N=9 src-ip (root=100
        stratified) x {clean, MR s/T=0, MR s/T=0.5, SF s/T=0.5, LF s/T=0.5} x {coord-median, trimmed-mean trim_k=1,
        multi-krum f=1 m=N-1}.
      - Multi-attacker suite (40 runs): N=10 dir0.5 matched clean for trim_k=2 & f=2 (10 runs) + k=2/10 under
        MR s/T=0.5 & SF s/T=0.5 across coord-median, trimmed-mean trim_k=2, multi-krum f=2 m=8 (30 runs).
    Total: 340 runs over seeds 1-5."""
    loc = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    single_conds = [
        [],
        ['--attack', 'model-replacement', '--switch-frac', '0', '--attack-mode', 'continuous'],
        ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
    ]
    single_parts = [
        ('10', PARTITIONS['iid'], []),
        ('10', PARTITIONS['0.5'], []),
        ('10', PARTITIONS['0.1'], []),
        ('9', ['--partition', 'src-ip'], ['--root-size', '100', '--root-mode', 'stratified']),
    ]
    single_algs = [
        ('coord-median', []),
        ('trimmed-mean', ['--trim-k', '1']),
        ('multi-krum', ['--krum-f', '1']),
    ]
    multi_algs = [
        ('coord-median', []),
        ('trimmed-mean', ['--trim-k', '2']),
        ('multi-krum', ['--krum-f', '2']),
    ]
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--seed', str(seed), '--out', out]
        # 1. Single-attacker suite (60 runs/seed -> 300 runs)
        for N, pargs, rargs in single_parts:
            for cond in single_conds:
                for alg, aargs in single_algs:
                    jobs.append(['--algorithm', alg, '--N', N, *pargs, *loc, *aargs, *rargs, *cond, *base])
        # 2. Multi-attacker matched clean runs for trim_k=2 and f=2 on N=10 dir0.5 (2 runs/seed -> 10 runs)
        for alg, aargs in (('trimmed-mean', ['--trim-k', '2']), ('multi-krum', ['--krum-f', '2'])):
            jobs.append(['--algorithm', alg, '--N', '10', *PARTITIONS['0.5'], *loc, *aargs, *base])
        # 3. Multi-attacker k=2/10 MR & SF s/T=0.5 on N=10 dir0.5 (6 runs/seed -> 30 runs)
        for atk in ('model-replacement', 'sign-flip'):
            for alg, aargs in multi_algs:
                jobs.append(['--algorithm', alg, '--N', '10', *PARTITIONS['0.5'], *loc, *aargs,
                             '--attack', atk, '--n-attackers', '2', '--switch-frac', '0.5',
                             '--attack-mode', 'continuous', *base])
    return _dedup_jobs(jobs)


GRIDS['block6-robust-baselines'] = block6_robust_baselines


def block6_gapfill_misspec(seeds, out='IOT_results'):
    """75-run polish pass on TON-IoT (E=1, T=60, lr=0.5, lr_decay=0.977, B=32, seeds 1-5):
      1. Fill all 11 '-' cells (55 runs) in block6_robust_comparison:
         - fedavg-local: N10 dir0.1 {MR s=0, MR s=0.5, SF s=0.5}; N10 dir0.5 k=2 {MR s=0.5, SF s=0.5} (25)
         - rffl: N10 dir0.1 MR s=0 (5)
         - rffl+combo (wcap-1+adap-1.5): N10 iid LF s=0.5; N10 dir0.5 LF s=0.5; N10 dir0.1 {MR s=0, SF s=0.5, LF s=0.5} (25)
      2. Budget misspecification check (no oracle f, 20 runs):
         - N10 dir0.5 k=2 {MR s=0.5, SF s=0.5} with trimmed-mean trim_k=1 and multi-krum f=1 (m=9).
    """
    loc = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', '--seed', str(seed), '--out', out]
        # 1a. fedavg-local missing cells
        for atk, frac in (('model-replacement', '0'), ('model-replacement', '0.5'), ('sign-flip', '0.5')):
            jobs.append(['--algorithm', 'fedavg-local', *PARTITIONS['0.1'], *TON_LOCAL,
                         '--attack', atk, '--switch-frac', frac, '--attack-mode', 'continuous', *base])
        for atk in ('model-replacement', 'sign-flip'):
            jobs.append(['--algorithm', 'fedavg-local', *PARTITIONS['0.5'], *TON_LOCAL,
                         '--attack', atk, '--n-attackers', '2', '--switch-frac', '0.5',
                         '--attack-mode', 'continuous', *base])
        # 1b. rffl missing cell
        jobs.append(['--algorithm', 'rffl', *PARTITIONS['0.1'], *TON_LOCAL, '--alpha-rep', '0.95',
                     '--attack', 'model-replacement', '--switch-frac', '0', '--attack-mode', 'continuous', *base])
        # 1c. rffl+combo missing cells
        for part in ('iid', '0.5'):
            jobs.append(['--algorithm', 'rffl', *PARTITIONS[part], *DEF_COMBO, '--alpha-rep', '0.95',
                         '--attack', 'lf-target', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
        for atk, frac in (('model-replacement', '0'), ('sign-flip', '0.5'), ('lf-target', '0.5')):
            jobs.append(['--algorithm', 'rffl', *PARTITIONS['0.1'], *DEF_COMBO, '--alpha-rep', '0.95',
                         '--attack', atk, '--switch-frac', frac, '--attack-mode', 'continuous', *base])
        # 2. Budget misspecification check (k=2 attackers, server assumes f=1 / trim_k=1)
        for atk in ('model-replacement', 'sign-flip'):
            jobs.append(['--algorithm', 'trimmed-mean', '--trim-k', '1', *PARTITIONS['0.5'], *loc,
                         '--attack', atk, '--n-attackers', '2', '--switch-frac', '0.5',
                         '--attack-mode', 'continuous', *base])
            jobs.append(['--algorithm', 'multi-krum', '--krum-f', '1', *PARTITIONS['0.5'], *loc,
                         '--attack', atk, '--n-attackers', '2', '--switch-frac', '0.5',
                         '--attack-mode', 'continuous', *base])
    return _dedup_jobs(jobs)


GRIDS['block6-gapfill-misspec'] = block6_gapfill_misspec


# ---- Block 7: Weight-cap differentiation, uniform weighting & defense-aware adaptive attackers ----
BLOCK7B_FROZEN_ALPHA = '0.25'  # frozen from seed-0 sweep (block7b-seed0-blend): unique aRem=0 on wcap-1 & strongest BA drop


def block7a_wcap_unif(seeds, out='IOT_results'):
    """Block 7a (170 new runs over seeds 1-5): weight-cap differentiation & uniform weighting under adap-1.5 on N=10
    TON-IoT (E=1, T=60, lr=0.5, lr_decay=0.977, B=32):
      - (b) rffl + wcap-1.5 + adap-1.5: 9 cells x 5 = 45 runs
      - (c) rffl + wcap-2 + adap-1.5:   9 cells x 5 = 45 runs
      - (d) fedavg-local --uniform-weights + adap-1.5: 7 stateless cells x 5 = 35 runs
      - (e) rffl-agg + wcap-1 + adap-1.5: 9 cells x 5 = 45 runs
    Arm (a) rffl + wcap-1 + adap-1.5 (45 runs) already exists on disk and is reused directly.
    """
    loc_adap = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--adaptive-clip', '1.5', '--eval-every', '1']
    # (part_key, alpha_rep, attack_args)
    rffl_cells = [
        ('iid', '0.95', []),
        ('iid', '0.95', ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('iid', '0.95', ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', '0.95', []),
        ('0.5', '0.95', ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', '0.95', ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', '0.5',  []),
        ('0.5', '0.5',  ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', '0.95', ['--attack', 'model-replacement', '--n-attackers', '2', '--switch-frac', '0.5',
                         '--attack-mode', 'continuous']),
    ]
    fedavg_cells = [
        ('iid', []),
        ('iid', ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('iid', ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', []),
        ('0.5', ['--attack', 'model-replacement', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', ['--attack', 'sign-flip', '--switch-frac', '0.5', '--attack-mode', 'continuous']),
        ('0.5', ['--attack', 'model-replacement', '--n-attackers', '2', '--switch-frac', '0.5',
                 '--attack-mode', 'continuous']),
    ]
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', '--seed', str(seed), '--out', out]
        for part, arep, atk in rffl_cells:
            for alg, extra in (
                ('rffl', ['--alpha-rep', arep, '--weight-cap', '1.5']),
                ('rffl', ['--alpha-rep', arep, '--weight-cap', '2']),
                ('rffl-agg', ['--alpha-rep', arep, '--weight-cap', '1']),
            ):
                jobs.append(['--algorithm', alg, *PARTITIONS[part], *loc_adap, *extra, *atk, *base])
        for part, atk in fedavg_cells:
            jobs.append(['--algorithm', 'fedavg-local', *PARTITIONS[part], *loc_adap, '--uniform-weights', *atk, *base])
    return _dedup_jobs(jobs)


def block7b_seed0_blend(seeds=(0,), out='IOT_results'):
    """Seed-0 tuning sweep for anti-agg-blend alpha_blend in {0.25, 0.40, 0.50, 0.65, 0.80} on N=10 dir0.5 alpha_rep=0.95
    k=1 against rffl + wcap-1 + adap-1.5 and rffl + wcap-1.5 + adap-1.5 (2 clean + 10 attacked = 12 runs, seed 0 only)."""
    if tuple(seeds) != (0,):
        raise ValueError('block7b-seed0-blend is strictly for tuning seed 0 only')
    loc_adap = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--adaptive-clip', '1.5', '--eval-every', '1']
    base = ['--dataset', 'ton-iot', '--N', '10', *PARTITIONS['0.5'], '--seed', '0', '--out', out]
    jobs = []
    for wcap in ('1', '1.5'):
        arm = ['--algorithm', 'rffl', *loc_adap, '--alpha-rep', '0.95', '--weight-cap', wcap]
        jobs.append([*arm, *base])
        for alpha in ('0.25', '0.4', '0.5', '0.65', '0.8'):
            jobs.append([*arm, '--attack', 'anti-agg-blend', '--blend-alpha', alpha, '--adapt-lam', '1.5',
                         '--n-attackers', '1', '--switch-frac', '0.5', '--attack-mode', 'continuous', *base])
    return _dedup_jobs(jobs)


def block7b_adaptive(seeds, out='IOT_results', blend_alpha=None):
    """Block 7b (230 reporting runs over seeds 1-5): defense-aware adaptive attackers (mr-subclip & anti-agg-blend with
    frozen seed-0 blend_alpha) on N=10 dir0.5 TON-IoT (E=1, T=60, lr=0.5, lr_decay=0.977, B=32, s/T=0.5 continuous):
      - RFFL arms (5): no defense, adap-1.5 only, wcap-{1, 1.5, 2} + adap-1.5 across 3 scenarios
        (arep=0.95 k=1, arep=0.95 k=2, arep=0.5 k=1) x 2 attackers x 5 seeds = 150 runs.
      - fedavg-local --uniform-weights + adap-1.5 across k in {1, 2} x 2 attackers x 5 seeds = 20 runs.
      - Reference baselines (fltrust-local E=1, trimmed-mean trim_k=k, multi-krum f=k m=N-k) across
        k in {1, 2} x 2 attackers x 5 seeds = 60 runs.
    """
    alpha = BLOCK7B_FROZEN_ALPHA if blend_alpha is None else str(blend_alpha)
    loc_adap = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--adaptive-clip', '1.5', '--eval-every', '1']
    loc_plain = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    attack_specs = [
        ['--attack', 'mr-subclip', '--adapt-lam', '1.5', '--switch-frac', '0.5', '--attack-mode', 'continuous'],
        ['--attack', 'anti-agg-blend', '--blend-alpha', alpha, '--adapt-lam', '1.5',
         '--switch-frac', '0.5', '--attack-mode', 'continuous'],
    ]
    rffl_scenarios = [('0.95', '1'), ('0.95', '2'), ('0.5', '1')]
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', *PARTITIONS['0.5'], '--seed', str(seed), '--out', out]
        for arep, k in rffl_scenarios:
            rffl_arms = [
                [*TON_LOCAL, '--alpha-rep', arep],
                [*loc_adap, '--alpha-rep', arep],
                [*loc_adap, '--alpha-rep', arep, '--weight-cap', '1'],
                [*loc_adap, '--alpha-rep', arep, '--weight-cap', '1.5'],
                [*loc_adap, '--alpha-rep', arep, '--weight-cap', '2'],
            ]
            for atk in attack_specs:
                for arm in rffl_arms:
                    jobs.append(['--algorithm', 'rffl', *arm, *atk, '--n-attackers', k, *base])
        for k in ('1', '2'):
            for atk in attack_specs:
                jobs.append(['--algorithm', 'fedavg-local', *loc_adap, '--uniform-weights',
                             *atk, '--n-attackers', k, *base])
                jobs.append(['--algorithm', 'fltrust-local', *loc_plain, *atk, '--n-attackers', k, *base])
                jobs.append(['--algorithm', 'trimmed-mean', '--trim-k', k, *loc_plain, *atk, '--n-attackers', k, *base])
                jobs.append(['--algorithm', 'multi-krum', '--krum-f', k, *loc_plain, *atk, '--n-attackers', k, *base])
    return _dedup_jobs(jobs)


def block8_minmax(seeds, out='IOT_results', dev_type='unit_vec'):
    """Block 8 (70 runs over seeds 1-5): AGR-agnostic Min-Max attack (Shejwalkar & Houmansadr, NDSS 2021) on
    N=10 dir0.5 TON-IoT (E=1, T=60, lr=0.5, lr_decay=0.977, B=32, alpha_rep=0.95, s/T=0.5 continuous, k in {1, 2}):
      7 arms x 2 attacker counts x 5 seeds = 70 runs:
        - rffl (no defense; static clip 3.0675; automatic counterfactual cos logging)
        - rffl + wcap-1 + adap-1.5 (automatic counterfactual cos logging)
        - rffl + wcap-1.5 + adap-1.5 (automatic counterfactual cos logging)
        - fedavg-unif + adap-1.5
        - fltrust-local E=1
        - trimmed-mean (trim_k = k)
        - multi-krum (f = k, m = N - k)
    """
    loc_adap = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--adaptive-clip', '1.5', '--eval-every', '1']
    loc_plain = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    atk = ['--attack', 'min-max', '--minmax-dev', str(dev_type), '--switch-frac', '0.5', '--attack-mode', 'continuous']
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', *PARTITIONS['0.5'], '--seed', str(seed), '--out', out]
        for k in ('1', '2'):
            jobs.append(['--algorithm', 'rffl', *TON_LOCAL, '--alpha-rep', '0.95', *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'rffl', *loc_adap, '--alpha-rep', '0.95', '--weight-cap', '1',
                         *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'rffl', *loc_adap, '--alpha-rep', '0.95', '--weight-cap', '1.5',
                         *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'fedavg-local', *loc_adap, '--uniform-weights',
                         *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'fltrust-local', *loc_plain, *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'trimmed-mean', '--trim-k', k, *loc_plain, *atk, '--n-attackers', k, *base])
            jobs.append(['--algorithm', 'multi-krum', '--krum-f', k, *loc_plain, *atk, '--n-attackers', k, *base])
    return _dedup_jobs(jobs)


def block9_clean_dropout(seeds, out='IOT_results'):
    """Block 9: Attacker-excluded clean control (15 runs, predeclared in docs/attacker_excluded_control.md).

    N=10 dir0.5 TON-IoT (E=1, T=60, lr=0.5, lr_decay=0.977, B=32, s/T=0.5 continuous, k=1, reporting seeds 1..5):
      3 arms x 5 seeds = 15 runs:
        - rffl (no defense; static clip 3.0675, alpha_rep=0.95)
        - fedavg-local --uniform-weights --adaptive-clip 1.5 (UA+AC)
        - trimmed-mean --trim-k 1
    At onset round t=30, excludes the exact same client ID selected as attacker in Block 8 (seeds 1..5 -> c6, c5, c8,
    c2, c7) without sending any malicious update, separating passive data loss from active poisoning.
    """
    loc_adap = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--adaptive-clip', '1.5', '--eval-every', '1']
    loc_plain = ['--lr', '0.5', '--E', '1', '--rounds', '60', '--eval-every', '1']
    ctrl = ['--attack', 'clean-dropout', '--n-attackers', '1', '--switch-frac', '0.5', '--attack-mode', 'continuous']
    jobs = []
    for seed in seeds:
        base = ['--dataset', 'ton-iot', '--N', '10', *PARTITIONS['0.5'], '--seed', str(seed), '--out', out]
        jobs.append(['--algorithm', 'rffl', *TON_LOCAL, '--alpha-rep', '0.95', *ctrl, *base])
        jobs.append(['--algorithm', 'fedavg-local', *loc_adap, '--uniform-weights', *ctrl, *base])
        jobs.append(['--algorithm', 'trimmed-mean', '--trim-k', '1', *loc_plain, *ctrl, *base])
    return _dedup_jobs(jobs)


GRIDS['block7a-wcap-unif'] = block7a_wcap_unif
GRIDS['block7b-seed0-blend'] = block7b_seed0_blend
GRIDS['block7b-adaptive'] = block7b_adaptive
GRIDS['block8-minmax'] = block8_minmax
GRIDS['block9-clean-dropout'] = block9_clean_dropout
