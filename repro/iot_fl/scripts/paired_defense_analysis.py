"""Paired per-seed defense comparison analysis for RFFL (wcap-1 + adap-1.5 vs. baseline, wcap-1, adap-1.5).

    .venv/bin/python scripts/paired_defense_analysis.py ../../logs

Primary reporting is per-configuration paired tables (exact per-seed deltas across reporting seeds 1..5,
median, mean, [min, max], and seed win count out of 5).

When pooling across M configurations (each with 5 paired reporting seeds), the script computes BOTH:
  1. Legacy flat i.i.d. bootstrap (resampling all 5*M runs uniformly as if independent; shown for comparison).
  2. Cluster-aware two-stage hierarchical bootstrap (resampling M configurations with replacement, then
     resampling 5 seeds with replacement within each sampled configuration), which respects within-configuration
     clustering across seeds.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass' / 'rffl'
SEEDS = (1, 2, 3, 4, 5)

# (scope, part_dir, arep, cond_label, threat_dir)
CELLS = [
    # In-sample screening (Task 2, N=10 TON-IoT)
    ('in_sample_N10', 'N10_iid',    '0.95', 'clean',           'none'),
    ('in_sample_N10', 'N10_dir0.5', '0.95', 'clean',           'none'),
    ('in_sample_N10', 'N10_dir0.5', '0.5',  'clean',           'none'),
    ('in_sample_N10', 'N10_iid',    '0.95', 'MR_s0',           'mr-ddos_g10_k1_s0_cont'),
    ('in_sample_N10', 'N10_iid',    '0.95', 'MR_s0.5',         'mr-ddos_g10_k1_s0.5_cont'),
    ('in_sample_N10', 'N10_dir0.5', '0.95', 'MR_s0',           'mr-ddos_g10_k1_s0_cont'),
    ('in_sample_N10', 'N10_dir0.5', '0.95', 'MR_s0.5',         'mr-ddos_g10_k1_s0.5_cont'),
    ('in_sample_N10', 'N10_dir0.5', '0.5',  'MR_s0.5_runaway', 'mr-ddos_g10_k1_s0.5_cont'),
    # Out-of-sample N=5
    ('oos_N5',        'N5_iid',     '0.95', 'clean',           'none'),
    ('oos_N5',        'N5_dir0.5',  '0.95', 'clean',           'none'),
    ('oos_N5',        'N5_iid',     '0.95', 'MR_s0',           'mr-ddos_g5_k1_s0_cont'),
    ('oos_N5',        'N5_iid',     '0.95', 'MR_s0.5',         'mr-ddos_g5_k1_s0.5_cont'),
    ('oos_N5',        'N5_dir0.5',  '0.95', 'MR_s0',           'mr-ddos_g5_k1_s0_cont'),
    ('oos_N5',        'N5_dir0.5',  '0.95', 'MR_s0.5',         'mr-ddos_g5_k1_s0.5_cont'),
    ('oos_N5',        'N5_iid',     '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    ('oos_N5',        'N5_dir0.5',  '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    # Out-of-sample N=10 sign-flip
    ('oos_N10_SF',    'N10_iid',    '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    ('oos_N10_SF',    'N10_dir0.5', '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    # Out-of-sample N=20
    ('oos_N20',       'N20_iid',    '0.95', 'clean',           'none'),
    ('oos_N20',       'N20_dir0.5', '0.95', 'clean',           'none'),
    ('oos_N20',       'N20_iid',    '0.95', 'MR_s0',           'mr-ddos_g20_k1_s0_cont'),
    ('oos_N20',       'N20_iid',    '0.95', 'MR_s0.5',         'mr-ddos_g20_k1_s0.5_cont'),
    ('oos_N20',       'N20_dir0.5', '0.95', 'MR_s0',           'mr-ddos_g20_k1_s0_cont'),
    ('oos_N20',       'N20_dir0.5', '0.95', 'MR_s0.5',         'mr-ddos_g20_k1_s0.5_cont'),
    ('oos_N20',       'N20_iid',    '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    ('oos_N20',       'N20_dir0.5', '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    # Out-of-sample dir0.1 heterogeneity
    ('oos_dir0.1',    'N5_dir0.1',  '0.95', 'clean',           'none'),
    ('oos_dir0.1',    'N10_dir0.1', '0.95', 'clean',           'none'),
    ('oos_dir0.1',    'N20_dir0.1', '0.95', 'clean',           'none'),
    ('oos_dir0.1',    'N10_dir0.1', '0.95', 'MR_s0.5',         'mr-ddos_g10_k1_s0.5_cont'),
    # Out-of-sample naturalistic src-ip (N=9)
    ('oos_srcip',     'N9_srcip',   '0.95', 'clean',           'none'),
    ('oos_srcip',     'N9_srcip',   '0.95', 'MR_s0',           'mr-ddos_g9_k1_s0_cont'),
    ('oos_srcip',     'N9_srcip',   '0.95', 'MR_s0.5',         'mr-ddos_g9_k1_s0.5_cont'),
    ('oos_srcip',     'N9_srcip',   '0.95', 'SF_s0.5',         'sf-l1_k1_s0.5_cont'),
    ('oos_srcip',     'N9_srcip',   '0.95', 'LF_s0.5',         'lf-ddos_k1_s0.5_cont'),
    # Out-of-sample 20% multi-attacker
    ('oos_multi20',   'N10_dir0.5', '0.95', 'MR_k2_s0.5',      'mr-ddos_g10_k2_s0.5_cont'),
    ('oos_multi20',   'N10_dir0.5', '0.95', 'SF_k2_s0.5',      'sf-l1_k2_s0.5_cont'),
    ('oos_multi20',   'N20_dir0.5', '0.95', 'MR_k4_s0.5',      'mr-ddos_g20_k4_s0.5_cont'),
    ('oos_multi20',   'N20_dir0.5', '0.95', 'SF_k4_s0.5',      'sf-l1_k4_s0.5_cont'),
]

HYPER_TEMPLATES = {
    'baseline': 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}',
    'wcap-1':   'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap1',
    'adap-1.5': 'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}',
    'combo':    'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}_wcap1',
}

COMPARISONS = [
    ('combo_vs_baseline', 'baseline'),
    ('combo_vs_wcap-1',   'wcap-1'),
    ('combo_vs_adap-1.5', 'adap-1.5'),
]


def load_run_metrics(threat, part, arep, defense, seed):
    hyper = HYPER_TEMPLATES[defense].format(arep=arep)
    d = BASE / threat / part / hyper / f'seed{seed}'
    if defense == 'baseline' and not (d / 'summary.json').exists() and threat.startswith('mr-'):
        d_cf = BASE / threat / part / (hyper + '_cfdiag') / f'seed{seed}'
        if (d_cf / 'summary.json').exists():
            d = d_cf
    sm_path = d / 'summary.json'
    st_path = d / 'settings.json'
    if not sm_path.exists():
        raise FileNotFoundError(f'Missing summary.json: {sm_path}')
    sm = json.loads(sm_path.read_text())
    st = json.loads(st_path.read_text())
    ba = float(sm['final']['test']['balanced_accuracy'])
    mal_ids = set(
        (sm.get('attack') or {}).get('attackers')
        or (st.get('attack_info') or {}).get('malicious_ids')
        or []
    )
    rem = sm.get('rffl_removal_rounds') or {}
    hrem = sum(1 for cid in rem.keys() if int(cid) not in mal_ids)
    return ba, int(hrem)


def iid_bootstrap_ci(vals, n_boot=10000, seed=42):
    """Flat i.i.d. nonparametric percentile bootstrap CI for the mean."""
    arr = np.asarray(vals, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_bootstrap_ci(mat, n_boot=10000, seed=42):
    """Two-stage cluster-aware hierarchical bootstrap CI for the pooled mean.

    mat has shape (M_configs, K_seeds). Each replicate:
      1. Draws M_configs cluster indices with replacement from {0, ..., M-1}.
      2. Within each drawn cluster, draws K_seeds seed indices with replacement from {0, ..., K-1}.
      3. Computes the mean across the M * K resampled observations.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D matrix (M_configs, K_seeds), got shape {arr.shape}')
    m, k = arr.shape
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, m, size=(n_boot, m, 1))
    s_idx = rng.integers(0, k, size=(n_boot, m, k))
    drawn = arr[c_idx, s_idx]
    means = drawn.mean(axis=(1, 2))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def build_tables(n_boot=10000, boot_seed=42):
    cell_rows = []
    for scope, part, arep, cond, threat in CELLS:
        raw = {}
        for dname in ('baseline', 'wcap-1', 'adap-1.5', 'combo'):
            raw[dname] = [load_run_metrics(threat, part, arep, dname, s) for s in SEEDS]
        combo_ba = np.array([x[0] for x in raw['combo']], dtype=np.float64)
        combo_hr = np.array([x[1] for x in raw['combo']], dtype=np.int64)
        for cname, ref in COMPARISONS:
            ref_ba = np.array([x[0] for x in raw[ref]], dtype=np.float64)
            ref_hr = np.array([x[1] for x in raw[ref]], dtype=np.int64)
            dba = combo_ba - ref_ba
            dhr = combo_hr - ref_hr
            ba_lo, ba_hi = iid_bootstrap_ci(dba, n_boot=n_boot, seed=boot_seed)
            hr_lo, hr_hi = iid_bootstrap_ci(dhr, n_boot=n_boot, seed=boot_seed)
            cell_rows.append({
                'scope': scope,
                'part': part,
                'arep': float(arep),
                'cond': cond,
                'comparison': cname,
                'ba_s1': float(dba[0]), 'ba_s2': float(dba[1]), 'ba_s3': float(dba[2]),
                'ba_s4': float(dba[3]), 'ba_s5': float(dba[4]),
                'ba_median': float(np.median(dba)),
                'ba_min': float(np.min(dba)),
                'ba_max': float(np.max(dba)),
                'ba_wins': int(np.sum(dba > 0)),
                'ba_ties': int(np.sum(dba == 0)),
                'ba_mean': float(np.mean(dba)),
                'ba_ci_lo': ba_lo,
                'ba_ci_hi': ba_hi,
                'hrem_s1': int(dhr[0]), 'hrem_s2': int(dhr[1]), 'hrem_s3': int(dhr[2]),
                'hrem_s4': int(dhr[3]), 'hrem_s5': int(dhr[4]),
                'hrem_median': float(np.median(dhr)),
                'hrem_min': int(np.min(dhr)),
                'hrem_max': int(np.max(dhr)),
                'hrem_wins': int(np.sum(dhr < 0)),
                'hrem_ties': int(np.sum(dhr == 0)),
                'hrem_mean': float(np.mean(dhr)),
                'hrem_ci_lo': hr_lo,
                'hrem_ci_hi': hr_hi,
            })

    df = pd.DataFrame(cell_rows)

    # Pooled subsets across configurations
    non_collapsed_mr_mask = (
        df['cond'].str.startswith('MR_')
        & (~df['scope'].isin(['oos_dir0.1', 'oos_srcip']))
    )
    oos_mr_mask = (
        non_collapsed_mr_mask
        & (df['scope'] != 'in_sample_N10')
    )
    subsets = [
        ('non_collapsed_mr_all',
         'Non-collapsed MR cells (15 configs = 75 paired runs; in-sample N=10 + OOS N=5,20,multi20)',
         non_collapsed_mr_mask),
        ('non_collapsed_mr_oos',
         'Out-of-sample MR cells only (10 configs = 50 paired runs: N=5, N=20, k=2/10, k=4/20)',
         oos_mr_mask),
    ]

    pooled_rows = []
    ba_cols = [f'ba_s{s}' for s in SEEDS]
    hr_cols = [f'hrem_s{s}' for s in SEEDS]
    for sid, slabel, mask in subsets:
        sub_all = df[mask]
        for cname, _ in COMPARISONS:
            sub = sub_all[sub_all['comparison'] == cname]
            ba_mat = sub[ba_cols].to_numpy(dtype=np.float64)
            hr_mat = sub[hr_cols].to_numpy(dtype=np.float64)
            ba_flat = ba_mat.ravel()
            hr_flat = hr_mat.ravel()

            ba_iid_lo, ba_iid_hi = iid_bootstrap_ci(ba_flat, n_boot=n_boot, seed=boot_seed)
            ba_cls_lo, ba_cls_hi = cluster_bootstrap_ci(ba_mat, n_boot=n_boot, seed=boot_seed)
            hr_iid_lo, hr_iid_hi = iid_bootstrap_ci(hr_flat, n_boot=n_boot, seed=boot_seed)
            hr_cls_lo, hr_cls_hi = cluster_bootstrap_ci(hr_mat, n_boot=n_boot, seed=boot_seed)

            pooled_rows.append({
                'subset_id': sid,
                'subset_label': slabel,
                'comparison': cname,
                'n_configs': int(ba_mat.shape[0]),
                'n_runs': int(ba_flat.size),
                'ba_median': float(np.median(ba_flat)),
                'ba_mean': float(np.mean(ba_flat)),
                'ba_wins': int(np.sum(ba_flat > 0)),
                'ba_config_wins': int(np.sum(sub['ba_mean'] > 0)),
                'ba_iid_ci_lo': ba_iid_lo,
                'ba_iid_ci_hi': ba_iid_hi,
                'ba_cluster_ci_lo': ba_cls_lo,
                'ba_cluster_ci_hi': ba_cls_hi,
                'hrem_median': float(np.median(hr_flat)),
                'hrem_mean': float(np.mean(hr_flat)),
                'hrem_wins': int(np.sum(hr_flat < 0)),
                'hrem_ties': int(np.sum(hr_flat == 0)),
                'hrem_losses': int(np.sum(hr_flat > 0)),
                'hrem_iid_ci_lo': hr_iid_lo,
                'hrem_iid_ci_hi': hr_iid_hi,
                'hrem_cluster_ci_lo': hr_cls_lo,
                'hrem_cluster_ci_hi': hr_cls_hi,
            })

    pooled_df = pd.DataFrame(pooled_rows)
    return df, pooled_df


def format_report(df, pooled_df):
    lines = [
        '=== Paired Per-Seed Defense Comparisons (n = 5 reporting seeds: 1..5) ===',
        'Sign conventions: dBA = BA(combo) - BA(ref) [positive = combo better];',
        '                  dhRem = hRem(combo) - hRem(ref) [negative = combo removes FEWER honest clients = better].',
        'Primary reporting: per-configuration paired tables below (exact per-seed deltas, median, mean, [min, max],',
        'and seed win count out of 5). Within a single configuration (n = 5 seeds), any bootstrap samples from at most',
        '126 unique multisets, so exact per-seed values and win counts are primary.',
        'Pooled CIs across configurations: computed with a two-stage cluster-aware hierarchical bootstrap',
        '(resampling M configurations with replacement, then 5 seeds with replacement within each configuration;',
        '10,000 replicates, seed=42), shown side by side with the legacy flat i.i.d. bootstrap.',
        '',
    ]

    for cname, _ in COMPARISONS:
        sub = df[df['comparison'] == cname]
        lines.append(f'--- {cname.upper()} ({len(sub)} configurations; PRIMARY PER-CONFIGURATION PAIRED TABLE) ---')
        lines.append(
            f'{"scope":<14} {"part":<10} {"ar":>4} {"cond":<15} | '
            f'{"per-seed dBA (pp)":<31} {"med":>6} {"[min,max]":>14} {"win":>3} {"mean":>7} | '
            f'{"per-seed dhRem":<19} {"med":>4} {"[min,max]":>9} {"w/t":>4} {"mean":>6}'
        )
        for _, r in sub.iterrows():
            s_ba = ','.join(f'{100*r[f"ba_s{s}"]:+.1f}' for s in SEEDS)
            s_hr = ','.join(f'{int(r[f"hrem_s{s}"]):+d}' for s in SEEDS)
            lines.append(
                f'{r["scope"]:<14} {r["part"]:<10} {r["arep"]:>4.2g} {r["cond"]:<15} | '
                f'{s_ba:<31} {100*r["ba_median"]:+5.1f}% [{100*r["ba_min"]:+5.1f},{100*r["ba_max"]:+5.1f}] '
                f'{int(r["ba_wins"]):>1d}/5 {100*r["ba_mean"]:+6.1f}% | '
                f'{s_hr:<19} {r["hrem_median"]:+4.1f} [{int(r["hrem_min"]):+3d},{int(r["hrem_max"]):+3d}] '
                f'{int(r["hrem_wins"]):>1d}/{int(r["hrem_ties"]):>1d} {r["hrem_mean"]:+6.2f}'
            )
        lines.append('')

    lines.append('=== POOLED SUMMARIES: LEGACY FLAT I.I.D. VS. CLUSTER-AWARE HIERARCHICAL BOOTSTRAP (95% CI) ===')
    for sid in pooled_df['subset_id'].unique():
        sub = pooled_df[pooled_df['subset_id'] == sid]
        slabel = sub['subset_label'].iloc[0]
        lines.append(f'\n--- {slabel} ---')
        lines.append(
            f'{"comparison":<18} {"M":>2} {"runs":>4} | '
            f'{"dBA med":>8} {"mean":>8} {"wins":>6} {"cfgW":>5} | '
            f'{"OLD i.i.d. 95% CI":>18} {"NEW cluster 95% CI":>19} | '
            f'{"dhRem mean":>10} {"OLD i.i.d. CI":>15} {"NEW cluster CI":>16}'
        )
        for _, r in sub.iterrows():
            old_ba = f'[{100*r["ba_iid_ci_lo"]:+5.2f},{100*r["ba_iid_ci_hi"]:+5.2f}]'
            new_ba = f'[{100*r["ba_cluster_ci_lo"]:+5.2f},{100*r["ba_cluster_ci_hi"]:+5.2f}]'
            old_hr = f'[{r["hrem_iid_ci_lo"]:+5.2f},{r["hrem_iid_ci_hi"]:+5.2f}]'
            new_hr = f'[{r["hrem_cluster_ci_lo"]:+5.2f},{r["hrem_cluster_ci_hi"]:+5.2f}]'
            lines.append(
                f'{r["comparison"]:<18} {int(r["n_configs"]):>2d} {int(r["n_runs"]):>4d} | '
                f'{100*r["ba_median"]:+7.2f}p {100*r["ba_mean"]:+7.2f}p '
                f'{int(r["ba_wins"]):>2d}/{int(r["n_runs"]):<2d} {int(r["ba_config_wins"]):>2d}/{int(r["n_configs"]):<2d} | '
                f'{old_ba:>18} {new_ba:>19} | '
                f'{r["hrem_mean"]:+10.2f} {old_hr:>15} {new_hr:>16}'
            )
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(HERE.parent.parent / 'logs'))
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, pooled_df = build_tables(n_boot=args.n_boot, boot_seed=args.seed)
    df.to_csv(out / 'paired_defense_comparisons.csv', index=False)
    pooled_df.to_csv(out / 'paired_defense_pooled_ci.csv', index=False)
    report = format_report(df, pooled_df)
    (out / 'paired_defense_comparisons.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
