"""Block 7b analysis: Defense-aware white-box adaptive attackers (mr-subclip and anti-agg-blend) on N=10 dir0.5 TON-IoT
(E=1, T=60, lr=0.5, lr_decay=0.977, B=32, s/T=0.5 continuous, reporting seeds 1..5).

    .venv/bin/python scripts/block7b_adaptive_analysis.py ../../logs/block7b_adaptive_analysis

Reports:
  1. Per-arm summary table (5-seed means) per scenario and attacker: BA, dBA vs. matched clean, target ddos recall,
     fixed collapses (vs. clean fedavg-local E=1 - 0.20), empirical attacker clip rate during attack (confirming 0.0%
     on adap-1.5 arms), attacker cosine, attacker weight share, attacker selection rate, aRem, and hRem.
  2. Primary per-configuration paired tables (s1..s5, median, mean, [min, max], wins/5) comparing defended arms against
     undefended RFFL and clipping-only RFFL, followed by two-stage cluster-aware hierarchical bootstrap pooled CIs.
  3. Separate seed-0 alpha_blend tuning log (strictly tuning only, never included in reporting metrics).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import matched_metrics  # noqa: E402
from iot_fl.grids import BLOCK7B_FROZEN_ALPHA  # noqa: E402

SCRIPTS = HERE / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from paired_defense_analysis import cluster_bootstrap_ci, iid_bootstrap_ci  # noqa: E402

BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
PART = 'N10_dir0.5'
SEEDS = (1, 2, 3, 4, 5)
FEDAVG_E1_HYPER = 'lr0.5_b32_E1_T60_clip3.0675'
COLLAPSE_DROP = 0.20


def fedavg_ref_mean():
    vals = []
    for s in SEEDS:
        p = BASE / 'fedavg-local' / 'none' / PART / FEDAVG_E1_HYPER / f'seed{s}' / 'summary.json'
        vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
    return float(np.mean(vals))


def get_arms(arep, k):
    arms = [
        ('rffl-nodef',            'rffl',          f'lr0.5_b32_E1_T60_clip3.0675_arep{arep}'),
        ('rffl+adap1.5',          'rffl',          f'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}'),
        ('rffl+wcap1+adap1.5',    'rffl',          f'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}_wcap1'),
        ('rffl+wcap1.5+adap1.5',  'rffl',          f'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}_wcap1.5'),
        ('rffl+wcap2+adap1.5',    'rffl',          f'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}_wcap2'),
    ]
    if arep == '0.95':
        arms += [
            ('fedavg-unif+adap1.5', 'fedavg-local',  'lr0.5_b32_E1_T60_clip-med1.5_unif'),
            ('fltrust-local-E1',    'fltrust-local', 'lr0.5_b32_E1_T60_root100'),
            (f'trimmed-mean-tk{k}', 'trimmed-mean',  f'lr0.5_b32_E1_T60_tk{k}'),
            (f'multi-krum-f{k}',    'multi-krum',    f'lr0.5_b32_E1_T60_f{k}_m{10 - int(k)}'),
        ]
    return arms


def load_seed_run(alg, threat, hyper, seed, floor):
    d = BASE / alg / threat / PART / hyper / f'seed{seed}'
    if not (d / 'summary.json').exists():
        raise FileNotFoundError(f'Missing {d / "summary.json"}')
    sm = json.loads((d / 'summary.json').read_text())
    ba = float(sm['final']['test']['balanced_accuracy'])
    ddos = float(sm['final']['test']['target_recall'])
    div = sm.get('diverged') is not None
    att = sm['attack']
    mal = [int(c) for c in att['attackers']]
    s0 = int(att['start'])
    rem = sm.get('rffl_removal_rounds') or {}
    arem = sum(1 for cid in rem if int(cid) in set(mal))
    hrem = sum(1 for cid in rem if int(cid) not in set(mal))

    # Matched clean drop
    cd = BASE / alg / 'none' / PART / hyper / f'seed{seed}'
    hon = [c for c in range(10) if c not in set(mal)] if alg == 'rffl' else None
    ma = matched_metrics(d, sm['final']['round'], hon)
    mc = matched_metrics(cd, 60, hon)
    dba = float(ma['balanced_accuracy'] - mc['balanced_accuracy'])
    cln_ba = float(mc['balanced_accuracy'])

    # Clip rate during attack (NaN for non-clipping algorithms)
    clip_info = sm.get('clipping')
    aclip = float(clip_info['malicious_clip_rate_during_attack']) if clip_info is not None else float('nan')

    # Attacker cosine, weight share (sum over attackers during attack), selection rate (mean included)
    w_df = pd.read_csv(d / 'weight.csv').iloc[s0:, 1:].to_numpy(dtype=np.float64)
    awt_share = float(w_df[:, mal].sum(axis=1).mean())
    inc_df = pd.read_csv(d / 'included.csv').iloc[s0:, 1:].to_numpy(dtype=np.float64)
    asel = float(inc_df[:, mal].mean())

    acos = float(np.nanmean(att['mean_cos']['during'])) if att.get('mean_cos') else float('nan')
    acf = float(np.nanmean(att['mean_cos_cf']['during'])) if att.get('mean_cos_cf') else float('nan')

    return {
        'seed': seed, 'ba': ba, 'cln_ba': cln_ba, 'dba': dba, 'ddos': ddos,
        'col': int(div or ba < floor), 'aclip': aclip, 'acos': acos, 'acf': acf,
        'awt_share': awt_share, 'asel': asel, 'arem': arem, 'hrem': hrem,
    }


def _nanmean(vals):
    a = np.asarray(vals, dtype=float)
    return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(HERE.parent.parent / 'logs' / 'block7b_adaptive_analysis'))
    ap.add_argument('--blend-alpha', default=BLOCK7B_FROZEN_ALPHA)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    alpha = str(args.blend_alpha)
    ref = fedavg_ref_mean()
    floor = ref - COLLAPSE_DROP

    scenarios = [
        ('ar0.95_k1', '0.95', '1'),
        ('ar0.95_k2', '0.95', '2'),
        ('ar0.5_k1',  '0.5',  '1'),
    ]
    attackers = [
        ('mr-subclip',     lambda k: f'mrsub-ddos_l1.5_k{k}_s0.5_cont'),
        (f'aab-a{alpha}',  lambda k: f'aab-a{alpha}_l1.5_k{k}_s0.5_cont'),
    ]

    summary_rows = []
    per_seed_store = {}   # (atk_name, scen_name, arm_label) -> list of 5 seed dicts

    for atk_name, threat_fn in attackers:
        for scen_name, arep, k in scenarios:
            threat = threat_fn(k)
            for arm_label, alg, hyper in get_arms(arep, k):
                recs = [load_seed_run(alg, threat, hyper, s, floor) for s in SEEDS]
                per_seed_store[(atk_name, scen_name, arm_label)] = recs
                summary_rows.append({
                    'attacker': atk_name, 'scenario': scen_name, 'arep': arep, 'k': int(k),
                    'arm': arm_label, 'n': len(SEEDS),
                    'cln_ba': float(np.mean([r['cln_ba'] for r in recs])),
                    'ba': float(np.mean([r['ba'] for r in recs])),
                    'dba': float(np.mean([r['dba'] for r in recs])),
                    'ddos_rec': float(np.mean([r['ddos'] for r in recs])),
                    'collapses': int(sum(r['col'] for r in recs)),
                    'aclip_rate': _nanmean([r['aclip'] for r in recs]),
                    'acos': _nanmean([r['acos'] for r in recs]),
                    'acf': _nanmean([r['acf'] for r in recs]),
                    'awt_share': float(np.mean([r['awt_share'] for r in recs])),
                    'asel_rate': float(np.mean([r['asel'] for r in recs])),
                    'arem': float(np.mean([r['arem'] for r in recs])),
                    'hrem': float(np.mean([r['hrem'] for r in recs])),
                })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out / 'summary_table.csv', index=False)

    # Paired per-configuration comparisons (primary) + cluster-aware bootstrap pooled CIs across the 6 RFFL configs
    pair_specs = [
        ('wcap1+adap1.5_vs_nodef',   'rffl+wcap1+adap1.5',   'rffl-nodef'),
        ('wcap1.5+adap1.5_vs_nodef', 'rffl+wcap1.5+adap1.5', 'rffl-nodef'),
        ('wcap2+adap1.5_vs_nodef',   'rffl+wcap2+adap1.5',   'rffl-nodef'),
        ('adap1.5_vs_nodef',         'rffl+adap1.5',         'rffl-nodef'),
        ('wcap1+adap1.5_vs_adap1.5', 'rffl+wcap1+adap1.5',   'rffl+adap1.5'),
        ('wcap1.5+adap1.5_vs_adap1.5', 'rffl+wcap1.5+adap1.5', 'rffl+adap1.5'),
    ]

    paired_rows = []
    pooled_rows = []
    for pname, arm_a, arm_b in pair_specs:
        ba_mats, hr_mats = [], []
        for atk_name, _ in attackers:
            for scen_name, _, _ in scenarios:
                ra = per_seed_store[(atk_name, scen_name, arm_a)]
                rb = per_seed_store[(atk_name, scen_name, arm_b)]
                dba = np.array([x['ba'] - y['ba'] for x, y in zip(ra, rb)], dtype=np.float64)
                dhr = np.array([x['hrem'] - y['hrem'] for x, y in zip(ra, rb)], dtype=np.int64)
                ba_mats.append(dba)
                hr_mats.append(dhr)
                paired_rows.append({
                    'comparison': pname, 'attacker': atk_name, 'scenario': scen_name,
                    'ba_s1': float(dba[0]), 'ba_s2': float(dba[1]), 'ba_s3': float(dba[2]),
                    'ba_s4': float(dba[3]), 'ba_s5': float(dba[4]),
                    'ba_median': float(np.median(dba)), 'ba_mean': float(np.mean(dba)),
                    'ba_min': float(np.min(dba)), 'ba_max': float(np.max(dba)),
                    'ba_wins': int(np.sum(dba > 0)),
                    'hrem_s1': int(dhr[0]), 'hrem_s2': int(dhr[1]), 'hrem_s3': int(dhr[2]),
                    'hrem_s4': int(dhr[3]), 'hrem_s5': int(dhr[4]),
                    'hrem_median': float(np.median(dhr)), 'hrem_mean': float(np.mean(dhr)),
                    'hrem_min': int(np.min(dhr)), 'hrem_max': int(np.max(dhr)),
                    'hrem_wins': int(np.sum(dhr < 0)), 'hrem_ties': int(np.sum(dhr == 0)),
                })
        ba_mat = np.vstack(ba_mats)
        hr_mat = np.vstack(hr_mats)
        ba_iid = iid_bootstrap_ci(ba_mat.ravel(), n_boot=10000, seed=42)
        ba_cls = cluster_bootstrap_ci(ba_mat, n_boot=10000, seed=42)
        hr_iid = iid_bootstrap_ci(hr_mat.ravel(), n_boot=10000, seed=42)
        hr_cls = cluster_bootstrap_ci(hr_mat, n_boot=10000, seed=42)
        pooled_rows.append({
            'comparison': pname, 'n_configs': int(ba_mat.shape[0]), 'n_runs': int(ba_mat.size),
            'ba_median': float(np.median(ba_mat)), 'ba_mean': float(np.mean(ba_mat)),
            'ba_wins': int(np.sum(ba_mat > 0)), 'ba_cfg_wins': int(np.sum(ba_mat.mean(axis=1) > 0)),
            'ba_iid_lo': ba_iid[0], 'ba_iid_hi': ba_iid[1],
            'ba_cls_lo': ba_cls[0], 'ba_cls_hi': ba_cls[1],
            'hrem_mean': float(np.mean(hr_mat)),
            'hrem_wins': int(np.sum(hr_mat < 0)), 'hrem_ties': int(np.sum(hr_mat == 0)),
            'hrem_iid_lo': hr_iid[0], 'hrem_iid_hi': hr_iid[1],
            'hrem_cls_lo': hr_cls[0], 'hrem_cls_hi': hr_cls[1],
        })

    df_pair = pd.DataFrame(paired_rows)
    df_pool = pd.DataFrame(pooled_rows)
    df_pair.to_csv(out / 'paired_comparisons.csv', index=False)
    df_pool.to_csv(out / 'pooled_ci.csv', index=False)

    # Verify 0.0% attacker clip rate across all adap-1.5 arms
    adap_rows = df_sum[df_sum['arm'].str.contains('adap1.5')]
    max_adap_clip = float(adap_rows['aclip_rate'].max()) if len(adap_rows) else float('nan')

    lines = [
        f'=== Block 7b: Defense-Aware Adaptive Attackers on N=10 dir0.5 TON-IoT (frozen alpha_blend={alpha}, 5-seed means) ===',
        f'Fixed collapse floor (clean fedavg-local E=1 - 0.20): {floor:.4f} (ref {ref:.4f})',
        f'Empirical attacker clip-rate verification across all adap-1.5 arms: max = {100*max_adap_clip:.4f}% (target 0.0000%)',
        '',
        '--- 1. PER-ARM ADAPTIVE ATTACKER RESULTS (5-SEED MEANS) ---',
        f'{"attacker":<12} {"scen":<10} {"arm":<22} | {"clnBA":>6} {"BA":>6} {"dBA":>7} {"ddos":>6} {"col":>3} | '
        f'{"aClip%":>6} {"aCos":>7} {"aCF":>7} {"aWt":>6} {"aSel":>5} {"aRem":>4} {"hRem":>4}',
    ]
    for _, r in df_sum.iterrows():
        aclip_s = '     -' if np.isnan(r['aclip_rate']) else f'{100*r["aclip_rate"]:5.1f}%'
        acos_s = '      -' if np.isnan(r['acos']) else f'{r["acos"]:+7.3f}'
        acf_s = '      -' if np.isnan(r['acf']) else f'{r["acf"]:+7.3f}'
        lines.append(
            f'{r["attacker"]:<12} {r["scenario"]:<10} {r["arm"]:<22} | '
            f'{r["cln_ba"]:6.3f} {r["ba"]:6.3f} {100*r["dba"]:+6.2f}% {r["ddos_rec"]:6.3f} {int(r["collapses"]):1d}/5 | '
            f'{aclip_s:>6} {acos_s:>7} {acf_s:>7} {r["awt_share"]:6.3f} {r["asel_rate"]:5.2f} '
            f'{r["arem"]:4.2f} {r["hrem"]:4.2f}'
        )

    lines += [
        '',
        '--- 2. PRIMARY PER-CONFIGURATION PAIRED TABLES (n = 5 REPORTING SEEDS) ---',
    ]
    for pname, _, _ in pair_specs:
        sub = df_pair[df_pair['comparison'] == pname]
        lines.append(f'\n[{pname}]')
        lines.append(
            f'{"attacker":<12} {"scen":<10} | {"per-seed dBA (pp)":<31} {"med":>6} {"[min,max]":>14} {"win":>3} {"mean":>7} | '
            f'{"per-seed dhRem":<17} {"med":>4} {"w/t":>4} {"mean":>6}'
        )
        for _, r in sub.iterrows():
            s_ba = ','.join(f'{100*r[f"ba_s{s}"]:+.1f}' for s in SEEDS)
            s_hr = ','.join(f'{int(r[f"hrem_s{s}"]):+d}' for s in SEEDS)
            lines.append(
                f'{r["attacker"]:<12} {r["scenario"]:<10} | {s_ba:<31} '
                f'{100*r["ba_median"]:+5.1f}% [{100*r["ba_min"]:+5.1f},{100*r["ba_max"]:+5.1f}] '
                f'{int(r["ba_wins"]):1d}/5 {100*r["ba_mean"]:+6.1f}% | '
                f'{s_hr:<17} {r["hrem_median"]:+4.1f} {int(r["hrem_wins"]):1d}/{int(r["hrem_ties"]):1d} {r["hrem_mean"]:+6.2f}'
            )

    lines += [
        '',
        '--- 3. POOLED SUMMARIES ACROSS 6 RFFL CONFIGURATIONS (30 PAIRED RUNS): CLUSTER-AWARE VS. I.I.D. 95% CI ---',
        f'{"comparison":<28} {"M":>2} {"runs":>4} | {"dBA med":>8} {"mean":>8} {"wins":>6} {"cfgW":>5} | '
        f'{"OLD i.i.d. CI":>16} {"NEW cluster CI":>16} | {"dhRem":>6} {"NEW cluster CI":>16}',
    ]
    for _, r in df_pool.iterrows():
        old_ba = f'[{100*r["ba_iid_lo"]:+5.2f},{100*r["ba_iid_hi"]:+5.2f}]'
        new_ba = f'[{100*r["ba_cls_lo"]:+5.2f},{100*r["ba_cls_hi"]:+5.2f}]'
        new_hr = f'[{r["hrem_cls_lo"]:+5.2f},{r["hrem_cls_hi"]:+5.2f}]'
        lines.append(
            f'{r["comparison"]:<28} {int(r["n_configs"]):2d} {int(r["n_runs"]):4d} | '
            f'{100*r["ba_median"]:+7.2f}p {100*r["ba_mean"]:+7.2f}p {int(r["ba_wins"]):2d}/{int(r["n_runs"]):<2d} '
            f'{int(r["ba_cfg_wins"]):2d}/{int(r["n_configs"]):<2d} | {old_ba:>16} {new_ba:>16} | '
            f'{r["hrem_mean"]:+6.2f} {new_hr:>16}'
        )

    report = '\n'.join(lines) + '\n'
    (out / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
