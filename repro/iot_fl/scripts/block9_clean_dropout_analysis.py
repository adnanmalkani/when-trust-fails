"""Block 9 analysis: 15-run attacker-excluded clean control & passive/active decomposition.

Predeclared in docs/attacker_excluded_control.md before running block9-clean-dropout.

    .venv/bin/python scripts/block9_clean_dropout_analysis.py ../../logs/block9_clean_dropout

Uniform sign convention across ALL four metrics (BA, worst-class recall, dos recall, ddos recall):
    negative = degradation, positive = improvement:
        passive_data_loss = Control  - Full_Clean
        active_poisoning  = Attacked - Control
        total             = Attacked - Full_Clean = passive_data_loss + active_poisoning

Evaluated at BOTH Round 60 and Last-5-Round mean (rounds 56..60), using the exact matched 9-honest-client
participant set for RFFL (via iot_fl.attack_metrics.matched_metrics) and the global model for UA+AC and Trim-Mean.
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

BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
PART = 'N10_dir0.5'
SEEDS = (1, 2, 3, 4, 5)
L5_ROUNDS = (56, 57, 58, 59, 60)

ARMS = [
    ('rffl-nodef',          'RFFL baseline',         'rffl',         'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
    ('fedavg-unif+adap1.5', 'UA+AC (lambda=1.5)',    'fedavg-local', 'lr0.5_b32_E1_T60_clip-med1.5_unif'),
    ('trimmed-mean-tk1',    'Trim-Mean (k_trim=1)',  'trimmed-mean', 'lr0.5_b32_E1_T60_tk1'),
]

METRICS = [
    ('ba',    'BA'),
    ('worst', 'Worst-class rec'),
    ('dos',   'dos rec'),
    ('ddos',  'ddos rec'),
]


def _extract_four(m):
    recs = [float(v) for k, v in m.items() if k.startswith('recall_') and not np.isnan(float(v))]
    return {
        'ba': float(m['balanced_accuracy']),
        'worst': float(min(recs)) if recs else float('nan'),
        'dos': float(m['recall_dos']),
        'ddos': float(m['recall_ddos']),
    }


def _eval_endpoint(run_dir, rounds, hon_arg):
    vals = [_extract_four(matched_metrics(run_dir, r, hon_arg)) for r in rounds]
    return {k: float(np.mean([v[k] for v in vals])) for k, _ in METRICS}


def _hrem_count(run_dir, mal_set):
    sm = json.loads((run_dir / 'summary.json').read_text())
    rem = sm.get('rffl_removal_rounds') or {}
    return sum(1 for cid in rem if int(cid) not in mal_set)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default='../../logs/block9_clean_dropout')
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sanity_rows = []
    r60_rows = []
    l5_rows = []

    for arm_key, arm_label, alg, hyper in ARMS:
        for seed in SEEDS:
            cln_dir = BASE / alg / 'none' / PART / hyper / f'seed{seed}'
            ctl_dir = BASE / alg / 'clean-dropout_k1_s0.5_cont' / PART / hyper / f'seed{seed}'
            atk_dir = BASE / alg / 'minmax-unit_vec_k1_s0.5_cont' / PART / hyper / f'seed{seed}'
            for d in (cln_dir, ctl_dir, atk_dir):
                if not (d / 'summary.json').exists():
                    raise FileNotFoundError(f'Missing {d / "summary.json"}')

            atk_set = json.loads((atk_dir / 'settings.json').read_text())
            ctl_set = json.loads((ctl_dir / 'settings.json').read_text())
            ctl_sm = json.loads((ctl_dir / 'summary.json').read_text())
            atk_sm = json.loads((atk_dir / 'summary.json').read_text())

            mal_ids = [int(c) for c in atk_set['attack_info']['attackers']]
            ctl_mal = [int(c) for c in ctl_set['attack_info']['attackers']]
            assert mal_ids == ctl_mal, f'Attacker ID mismatch on {arm_key} seed {seed}: {mal_ids} vs {ctl_mal}'
            s0 = int(atk_set['attack_info']['start'])
            assert s0 == int(ctl_set['attack_info']['start']) == 30, f'Onset mismatch: {s0}'
            mal_id = mal_ids[0]
            hon_ids = [c for c in range(10) if c != mal_id]
            hon_arg = hon_ids if alg == 'rffl' else None

            # Attacker class shares (dos and ddos) from clients.csv
            cdf = pd.read_csv(ctl_dir / 'clients.csv')
            tot_dos = int(cdf['mc_dos'].sum())
            tot_ddos = int(cdf['mc_ddos'].sum())
            att_row = cdf[cdf['client'] == mal_id].iloc[0]
            att_dos_share = float(att_row['mc_dos'] / tot_dos) if tot_dos else 0.0
            att_ddos_share = float(att_row['mc_ddos'] / tot_ddos) if tot_ddos else 0.0

            # 1. Pre-onset sanity check at completed round 30 (immediately after t=29, before onset t=30)
            pre_cln = _eval_endpoint(cln_dir, (30,), hon_arg)
            pre_ctl = _eval_endpoint(ctl_dir, (30,), hon_arg)
            metric_diffs = {k: abs(pre_ctl[k] - pre_cln[k]) for k, _ in METRICS}
            max_metric_diff = max(metric_diffs.values())

            w_cln = pd.read_csv(cln_dir / 'weight.csv').iloc[:30, 1:].to_numpy(dtype=np.float64)
            w_ctl_pre = pd.read_csv(ctl_dir / 'weight.csv').iloc[:30, 1:].to_numpy(dtype=np.float64)
            max_w_pre_diff = float(np.max(np.abs(w_ctl_pre - w_cln)))

            # Post-onset invariants (t=30..59)
            w_ctl_post = pd.read_csv(ctl_dir / 'weight.csv').iloc[30:, 1:].to_numpy(dtype=np.float64)
            inc_ctl_post = pd.read_csv(ctl_dir / 'included.csv').iloc[30:, 1:].to_numpy(dtype=np.float64)
            max_mal_w_post = float(np.max(np.abs(w_ctl_post[:, mal_id])))
            max_mal_inc_post = float(np.max(np.abs(inc_ctl_post[:, mal_id])))
            hon_w_sum_err = float(np.max(np.abs(w_ctl_post[:, hon_ids].sum(axis=1) - 1.0)))
            dropout_round = (ctl_sm.get('clean_dropout_rounds') or {}).get(str(mal_id))

            sanity_rows.append({
                'arm': arm_key, 'arm_label': arm_label, 'seed': seed, 'excluded_client': mal_id,
                'onset_t': s0, 'dropout_round_logged': dropout_round,
                'pre_ba_diff': metric_diffs['ba'], 'pre_worst_diff': metric_diffs['worst'],
                'pre_dos_diff': metric_diffs['dos'], 'pre_ddos_diff': metric_diffs['ddos'],
                'pre_max_metric_diff': max_metric_diff, 'pre_max_weight_diff': max_w_pre_diff,
                'post_max_mal_weight': max_mal_w_post, 'post_max_mal_included': max_mal_inc_post,
                'post_max_hon_wsum_err': hon_w_sum_err,
                'passed': (max_metric_diff <= 1e-12 and max_w_pre_diff <= 1e-7
                           and max_mal_w_post == 0.0 and max_mal_inc_post == 0.0
                           and hon_w_sum_err <= 1e-5 and dropout_round == 30),
            })

            # 2. Decomposition at Round 60 and Last-5-Round mean (rounds 56..60)
            rem_atk = atk_sm.get('rffl_removal_rounds') or {}
            att_rem_r = rem_atk.get(str(mal_id), '')
            hrem_cln = _hrem_count(cln_dir, {mal_id}) if alg == 'rffl' else 0
            hrem_ctl = _hrem_count(ctl_dir, {mal_id}) if alg == 'rffl' else 0
            hrem_atk = _hrem_count(atk_dir, {mal_id}) if alg == 'rffl' else 0

            for ep_name, rounds, target_list in (
                ('r60', (60,), r60_rows),
                ('last5', L5_ROUNDS, l5_rows),
            ):
                m_cln = _eval_endpoint(cln_dir, rounds, hon_arg)
                m_ctl = _eval_endpoint(ctl_dir, rounds, hon_arg)
                m_atk = _eval_endpoint(atk_dir, rounds, hon_arg)
                row = {
                    'endpoint': ep_name, 'arm': arm_key, 'arm_label': arm_label, 'seed': seed,
                    'excluded_client': mal_id, 'att_dos_share': att_dos_share, 'att_ddos_share': att_ddos_share,
                    'atk_rem_round': att_rem_r, 'hrem_clean': hrem_cln, 'hrem_ctrl': hrem_ctl, 'hrem_atk': hrem_atk,
                }
                for k, _ in METRICS:
                    pas = m_ctl[k] - m_cln[k]
                    act = m_atk[k] - m_ctl[k]
                    tot = m_atk[k] - m_cln[k]
                    assert abs((pas + act) - tot) < 1e-12, f'Identity failed for {arm_key} s{seed} {ep_name} {k}'
                    row[f'{k}_clean'] = m_cln[k]
                    row[f'{k}_ctrl'] = m_ctl[k]
                    row[f'{k}_atk'] = m_atk[k]
                    row[f'{k}_passive'] = pas
                    row[f'{k}_active'] = act
                    row[f'{k}_total'] = tot
                target_list.append(row)

    df_san = pd.DataFrame(sanity_rows)
    df_r60 = pd.DataFrame(r60_rows)
    df_l5 = pd.DataFrame(l5_rows)

    df_san.to_csv(out / 'sanity_check.csv', index=False)
    df_r60.to_csv(out / 'per_seed_r60.csv', index=False)
    df_l5.to_csv(out / 'per_seed_last5.csv', index=False)

    # Arm-level summary CSV
    sum_rows = []
    for ep_name, df_ep in (('r60', df_r60), ('last5', df_l5)):
        for arm_key, arm_label, _, _ in ARMS:
            sub = df_ep[df_ep['arm'] == arm_key]
            r = {'endpoint': ep_name, 'arm': arm_key, 'arm_label': arm_label,
                 'hrem_clean_mean': float(sub['hrem_clean'].mean()),
                 'hrem_ctrl_mean': float(sub['hrem_ctrl'].mean()),
                 'hrem_atk_mean': float(sub['hrem_atk'].mean())}
            for k, _ in METRICS:
                for col in ('clean', 'ctrl', 'atk', 'passive', 'active', 'total'):
                    vals = sub[f'{k}_{col}'].to_numpy(dtype=float)
                    r[f'{k}_{col}_mean'] = float(vals.mean())
                    r[f'{k}_{col}_min'] = float(vals.min())
                    r[f'{k}_{col}_max'] = float(vals.max())
            sum_rows.append(r)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out / 'arm_summary.csv', index=False)

    # Human-readable report
    lines = []
    lines.append('BLOCK 9: ATTACKER-EXCLUDED CLEAN CONTROL & PASSIVE/ACTIVE DECOMPOSITION')
    lines.append('=' * 100)
    lines.append('Predeclared sign convention (uniform across BA, worst-class recall, dos recall, ddos recall):')
    lines.append('  negative = degradation, positive = improvement')
    lines.append('  Passive data loss = Control  - Full Clean')
    lines.append('  Active poisoning  = Attacked - Control')
    lines.append('  Total             = Attacked - Full Clean = Passive + Active')
    lines.append('  (Note: differs from positive recall-drop = Full Clean - Attacked used in other tables.)')
    lines.append('')
    lines.append('1. PRE-ONSET SANITY CHECK (completed round 30, immediately after t=29 before onset t=30)')
    lines.append('-' * 100)
    n_pass = int(df_san['passed'].sum())
    lines.append(f'Passed: {n_pass}/{len(df_san)} runs | '
                 f'max pre-onset metric diff = {df_san["pre_max_metric_diff"].max():.2e} | '
                 f'max pre-onset weight diff = {df_san["pre_max_weight_diff"].max():.2e} | '
                 f'max post-onset excluded weight = {df_san["post_max_mal_weight"].max():.2e} | '
                 f'max post-onset honest weight-sum err = {df_san["post_max_hon_wsum_err"].max():.2e}')
    for _, r in df_san.iterrows():
        lines.append(
            f"  {r['arm_label']:22s} s{int(r['seed'])} (c{int(r['excluded_client'])}, drop_t={r['dropout_round_logged']}) | "
            f"pre_max_metric={r['pre_max_metric_diff']:.1e} pre_max_w={r['pre_max_weight_diff']:.1e} | "
            f"post_mal_w={r['post_max_mal_weight']:.1e} post_wsum_err={r['post_max_hon_wsum_err']:.1e} | "
            f"{'PASS' if r['passed'] else 'FAIL'}"
        )

    for ep_title, ep_name, df_ep in (
        ('2. ROUND-60 DECOMPOSITION (per-seed and 5-seed mean, pp for deltas)', 'r60', df_r60),
        ('3. LAST-5-ROUND MEAN DECOMPOSITION (rounds 56-60, per-seed and 5-seed mean, pp for deltas)', 'last5', df_l5),
    ):
        lines.append('')
        lines.append(ep_title)
        lines.append('=' * 100)
        for arm_key, arm_label, _, _ in ARMS:
            sub = df_ep[df_ep['arm'] == arm_key]
            lines.append(f'\n--- {arm_label} ({arm_key}) ---')
            for k, mlabel in METRICS:
                lines.append(f'  Metric: {mlabel}')
                lines.append(f"  {'Seed':6s} {'CID':4s} {'Clean':8s} {'Ctrl':8s} {'Atk':8s} | {'Passive(pp)':12s} {'Active(pp)':11s} {'Total(pp)':10s}")
                for _, r in sub.iterrows():
                    lines.append(
                        f"  s{int(r['seed']):<5d} c{int(r['excluded_client']):<3d} "
                        f"{r[f'{k}_clean']:8.4f} {r[f'{k}_ctrl']:8.4f} {r[f'{k}_atk']:8.4f} | "
                        f"{100*r[f'{k}_passive']:+11.2f}  {100*r[f'{k}_active']:+10.2f}  {100*r[f'{k}_total']:+9.2f}"
                    )
                srow = df_sum[(df_sum['endpoint'] == ep_name) & (df_sum['arm'] == arm_key)].iloc[0]
                lines.append(
                    f"  {'Mean':6s} {'--':4s} "
                    f"{srow[f'{k}_clean_mean']:8.4f} {srow[f'{k}_ctrl_mean']:8.4f} {srow[f'{k}_atk_mean']:8.4f} | "
                    f"{100*srow[f'{k}_passive_mean']:+11.2f}  {100*srow[f'{k}_active_mean']:+10.2f}  {100*srow[f'{k}_total_mean']:+9.2f}"
                )

    report_txt = '\n'.join(lines) + '\n'
    (out / 'report.txt').write_text(report_txt)
    print(report_txt)
    if n_pass != len(df_san):
        sys.exit(1)


if __name__ == '__main__':
    main()
