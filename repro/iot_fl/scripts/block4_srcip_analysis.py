"""Block 4 analysis: TON-IoT naturalistic source-IP partition pre-flight audit + 5-seed FL results.

    .venv/bin/python scripts/block4_srcip_analysis.py ../../logs/block4_srcip_analysis

Summarizes:
  1. Pre-flight IP-as-label-proxy audit (runs/reads ton_srcip_audit.py).
  2. Clean-condition performance across all 7 methods (both standard test and zero-IP-overlap test_unseen_ip, fixed
     collapse floor anchored to src-ip clean fedavg-local).
  3. Attacked performance across MR (s/T in {0, 0.5}), SF (s/T = 0.5), and LF (s/T = 0.5), reporting matched-clean
     relative drops, fixed collapses, honest removals, attacker cosine/counterfactual cosine, and FLTrust honest
     cosine & zero-trust rate.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'scripts'))
from iot_fl.attack_metrics import matched_metrics  # noqa: E402
import ton_srcip_audit  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
COLLAPSE_DROP = 0.20

METHODS = [
    ('fedavg-local', 'fedavg-local', 'lr0.5_b32_E1_T60_clip3.0675'),
    ('rffl-base', 'rffl', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
    ('rffl+adap1.5', 'rffl', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95'),
    ('rffl+wcap1', 'rffl', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95_wcap1'),
    ('rffl+combo', 'rffl', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1'),
    ('rffl-agg', 'rffl-agg', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
    ('fltrust-loc-E1', 'fltrust-local', 'lr0.5_b32_E1_T60_root100_rm-stratified'),
]

ATTACKS = [
    ('mr-ddos_g9_k1_s0_cont', 'MR', '0'),
    ('mr-ddos_g9_k1_s0.5_cont', 'MR', '0.5'),
    ('sf-l1_k1_s0.5_cont', 'SF', '0.5'),
    ('lf-ddos_k1_s0.5_cont', 'LF', '0.5'),
]


def load_mat(d, name):
    p = Path(d) / f'{name}.csv'
    return pd.read_csv(p).iloc[:, 1:].to_numpy(dtype=float) if p.exists() else None


def _nanmean(vals):
    a = np.asarray(vals, dtype=float)
    return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else float('nan')


def seg_mean(x, a, b):
    if x is None:
        return float('nan')
    a, b = max(a, 0), min(b, len(x))
    if b <= a:
        return float('nan')
    v = x[a:b]
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else float('nan')


def fedavg_srcip_ref():
    vals = []
    for s in SEEDS:
        p = BASE / 'fedavg-local' / 'none' / 'N9_srcip' / 'lr0.5_b32_E1_T60_clip3.0675' / f'seed{s}' / 'summary.json'
        if p.exists():
            vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
    return float(np.mean(vals)) if vals else float('nan')


def collect_clean(ref):
    floor = ref - COLLAPSE_DROP
    rows = []
    for label, alg, hyper in METHODS:
        bas, f1s, uip_bas, cols, rems, hcos, ztr = [], [], [], [], [], [], []
        for s in SEEDS:
            d = BASE / alg / 'none' / 'N9_srcip' / hyper / f'seed{s}'
            if not (d / 'summary.json').exists():
                continue
            sm = json.loads((d / 'summary.json').read_text())
            ba = sm['final']['test']['balanced_accuracy']
            div = sm.get('diverged') is not None
            bas.append(ba)
            f1s.append(sm['final']['test']['macro_f1'])
            uip = sm['final'].get('test_unseen_ip', {})
            uip_bas.append(uip.get('balanced_accuracy', float('nan')))
            cols.append(int(div or ba < floor))
            rems.append(len(sm.get('rffl_removal_rounds') or {}) if alg in ('rffl', 'rffl-agg') else 0)
            hc = sm.get('honest_cos') or {}
            hcos.append(hc.get('median', float('nan')))
            az = sm.get('all_zero_trust_rounds')
            ztr.append(az / 60.0 if az is not None else float('nan'))
        if not bas:
            continue
        rows.append({
            'method': label, 'algorithm': alg, 'n_seeds': len(bas),
            'fedavg_ref': ref, 'collapse_floor': floor,
            'clean_ba': float(np.mean(bas)), 'clean_f1': float(np.mean(f1s)),
            'unseen_ip_ba': _nanmean(uip_bas),
            'fixed_collapses': int(sum(cols)),
            'mean_hon_removed': float(np.mean(rems)),
            'ft_med_hon_cos': _nanmean(hcos),
            'ft_all_zero_rate': _nanmean(ztr),
        })
    return pd.DataFrame(rows)


def collect_attack(ref):
    floor = ref - COLLAPSE_DROP
    rows = []
    for threat, atk_short, sfrac in ATTACKS:
        for label, alg, hyper in METHODS:
            bas, dbas, f1s, uip_bas, cols, hrems, arems, aw, acos, acf, trec, t2n = (
                [], [], [], [], [], [], [], [], [], [], [], []
            )
            for s in SEEDS:
                da = BASE / alg / threat / 'N9_srcip' / hyper / f'seed{s}'
                dc = BASE / alg / 'none' / 'N9_srcip' / hyper / f'seed{s}'
                if not (da / 'summary.json').exists() or not (dc / 'summary.json').exists():
                    continue
                sa = json.loads((da / 'summary.json').read_text())
                st = json.loads((da / 'settings.json').read_text())
                ai = st['attack_info']
                mal = ai['attackers']
                honest = [c for c in range(st['N']) if c not in mal]
                s0, s1, T = ai['start'], ai['end'], st['rounds']
                div = sa.get('diverged') is not None
                last_a = sa['final']['round'] if div else T
                clients_arg = honest if alg == 'rffl' else None
                ma = matched_metrics(da, last_a, clients_arg)
                mc = matched_metrics(dc, T, clients_arg)
                ba = ma['balanced_accuracy']
                bas.append(ba)
                dbas.append(ba - mc['balanced_accuracy'])
                f1s.append(ma['macro_f1'])
                uip = sa['final'].get('test_unseen_ip', {})
                uip_bas.append(uip.get('balanced_accuracy', float('nan')))
                cols.append(int(div or ba < floor))
                rem = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
                hrems.append(sum(1 for c in honest if c in rem))
                arems.append(int(any(c in rem for c in mal)))
                W, C, CF = load_mat(da, 'weight'), load_mat(da, 'cos'), load_mat(da, 'cos_cf')
                aw.append(seg_mean(W[:, mal].sum(1) if W is not None else None, s0, s1))
                acos.append(seg_mean(C[:, mal].mean(1) if C is not None else None, s0, s1))
                acf.append(seg_mean(CF[:, mal].mean(1) if CF is not None else None, s0, s1))
                trec.append(ma.get('target_recall', float('nan')))
                t2n.append(ma.get('target_to_normal', float('nan')))
            if not bas:
                continue
            rows.append({
                'attack': atk_short, 's_frac': sfrac, 'method': label, 'algorithm': alg,
                'n_seeds': len(bas), 'att_ba': float(np.mean(bas)),
                'delta_ba_vs_clean': float(np.mean(dbas)), 'att_f1': float(np.mean(f1s)),
                'unseen_ip_ba': _nanmean(uip_bas),
                'fixed_collapses': int(sum(cols)),
                'mean_hon_removed': float(np.mean(hrems)), 'att_removed_cnt': int(sum(arems)),
                'att_weight_dur': _nanmean(aw),
                'att_cos_dur': _nanmean(acos), 'att_cos_cf_dur': _nanmean(acf),
                'target_recall': _nanmean(trec), 'target_to_normal': _nanmean(t2n),
            })
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'block4_srcip_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = ton_srcip_audit.run_audit(HERE.parent / 'datasets', out_dir / 'audit')
    ref = fedavg_srcip_ref()
    df_c = collect_clean(ref)
    df_a = collect_attack(ref)
    df_c.to_csv(out_dir / 'clean_table.csv', index=False)
    df_a.to_csv(out_dir / 'attack_table.csv', index=False)

    tr = audit['train_partition']
    lines = [
        '=== Block 4 Analysis: TON-IoT Naturalistic Source-IP Partition (N=9 retained clients) ===',
        f'Pre-flight audit: {tr["n_ips_retained"]} retained / {tr["n_ips_omitted"]} omitted IPs | '
        f'{tr["n_rows_retained"]}/{tr["n_rows_pool"]} train rows ({100*tr["retained_row_fraction"]:.2f}%) | '
        f'NMI(client_id, label)={tr["nmi_retained"]:.4f} | src_ip/dst_ip excluded from features=True',
        f'Fixed collapse floor (clean src-ip FedAvg-local - 0.20): {ref - COLLAPSE_DROP:.4f} (ref={ref:.4f})',
        '',
        '1. INTRINSIC CLEAN-CONDITION PERFORMANCE (N=9 src-ip):',
        f'{"method":<16} {"n":>2} {"clnBA":>6} {"clnF1":>6} {"uIP_BA":>7} {"col":>3} {"hRem":>5} {"ftCos":>6} {"ftZtr":>6}',
    ]
    for _, r in df_c.iterrows():
        lines.append(f'{r.method:<16} {int(r.n_seeds):>2d} {r.clean_ba:>6.3f} {r.clean_f1:>6.3f} '
                     f'{r.unseen_ip_ba:>7.3f} {int(r.fixed_collapses):>3d} {r.mean_hon_removed:>5.2f} '
                     f'{r.ft_med_hon_cos:>+6.2f} {r.ft_all_zero_rate:>6.3f}')
    lines.append('')
    lines.append('2. ATTACK-INDUCED PERFORMANCE (N=9 src-ip; matched-clean dBA + fixed collapses):')
    lines.append(f'{"atk":<3} {"s/T":>3} {"method":<16} {"n":>2} {"attBA":>6} {"dBA":>7} {"uIP_BA":>7} '
                 f'{"col":>3} {"hRem":>5} {"aRem":>4} {"aWt":>5} {"aCos":>6} {"aCF":>6} {"tRec":>5}')
    for _, r in df_a.iterrows():
        lines.append(f'{r.attack:<3} {r.s_frac:>3} {r.method:<16} {int(r.n_seeds):>2d} {r.att_ba:>6.3f} '
                     f'{100*r.delta_ba_vs_clean:>+6.1f}% {r.unseen_ip_ba:>7.3f} {int(r.fixed_collapses):>3d} '
                     f'{r.mean_hon_removed:>5.2f} {int(r.att_removed_cnt):>4d} {r.att_weight_dur:>5.2f} '
                     f'{r.att_cos_dur:>+6.2f} {r.att_cos_cf_dur:>+6.2f} {r.target_recall:>5.2f}')
    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
