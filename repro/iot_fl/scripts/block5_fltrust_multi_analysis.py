"""Block 5 analysis: Harmonized FLTrust-local E=1 scaling (N=5,10,20 + dir0.1) & 20% multi-attacker check (k=2/10, k=4/20).

    .venv/bin/python scripts/block5_fltrust_multi_analysis.py ../../logs/block5_fltrust_multi_analysis

Reports separately:
  1. Harmonized FLTrust-local (E=1, T=60, drop-last) clean scaling across N in {5, 10, 20} x {iid, dir0.5} + N=10 dir0.1
     (reusing Task 3 N=10 {iid, dir0.5} runs), alongside clean FedAvg-local E=1 reference.
  2. Harmonized FLTrust-local attacked scaling (MR s/T in {0, 0.5}, SF s/T=0.5, LF s/T=0.5), reporting both fixed
     collapses and matched-clean relative drops.
  3. Supplementary 20% multi-attacker check (k=2 of 10 and k=4 of 20 on dir0.5, alpha_rep=0.95) for MR & SF at s/T=0.5
     across RFFL baseline, RFFL+adap-1.5, RFFL+wcap-1, RFFL+combo, and FLTrust-local E=1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import matched_metrics  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
FEDAVG_E1_HYPER = 'lr0.5_b32_E1_T60_clip3.0675'
FT_E1_HYPER = 'lr0.5_b32_E1_T60_root100'
COLLAPSE_DROP = 0.20
_REF_CACHE = {}

MULTI_METHODS = [
    ('rffl-base', 'rffl', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
    ('rffl+adap1.5', 'rffl', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95'),
    ('rffl+wcap1', 'rffl', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95_wcap1'),
    ('rffl+combo', 'rffl', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1'),
    ('fltrust-loc-E1', 'fltrust-local', FT_E1_HYPER),
]


def fedavg_ref_mean(N, part):
    key = (N, part)
    if key not in _REF_CACHE:
        vals = []
        for s in SEEDS:
            p = BASE / 'fedavg-local' / 'none' / f'N{N}_{part}' / FEDAVG_E1_HYPER / f'seed{s}' / 'summary.json'
            if p.exists():
                vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
        _REF_CACHE[key] = float(np.mean(vals)) if vals else float('nan')
    return _REF_CACHE[key]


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


def collect_ft_scaling():
    cells = [(5, 'iid'), (5, 'dir0.5'), (10, 'iid'), (10, 'dir0.5'), (10, 'dir0.1'), (20, 'iid'), (20, 'dir0.5')]
    clean_rows, att_rows = [], []
    for N, part in cells:
        ref = fedavg_ref_mean(N, part)
        floor = ref - COLLAPSE_DROP
        bas, f1s, cols, hcos, ztr = [], [], [], [], []
        for s in SEEDS:
            d = BASE / 'fltrust-local' / 'none' / f'N{N}_{part}' / FT_E1_HYPER / f'seed{s}'
            if not (d / 'summary.json').exists():
                continue
            sm = json.loads((d / 'summary.json').read_text())
            ba = sm['final']['test']['balanced_accuracy']
            div = sm.get('diverged') is not None
            bas.append(ba)
            f1s.append(sm['final']['test']['macro_f1'])
            cols.append(int(div or ba < floor))
            hc = sm.get('honest_cos') or {}
            hcos.append(hc.get('median', float('nan')))
            az = sm.get('all_zero_trust_rounds')
            ztr.append(az / 60.0 if az is not None else float('nan'))
        if bas:
            clean_rows.append({
                'N': N, 'part': part, 'n_seeds': len(bas),
                'fedavg_ref': ref, 'collapse_floor': floor,
                'clean_ba': float(np.mean(bas)), 'clean_f1': float(np.mean(f1s)),
                'fixed_collapses': int(sum(cols)),
                'med_hon_cos': _nanmean(hcos), 'all_zero_rate': _nanmean(ztr),
            })

        attacks = [
            (f'mr-ddos_g{N}_k1_s0_cont', 'MR', '0'),
            (f'mr-ddos_g{N}_k1_s0.5_cont', 'MR', '0.5'),
            ('sf-l1_k1_s0.5_cont', 'SF', '0.5'),
            ('lf-ddos_k1_s0.5_cont', 'LF', '0.5'),
        ]
        for threat, atk_short, sfrac in attacks:
            bas, dbas, f1s, cols, aw, hcos, ztr, trec, t2n = [], [], [], [], [], [], [], [], []
            for s in SEEDS:
                da = BASE / 'fltrust-local' / threat / f'N{N}_{part}' / FT_E1_HYPER / f'seed{s}'
                dc = BASE / 'fltrust-local' / 'none' / f'N{N}_{part}' / FT_E1_HYPER / f'seed{s}'
                if not (da / 'summary.json').exists() or not (dc / 'summary.json').exists():
                    continue
                sa = json.loads((da / 'summary.json').read_text())
                st = json.loads((da / 'settings.json').read_text())
                ai = st['attack_info']
                mal, s0, s1, T = ai['attackers'], ai['start'], ai['end'], st['rounds']
                div = sa.get('diverged') is not None
                last_a = sa['final']['round'] if div else T
                ma = matched_metrics(da, last_a, None)
                mc = matched_metrics(dc, T, None)
                ba = ma['balanced_accuracy']
                bas.append(ba)
                dbas.append(ba - mc['balanced_accuracy'])
                f1s.append(ma['macro_f1'])
                cols.append(int(div or ba < floor))
                W = load_mat(da, 'weight')
                aw.append(seg_mean(W[:, mal].sum(1) if W is not None else None, s0, s1))
                hc = sa.get('honest_cos') or {}
                hcos.append(hc.get('median', float('nan')))
                az = sa.get('all_zero_trust_rounds')
                ztr.append(az / T if az is not None else float('nan'))
                trec.append(ma.get('target_recall', float('nan')))
                t2n.append(ma.get('target_to_normal', float('nan')))
            if bas:
                att_rows.append({
                    'N': N, 'part': part, 'attack': atk_short, 's_frac': sfrac, 'n_seeds': len(bas),
                    'att_ba': float(np.mean(bas)), 'delta_ba_vs_clean': float(np.mean(dbas)),
                    'att_f1': float(np.mean(f1s)), 'fixed_collapses': int(sum(cols)),
                    'att_weight_dur': _nanmean(aw),
                    'med_hon_cos': _nanmean(hcos), 'all_zero_rate': _nanmean(ztr),
                    'target_recall': _nanmean(trec), 'target_to_normal': _nanmean(t2n),
                })
    return pd.DataFrame(clean_rows), pd.DataFrame(att_rows)


def collect_multi_attacker():
    rows = []
    for N, k in ((10, 2), (20, 4)):
        ref = fedavg_ref_mean(N, 'dir0.5')
        floor = ref - COLLAPSE_DROP
        for threat, atk_short in ((f'mr-ddos_g{N}_k{k}_s0.5_cont', 'MR'), (f'sf-l1_k{k}_s0.5_cont', 'SF')):
            for label, alg, hyper in MULTI_METHODS:
                bas, dbas, f1s, cols, divs, hrems, arems, aw, acos, acf, hclp, mclp = (
                    [], [], [], [], [], [], [], [], [], [], [], []
                )
                for s in SEEDS:
                    da = BASE / alg / threat / f'N{N}_dir0.5' / hyper / f'seed{s}'
                    dc = BASE / alg / 'none' / f'N{N}_dir0.5' / hyper / f'seed{s}'
                    if not (da / 'summary.json').exists() or not (dc / 'summary.json').exists():
                        continue
                    sa = json.loads((da / 'summary.json').read_text())
                    st = json.loads((da / 'settings.json').read_text())
                    ai = st['attack_info']
                    mal = ai['attackers']
                    honest = [c for c in range(N) if c not in mal]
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
                    cols.append(int(div or ba < floor))
                    divs.append(int(div))
                    rem = {int(x): v for x, v in (sa.get('rffl_removal_rounds') or {}).items()}
                    hrems.append(sum(1 for c in honest if c in rem))
                    arems.append(sum(1 for c in mal if c in rem))
                    W, C, CF = load_mat(da, 'weight'), load_mat(da, 'cos'), load_mat(da, 'cos_cf')
                    aw.append(seg_mean(W[:, mal].sum(1) if W is not None else None, s0, s1))
                    acos.append(seg_mean(C[:, mal].mean(1) if C is not None else None, s0, s1))
                    acf.append(seg_mean(CF[:, mal].mean(1) if CF is not None else None, s0, s1))
                    cl = sa.get('clipping') or {}
                    hclp.append(cl.get('honest_clip_rate_during_attack', float('nan')))
                    mclp.append(cl.get('malicious_clip_rate_during_attack', float('nan')))
                if not bas:
                    continue
                rows.append({
                    'N': N, 'k': k, 'part': 'dir0.5', 'attack': atk_short, 'method': label, 'n_seeds': len(bas),
                    'att_ba': float(np.mean(bas)), 'delta_ba_vs_clean': float(np.mean(dbas)),
                    'att_f1': float(np.mean(f1s)), 'fixed_collapses': int(sum(cols)), 'diverged': int(sum(divs)),
                    'mean_hon_removed': float(np.mean(hrems)), 'mean_att_removed': float(np.mean(arems)),
                    'att_weight_sum_dur': _nanmean(aw),
                    'att_cos_dur': _nanmean(acos), 'att_cos_cf_dur': _nanmean(acf),
                    'hon_clip_dur': _nanmean(hclp), 'mal_clip_dur': _nanmean(mclp),
                })
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'block5_fltrust_multi_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    df_fc, df_fa = collect_ft_scaling()
    df_m = collect_multi_attacker()
    df_fc.to_csv(out_dir / 'fltrust_scaling_clean.csv', index=False)
    df_fa.to_csv(out_dir / 'fltrust_scaling_attack.csv', index=False)
    df_m.to_csv(out_dir / 'multi_attacker_table.csv', index=False)

    lines = ['=== Block 5 Analysis: FLTrust-local E=1 Scaling & 20% Multi-Attacker Check ===', '']
    lines.append('1. HARMONIZED FLTRUST-LOCAL (E=1, T=60, drop-last) CLEAN SCALING:')
    lines.append(f'{"N":>2} {"part":<6} {"n":>2} {"FedAvg":>7} {"FT_BA":>6} {"FT_F1":>6} {"col":>3} {"hCos":>6} {"allZ":>6}')
    for _, r in df_fc.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {int(r.n_seeds):>2d} {r.fedavg_ref:>7.3f} '
                     f'{r.clean_ba:>6.3f} {r.clean_f1:>6.3f} {int(r.fixed_collapses):>3d} '
                     f'{r.med_hon_cos:>+6.2f} {r.all_zero_rate:>6.3f}')
    lines.append('')
    lines.append('2. HARMONIZED FLTRUST-LOCAL (E=1, T=60) ATTACKED SCALING:')
    lines.append(f'{"N":>2} {"part":<6} {"atk":<3} {"s/T":>3} {"n":>2} {"attBA":>6} {"dBA":>7} {"col":>3} '
                 f'{"aWt":>5} {"hCos":>6} {"allZ":>6} {"tRec":>5}')
    for _, r in df_fa.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {r.attack:<3} {r.s_frac:>3} {int(r.n_seeds):>2d} '
                     f'{r.att_ba:>6.3f} {100*r.delta_ba_vs_clean:>+6.1f}% {int(r.fixed_collapses):>3d} '
                     f'{r.att_weight_dur:>5.2f} {r.med_hon_cos:>+6.2f} {r.all_zero_rate:>6.3f} {r.target_recall:>5.2f}')
    lines.append('')
    lines.append('3. SUPPLEMENTARY 20% MULTI-ATTACKER CHECK (dir0.5, alpha_rep=0.95, s/T=0.5 continuous):')
    lines.append(f'{"N":>2} {"k":>2} {"atk":<3} {"method":<16} {"n":>2} {"attBA":>6} {"dBA":>7} {"col":>3} '
                 f'{"hRem":>5} {"aRem":>5} {"aWt":>5} {"aCos":>6} {"aCF":>6} {"hClp":>5} {"mClp":>5}')
    for _, r in df_m.iterrows():
        lines.append(f'{int(r.N):>2d} {int(r.k):>2d} {r.attack:<3} {r.method:<16} {int(r.n_seeds):>2d} '
                     f'{r.att_ba:>6.3f} {100*r.delta_ba_vs_clean:>+6.1f}% {int(r.fixed_collapses):>3d} '
                     f'{r.mean_hon_removed:>5.2f} {r.mean_att_removed:>5.2f} {r.att_weight_sum_dur:>5.2f} '
                     f'{r.att_cos_dur:>+6.2f} {r.att_cos_cf_dur:>+6.2f} {r.hon_clip_dur:>5.2f} {r.mal_clip_dur:>5.2f}')
    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
