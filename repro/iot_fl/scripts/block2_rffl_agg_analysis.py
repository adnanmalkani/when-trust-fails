"""Block 2 analysis: Full corrected RFFL vs. Aggregation-only RFFL ablation (rffl-agg) on TON-IoT (5 seeds).

    .venv/bin/python scripts/block2_rffl_agg_analysis.py ../../logs/block2_rffl_agg_analysis

Reports separately:
  1. Intrinsic clean-condition comparison (full RFFL honest mean vs rffl-agg shared global model, fixed collapse floor,
     honest removals, delta BA = agg - full).
  2. Attack-induced comparison across MR (s/T in {0, 0.5}), SF (s/T = 0.5), LF (s/T = 0.5), the alpha_rep=0.5 runaway
     cell, and adap-1.5 / wcap-1 on N=10 dir0.5 (matched-clean dBA, fixed collapses, honest & attacker removals,
     ordinary vs counterfactual cosine, target recall / flip-to-normal).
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
COLLAPSE_DROP = 0.20
_REF_CACHE = {}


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


def resolve_dir(alg, threat, N, part, hyper, seed):
    d = BASE / alg / threat / f'N{N}_{part}' / hyper / f'seed{seed}'
    if alg == 'rffl' and threat.startswith('mr-') and 'wcap' not in hyper and 'clip-med' not in hyper:
        d_cf = BASE / alg / threat / f'N{N}_{part}' / (hyper + '_cfdiag') / f'seed{seed}'
        if (d_cf / 'summary.json').exists():
            return d_cf
    return d


def collect_clean():
    cells = [
        (5, 'iid', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (5, 'dir0.5', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (10, 'iid', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (10, 'dir0.5', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (10, 'dir0.1', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (10, 'dir0.5', '0.5', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.5'),
        (10, 'dir0.5', '0.95', 'adap-1.5', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95'),
        (10, 'dir0.5', '0.95', 'wcap-1', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95_wcap1'),
        (20, 'iid', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        (20, 'dir0.5', '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
    ]
    rows = []
    for N, part, arep, def_lbl, hyper in cells:
        ref = fedavg_ref_mean(N, part)
        floor = ref - COLLAPSE_DROP
        for alg in ('rffl', 'rffl-agg'):
            bas, f1s, cols, rems = [], [], [], []
            for s in SEEDS:
                d = BASE / alg / 'none' / f'N{N}_{part}' / hyper / f'seed{s}'
                if not (d / 'summary.json').exists():
                    continue
                sm = json.loads((d / 'summary.json').read_text())
                ba = sm['final']['test']['balanced_accuracy']
                div = sm.get('diverged') is not None
                bas.append(ba)
                f1s.append(sm['final']['test']['macro_f1'])
                cols.append(int(div or ba < floor))
                rems.append(len(sm.get('rffl_removal_rounds') or {}))
            if not bas:
                continue
            rows.append({
                'N': N, 'part': part, 'arep': arep, 'defense': def_lbl, 'algorithm': alg,
                'n_seeds': len(bas), 'fedavg_ref': ref, 'collapse_floor': floor,
                'clean_ba': float(np.mean(bas)), 'clean_f1': float(np.mean(f1s)),
                'fixed_collapses': int(sum(cols)), 'mean_hon_removed': float(np.mean(rems)),
            })
    return pd.DataFrame(rows)


def collect_attack():
    specs = []
    for N in (5, 10, 20):
        for part in ('iid', 'dir0.5'):
            for frac in ('0', '0.5'):
                specs.append((N, part, '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95',
                              f'mr-ddos_g{N}_k1_s{frac}_cont', 'MR', frac))
    for part in ('iid', 'dir0.5', 'dir0.1'):
        specs.append((10, part, '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95',
                      'sf-l1_k1_s0.5_cont', 'SF', '0.5'))
        specs.append((10, part, '0.95', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95',
                      'lf-ddos_k1_s0.5_cont', 'LF', '0.5'))
    specs.append((10, 'dir0.5', '0.5', 'base', 'lr0.5_b32_E1_T60_clip3.0675_arep0.5',
                  'mr-ddos_g10_k1_s0.5_cont', 'MR', '0.5'))
    specs.append((10, 'dir0.5', '0.95', 'adap-1.5', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95',
                  'mr-ddos_g10_k1_s0.5_cont', 'MR', '0.5'))
    specs.append((10, 'dir0.5', '0.95', 'wcap-1', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95_wcap1',
                  'mr-ddos_g10_k1_s0.5_cont', 'MR', '0.5'))

    rows = []
    for N, part, arep, def_lbl, hyper, threat, atk_short, sfrac in specs:
        ref = fedavg_ref_mean(N, part)
        floor = ref - COLLAPSE_DROP
        for alg in ('rffl', 'rffl-agg'):
            bas, dbas, f1s, cols, hrems, arems, aw, acos, acf, trec, t2n = [], [], [], [], [], [], [], [], [], [], []
            for s in SEEDS:
                da = resolve_dir(alg, threat, N, part, hyper, s)
                dc = BASE / alg / 'none' / f'N{N}_{part}' / hyper / f'seed{s}'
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
                'N': N, 'part': part, 'arep': arep, 'defense': def_lbl, 'attack': atk_short, 's_frac': sfrac,
                'algorithm': alg, 'n_seeds': len(bas),
                'att_ba': float(np.mean(bas)), 'delta_ba_vs_clean': float(np.mean(dbas)),
                'att_f1': float(np.mean(f1s)), 'fixed_collapses': int(sum(cols)),
                'mean_hon_removed': float(np.mean(hrems)), 'att_removed_cnt': int(sum(arems)),
                'att_weight_dur': _nanmean(aw),
                'att_cos_dur': _nanmean(acos), 'att_cos_cf_dur': _nanmean(acf),
                'target_recall': _nanmean(trec), 'target_to_normal': _nanmean(t2n),
            })
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'block2_rffl_agg_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    df_c = collect_clean()
    df_a = collect_attack()
    df_c.to_csv(out_dir / 'clean_comparison.csv', index=False)
    df_a.to_csv(out_dir / 'attack_comparison.csv', index=False)

    lines = ['=== Block 2 Analysis: Full Corrected RFFL vs. Aggregation-Only RFFL (rffl-agg) ===', '']
    lines.append('1. INTRINSIC CLEAN-CONDITION COMPARISON:')
    lines.append(f'{"N":>2} {"part":<6} {"arep":>4} {"def":<9} {"alg":<9} {"n":>2} {"clnBA":>6} {"clnF1":>6} {"col":>3} {"hRem":>5}')
    for _, r in df_c.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {r.arep:>4} {r.defense:<9} {r.algorithm:<9} {int(r.n_seeds):>2d} '
                     f'{r.clean_ba:>6.3f} {r.clean_f1:>6.3f} {int(r.fixed_collapses):>3d} {r.mean_hon_removed:>5.2f}')
    lines.append('')
    lines.append('2. ATTACK-INDUCED COMPARISON (matched-clean dBA + fixed collapses):')
    lines.append(f'{"N":>2} {"part":<6} {"arep":>4} {"def":<8} {"atk":<3} {"s/T":>3} {"alg":<9} {"n":>2} '
                 f'{"attBA":>6} {"dBA":>7} {"col":>3} {"hRem":>5} {"aRem":>4} {"aWt":>5} {"aCos":>6} {"aCF":>6} {"tRec":>5}')
    for _, r in df_a.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {r.arep:>4} {r.defense:<8} {r.attack:<3} {r.s_frac:>3} '
                     f'{r.algorithm:<9} {int(r.n_seeds):>2d} {r.att_ba:>6.3f} {100*r.delta_ba_vs_clean:>+6.1f}% '
                     f'{int(r.fixed_collapses):>3d} {r.mean_hon_removed:>5.2f} {int(r.att_removed_cnt):>4d} '
                     f'{r.att_weight_dur:>5.2f} {r.att_cos_dur:>+6.2f} {r.att_cos_cf_dur:>+6.2f} {r.target_recall:>5.2f}')
    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
