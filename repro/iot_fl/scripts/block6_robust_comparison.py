"""Block 6 comparison analysis: Non-trust robust baselines (coord-median, trimmed-mean, multi-krum) alongside
fedavg-local, rffl, rffl+combo (wcap-1+adap-1.5), and fltrust-local E=1 on TON-IoT (5 seeds).

    .venv/bin/python scripts/block6_robust_comparison.py ../../logs/block6_robust_comparison

Reports strictly separately:
  1. Intrinsic clean-condition performance (clean BA, clean macro-F1, fixed collapse count vs clean fedavg-local E=1 - 0.20).
  2. Attack-induced performance across every cell (attacked BA, matched-clean relative drop dBA, fixed collapse count,
     attacker weight share, target recall), printing "-" cleanly whenever an existing method was not run in a cell.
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

METHOD_ORDER = [
    'fedavg-local',
    'coord-median',
    'trimmed-mean',
    'multi-krum',
    'rffl',
    'rffl+combo',
    'fltrust-loc-E1',
]


def _nanmean(vals):
    a = np.asarray(vals, dtype=float)
    return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else float('nan')


def fedavg_ref_mean(part_dir):
    if part_dir not in _REF_CACHE:
        vals = []
        for s in SEEDS:
            p = BASE / 'fedavg-local' / 'none' / part_dir / FEDAVG_E1_HYPER / f'seed{s}' / 'summary.json'
            if p.exists():
                vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
        _REF_CACHE[part_dir] = float(np.mean(vals)) if vals else float('nan')
    return _REF_CACHE[part_dir]


def method_spec(method, N, part_dir, budget_k=1):
    """Return (algorithm_folder, hyper_folder) for a given method, N, partition, and server budget k."""
    if method == 'fedavg-local':
        return 'fedavg-local', FEDAVG_E1_HYPER
    if method == 'coord-median':
        return 'coord-median', 'lr0.5_b32_E1_T60'
    if method == 'trimmed-mean':
        return 'trimmed-mean', f'lr0.5_b32_E1_T60_tk{budget_k}'
    if method == 'multi-krum':
        return 'multi-krum', f'lr0.5_b32_E1_T60_f{budget_k}_m{N - budget_k}'
    if method == 'rffl':
        return 'rffl', 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'
    if method == 'rffl+combo':
        return 'rffl', 'lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1'
    if method == 'fltrust-loc-E1':
        if part_dir == 'N9_srcip':
            return 'fltrust-local', 'lr0.5_b32_E1_T60_root100_rm-stratified'
        return 'fltrust-local', 'lr0.5_b32_E1_T60_root100'
    raise ValueError(method)


def resolve_run_dir(alg, threat, part_dir, hyper, seed):
    d = BASE / alg / threat / part_dir / hyper / f'seed{seed}'
    if (d / 'summary.json').exists():
        return d
    if alg == 'rffl' and threat.startswith('mr-') and 'wcap' not in hyper and 'clip-med' not in hyper:
        d_cf = BASE / alg / threat / part_dir / (hyper + '_cfdiag') / f'seed{seed}'
        if (d_cf / 'summary.json').exists():
            return d_cf
    return None


def load_mat(d, name):
    p = Path(d) / f'{name}.csv'
    return pd.read_csv(p).iloc[:, 1:].to_numpy(dtype=float) if p.exists() else None


def seg_mean(x, a, b):
    if x is None:
        return float('nan')
    a, b = max(a, 0), min(b, len(x))
    if b <= a:
        return float('nan')
    v = x[a:b]
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else float('nan')


def eval_clean_cell(part_dir, N, budget_k, method):
    alg, hyper = method_spec(method, N, part_dir, budget_k)
    ref = fedavg_ref_mean(part_dir)
    floor = ref - COLLAPSE_DROP
    bas, f1s, cols, divs, uips = [], [], [], [], []
    for s in SEEDS:
        d = resolve_run_dir(alg, 'none', part_dir, hyper, s)
        if d is None:
            continue
        sm = json.loads((d / 'summary.json').read_text())
        ba = sm['final']['test']['balanced_accuracy']
        div = sm.get('diverged') is not None
        bas.append(ba)
        f1s.append(sm['final']['test']['macro_f1'])
        cols.append(int(div or ba < floor))
        divs.append(int(div))
        uip = sm['final'].get('test_unseen_ip', {})
        uips.append(uip.get('balanced_accuracy', float('nan')))
    if len(bas) < len(SEEDS):
        return None
    return {
        'part': part_dir, 'N': N, 'budget_k': budget_k, 'method': method, 'n_seeds': len(bas),
        'fedavg_ref': ref, 'collapse_floor': floor,
        'clean_ba': float(np.mean(bas)), 'clean_ba_std': float(np.std(bas, ddof=1)),
        'clean_f1': float(np.mean(f1s)),
        'fixed_collapses': int(sum(cols)), 'diverged': int(sum(divs)),
        'unseen_ip_ba': _nanmean(uips),
    }


def eval_attack_cell(part_dir, N, budget_k, threat, atk_label, sfrac, method):
    alg, hyper = method_spec(method, N, part_dir, budget_k)
    ref = fedavg_ref_mean(part_dir)
    floor = ref - COLLAPSE_DROP
    bas, dbas, f1s, cols, divs, aw, trec, t2n = [], [], [], [], [], [], [], []
    for s in SEEDS:
        da = resolve_run_dir(alg, threat, part_dir, hyper, s)
        dc = resolve_run_dir(alg, 'none', part_dir, hyper, s)
        if da is None or dc is None:
            continue
        sa = json.loads((da / 'summary.json').read_text())
        st = json.loads((da / 'settings.json').read_text())
        ai = st['attack_info']
        mal, s0, s1, T = ai['attackers'], ai['start'], ai['end'], st['rounds']
        honest = [c for c in range(N) if c not in mal]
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
        W = load_mat(da, 'weight')
        aw.append(seg_mean(W[:, mal].sum(1) if W is not None else None, s0, s1))
        trec.append(ma.get('target_recall', float('nan')))
        t2n.append(ma.get('target_to_normal', float('nan')))
    if len(bas) < len(SEEDS):
        return None
    return {
        'part': part_dir, 'N': N, 'budget_k': budget_k, 'attack': atk_label, 's_frac': sfrac,
        'threat': threat, 'method': method, 'n_seeds': len(bas),
        'fedavg_ref': ref, 'collapse_floor': floor,
        'att_ba': float(np.mean(bas)), 'delta_ba_vs_clean': float(np.mean(dbas)),
        'att_f1': float(np.mean(f1s)),
        'fixed_collapses': int(sum(cols)), 'diverged': int(sum(divs)),
        'att_weight_dur': _nanmean(aw),
        'target_recall': _nanmean(trec), 'target_to_normal': _nanmean(t2n),
    }


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'block6_robust_comparison'
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_cells = [
        ('N10_iid', 10, 1, 'N10 iid'),
        ('N10_dir0.5', 10, 1, 'N10 dir0.5 (k=1)'),
        ('N10_dir0.5', 10, 2, 'N10 dir0.5 (k=2)'),
        ('N10_dir0.1', 10, 1, 'N10 dir0.1'),
        ('N9_srcip', 9, 1, 'N9 src-ip'),
    ]
    attack_cells = []
    for part_dir, N in (('N10_iid', 10), ('N10_dir0.5', 10), ('N10_dir0.1', 10), ('N9_srcip', 9)):
        attack_cells.extend([
            (part_dir, N, 1, f'mr-ddos_g{N}_k1_s0_cont', 'MR', '0', f'{part_dir} MR s=0'),
            (part_dir, N, 1, f'mr-ddos_g{N}_k1_s0.5_cont', 'MR', '0.5', f'{part_dir} MR s=0.5'),
            (part_dir, N, 1, 'sf-l1_k1_s0.5_cont', 'SF', '0.5', f'{part_dir} SF s=0.5'),
            (part_dir, N, 1, 'lf-ddos_k1_s0.5_cont', 'LF', '0.5', f'{part_dir} LF s=0.5'),
        ])
    attack_cells.extend([
        ('N10_dir0.5', 10, 2, 'mr-ddos_g10_k2_s0.5_cont', 'MR-k2', '0.5', 'N10_dir0.5 k=2 MR 0.5'),
        ('N10_dir0.5', 10, 2, 'sf-l1_k2_s0.5_cont', 'SF-k2', '0.5', 'N10_dir0.5 k=2 SF 0.5'),
    ])

    clean_rows, clean_wide = [], []
    for part_dir, N, bk, row_lbl in clean_cells:
        wrow = {'cell': row_lbl, 'floor': f'{fedavg_ref_mean(part_dir) - COLLAPSE_DROP:.3f}'}
        for m in METHOD_ORDER:
            # For k=2 clean row, only trimmed-mean (tk2) and multi-krum (f2_m8) differ from k=1 clean
            if bk == 2 and m not in ('trimmed-mean', 'multi-krum'):
                r = eval_clean_cell(part_dir, N, 1, m)
            else:
                r = eval_clean_cell(part_dir, N, bk, m)
            if r is None:
                wrow[m] = '-'
            else:
                clean_rows.append(dict(r, cell_label=row_lbl))
                wrow[m] = f'{r["clean_ba"]:.3f} ({r["fixed_collapses"]}/5)'
        clean_wide.append(wrow)

    att_rows, att_wide = [], []
    for part_dir, N, bk, threat, atk_lbl, sfrac, row_lbl in attack_cells:
        wrow = {'cell': row_lbl, 'floor': f'{fedavg_ref_mean(part_dir) - COLLAPSE_DROP:.3f}'}
        for m in METHOD_ORDER:
            r = eval_attack_cell(part_dir, N, bk, threat, atk_lbl, sfrac, m)
            if r is None:
                wrow[m] = '-'
            else:
                att_rows.append(dict(r, cell_label=row_lbl))
                wrow[m] = f'{r["att_ba"]:.3f} ({100*r["delta_ba_vs_clean"]:+.1f}%|{r["fixed_collapses"]}/5)'
        att_wide.append(wrow)

    pd.DataFrame(clean_rows).to_csv(out_dir / 'clean_table.csv', index=False)
    pd.DataFrame(att_rows).to_csv(out_dir / 'attack_table.csv', index=False)
    pd.DataFrame(clean_wide).to_csv(out_dir / 'clean_matrix.csv', index=False)
    pd.DataFrame(att_wide).to_csv(out_dir / 'attack_matrix.csv', index=False)

    col_w = 18
    lines = [
        '=== Cross-Method Comparison: Non-Trust Robust Baselines vs. FedAvg, RFFL, RFFL+Combo, FLTrust-local E=1 ===',
        'Protocol: TON-IoT local-epoch (E=1, T=60, lr=0.5, lr_decay=0.977, B=32, seeds 1-5).',
        'Fixed collapse floor = clean FedAvg-local E=1 mean BA - 0.20 (or non-finite divergence).',
        'Single-attacker (k=1): trimmed-mean uses trim_k=1, multi-krum uses f=1, m=N-1.',
        'Multi-attacker (k=2/10): trimmed-mean uses trim_k=2, multi-krum uses f=2, m=8 (paired with matched clean tk2/f2).',
        'Cells where an existing method was not run print "-".',
        '',
        '1. INTRINSIC CLEAN-CONDITION PERFORMANCE — cell format: BA (fixed_collapses/5)',
    ]
    hdr_c = f'{"cell":<22} {"floor":>5} | ' + ' '.join(f'{m:>14}' for m in METHOD_ORDER)
    lines.append(hdr_c)
    lines.append('-' * len(hdr_c))
    for w in clean_wide:
        lines.append(f'{w["cell"]:<22} {w["floor"]:>5} | ' + ' '.join(f'{w[m]:>14}' for m in METHOD_ORDER))

    lines.append('')
    lines.append('2. ATTACK-INDUCED PERFORMANCE — cell format: attBA (dBA_vs_clean | fixed_collapses/5)')
    hdr_a = f'{"cell":<22} {"floor":>5} | ' + ' '.join(f'{m:>{col_w}}' for m in METHOD_ORDER)
    lines.append(hdr_a)
    lines.append('-' * len(hdr_a))
    for w in att_wide:
        lines.append(f'{w["cell"]:<22} {w["floor"]:>5} | ' + ' '.join(f'{w[m]:>{col_w}}' for m in METHOD_ORDER))

    # 3. Budget misspecification check (k=2 attackers on N10 dir0.5, server assumes trim_k=1 / f=1, m=9)
    misspec_rows = []
    for threat, atk_lbl in (('mr-ddos_g10_k2_s0.5_cont', 'MR-k2 s=0.5'), ('sf-l1_k2_s0.5_cont', 'SF-k2 s=0.5')):
        for m in ('trimmed-mean', 'multi-krum'):
            r_mis = eval_attack_cell('N10_dir0.5', 10, 1, threat, atk_lbl, '0.5', m)
            r_ora = eval_attack_cell('N10_dir0.5', 10, 2, threat, atk_lbl, '0.5', m)
            if r_mis is not None:
                misspec_rows.append({
                    'attack': atk_lbl, 'method': m, 'budget': 'misspec (k_srv=1 vs k_true=2)',
                    'att_ba': r_mis['att_ba'], 'delta_ba_vs_clean': r_mis['delta_ba_vs_clean'],
                    'fixed_collapses': r_mis['fixed_collapses'], 'att_weight_dur': r_mis['att_weight_dur'],
                    'target_recall': r_mis['target_recall'],
                })
            if r_ora is not None:
                misspec_rows.append({
                    'attack': atk_lbl, 'method': m, 'budget': 'oracle  (k_srv=2 vs k_true=2)',
                    'att_ba': r_ora['att_ba'], 'delta_ba_vs_clean': r_ora['delta_ba_vs_clean'],
                    'fixed_collapses': r_ora['fixed_collapses'], 'att_weight_dur': r_ora['att_weight_dur'],
                    'target_recall': r_ora['target_recall'],
                })
    if misspec_rows:
        pd.DataFrame(misspec_rows).to_csv(out_dir / 'misspec_table.csv', index=False)
        lines.append('')
        lines.append('3. BUDGET MISSPECIFICATION CHECK (N10 dir0.5, k_true=2 attackers, server assumes trim_k=1 / f=1 m=9):')
        lines.append(f'{"attack":<13} {"method":<14} {"budget":<31} {"attBA":>6} {"dBA":>7} {"col":>4} {"aWt":>6} {"tRec":>6}')
        for r in misspec_rows:
            lines.append(f'{r["attack"]:<13} {r["method"]:<14} {r["budget"]:<31} '
                         f'{r["att_ba"]:>6.3f} {100*r["delta_ba_vs_clean"]:>+6.1f}% {r["fixed_collapses"]:>2d}/5 '
                         f'{r["att_weight_dur"]:>6.3f} {r["target_recall"]:>6.3f}')

    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
