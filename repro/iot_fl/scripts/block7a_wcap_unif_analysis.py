"""Block 7a analysis: Weight-cap differentiation (wcap-1 vs wcap-1.5 vs wcap-2 under adap-1.5) and uniform weighting
(fedavg-local --uniform-weights + adap-1.5, rffl-agg + wcap-1 + adap-1.5) on 10-client TON-IoT (5 seeds).

    .venv/bin/python scripts/block7a_wcap_unif_analysis.py ../../logs/block7a_wcap_unif_analysis

Reports active-weight dispersion (mean_K, max_w, min_w, ESS, Gini, attacker weight share) alongside BA, dBA vs.
matched clean, target ddos recall, fixed collapses (vs clean fedavg-local E=1 floor), honest removals, and attacker
removals, keeping intrinsic clean performance strictly separate from attack-induced performance.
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
SEEDS = (1, 2, 3, 4, 5)
FEDAVG_E1_HYPER = 'lr0.5_b32_E1_T60_clip3.0675'
COLLAPSE_DROP = 0.20

ARMS = [
    ('a:rffl+wcap1+adap1.5',   'rffl',         'lr0.5_b32_E1_T60_clip-med1.5_arep{ar}_wcap1',   True),
    ('b:rffl+wcap1.5+adap1.5', 'rffl',         'lr0.5_b32_E1_T60_clip-med1.5_arep{ar}_wcap1.5', True),
    ('c:rffl+wcap2+adap1.5',   'rffl',         'lr0.5_b32_E1_T60_clip-med1.5_arep{ar}_wcap2',   True),
    ('d:fedavg-unif+adap1.5',  'fedavg-local', 'lr0.5_b32_E1_T60_clip-med1.5_unif',             False),
    ('e:rffl-agg+wc1+adap1.5', 'rffl-agg',     'lr0.5_b32_E1_T60_clip-med1.5_arep{ar}_wcap1',   True),
]

CLEAN_CELLS = [
    ('N10_iid',    '0.95', 'clean'),
    ('N10_dir0.5', '0.95', 'clean'),
    ('N10_dir0.5', '0.5',  'clean'),
]

ATTACK_CELLS = [
    ('N10_iid',    '0.95', 'MR_s0.5',    'mr-ddos_g10_k1_s0.5_cont'),
    ('N10_iid',    '0.95', 'SF_s0.5',    'sf-l1_k1_s0.5_cont'),
    ('N10_dir0.5', '0.95', 'MR_s0.5',    'mr-ddos_g10_k1_s0.5_cont'),
    ('N10_dir0.5', '0.95', 'SF_s0.5',    'sf-l1_k1_s0.5_cont'),
    ('N10_dir0.5', '0.5',  'MR_runaway', 'mr-ddos_g10_k1_s0.5_cont'),
    ('N10_dir0.5', '0.95', 'MR_k2_s0.5', 'mr-ddos_g10_k2_s0.5_cont'),
]


def gini(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size <= 1 or np.sum(arr) == 0:
        return 0.0
    s = np.sort(arr)
    n = s.size
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def fedavg_ref_mean(part_dir):
    vals = []
    for s in SEEDS:
        p = BASE / 'fedavg-local' / 'none' / part_dir / FEDAVG_E1_HYPER / f'seed{s}' / 'summary.json'
        vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
    return float(np.mean(vals))


def load_dispersion(run_dir, mal_ids, attack_start=0):
    df = pd.read_csv(run_dir / 'weight.csv')
    vals = df.iloc[:, 1:].to_numpy(dtype=np.float64)
    ks, max_ws, min_ws, esss, ginis = [], [], [], [], []
    for row in vals:
        act = row[row > 0.0]
        if act.size == 0:
            continue
        ks.append(act.size)
        max_ws.append(float(np.max(act)))
        min_ws.append(float(np.min(act)))
        esss.append(float(1.0 / np.sum(act ** 2)))
        ginis.append(gini(act))
    att_w = float(vals[attack_start:, mal_ids].sum(axis=1).mean()) if mal_ids else 0.0
    return {
        'mean_k': float(np.mean(ks)),
        'max_w': float(np.mean(max_ws)),
        'min_w': float(np.mean(min_ws)),
        'ess': float(np.mean(esss)),
        'gini': float(np.mean(ginis)),
        'att_w_share': att_w,
    }


def summarize_cell(part_dir, arep, cond, threat, arm_label, alg, hyper_tmpl, has_arep, floor):
    if not has_arep and arep != '0.95':
        return None
    hyper = hyper_tmpl.format(ar=arep)
    bas, dbas, ddos_recs, cols, hrems, arems = [], [], [], [], [], []
    disps = []
    for s in SEEDS:
        d = BASE / alg / threat / part_dir / hyper / f'seed{s}'
        if not (d / 'summary.json').exists():
            raise FileNotFoundError(f'Missing {d / "summary.json"}')
        sm = json.loads((d / 'summary.json').read_text())
        ba = float(sm['final']['test']['balanced_accuracy'])
        ddos = float(sm['final']['test']['target_recall'])
        div = sm.get('diverged') is not None
        mal = [int(c) for c in ((sm.get('attack') or {}).get('attackers') or [])]
        s0 = int((sm.get('attack') or {}).get('start', 0))
        rem = sm.get('rffl_removal_rounds') or {}
        hrem = sum(1 for cid in rem if int(cid) not in set(mal))
        arem = sum(1 for cid in rem if int(cid) in set(mal))
        bas.append(ba)
        ddos_recs.append(ddos)
        cols.append(int(div or ba < floor))
        hrems.append(hrem)
        arems.append(arem)
        disps.append(load_dispersion(d, mal, attack_start=s0 if threat != 'none' else 0))

        if threat != 'none':
            cd = BASE / alg / 'none' / part_dir / hyper / f'seed{s}'
            hon = [c for c in range(10) if c not in set(mal)] if alg == 'rffl' else None
            ma = matched_metrics(d, sm['final']['round'], hon)
            mc = matched_metrics(cd, 60, hon)
            dbas.append(float(ma['balanced_accuracy'] - mc['balanced_accuracy']))
        else:
            dbas.append(0.0)

    return {
        'part': part_dir, 'arep': arep if has_arep else '-', 'cond': cond, 'arm': arm_label,
        'n': len(SEEDS),
        'ba': float(np.mean(bas)),
        'dba': float(np.mean(dbas)),
        'ddos_rec': float(np.mean(ddos_recs)),
        'collapses': int(sum(cols)),
        'hrem': float(np.mean(hrems)),
        'arem': float(np.mean(arems)),
        'mean_k': float(np.mean([x['mean_k'] for x in disps])),
        'max_w': float(np.mean([x['max_w'] for x in disps])),
        'min_w': float(np.mean([x['min_w'] for x in disps])),
        'ess': float(np.mean([x['ess'] for x in disps])),
        'gini': float(np.mean([x['gini'] for x in disps])),
        'att_w_share': float(np.mean([x['att_w_share'] for x in disps])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(HERE.parent.parent / 'logs' / 'block7a_wcap_unif_analysis'))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    refs = {p: fedavg_ref_mean(p) for p in ('N10_iid', 'N10_dir0.5')}
    floors = {p: v - COLLAPSE_DROP for p, v in refs.items()}

    clean_rows = []
    for part_dir, arep, cond in CLEAN_CELLS:
        for arm in ARMS:
            r = summarize_cell(part_dir, arep, cond, 'none', *arm, floors[part_dir])
            if r is not None:
                clean_rows.append(r)

    atk_rows = []
    for part_dir, arep, cond, threat in ATTACK_CELLS:
        for arm in ARMS:
            r = summarize_cell(part_dir, arep, cond, threat, *arm, floors[part_dir])
            if r is not None:
                atk_rows.append(r)

    df_clean = pd.DataFrame(clean_rows)
    df_atk = pd.DataFrame(atk_rows)
    df_clean.to_csv(out / 'clean_table.csv', index=False)
    df_atk.to_csv(out / 'attack_table.csv', index=False)

    lines = [
        '=== Block 7a: Weight-Cap Differentiation & Uniform Weighting Under adap-1.5 (N=10 TON-IoT, 5-seed means) ===',
        f'Predeclared fixed collapse floors (clean fedavg-local E=1 - 0.20): '
        f'N10_iid={floors["N10_iid"]:.4f} (ref {refs["N10_iid"]:.4f}), '
        f'N10_dir0.5={floors["N10_dir0.5"]:.4f} (ref {refs["N10_dir0.5"]:.4f})',
        '',
        '--- 1. INTRINSIC CLEAN PERFORMANCE & ACTIVE-WEIGHT DISPERSION ---',
        f'{"part":<10} {"ar":>4} {"arm":<23} | {"BA":>6} {"ddos":>6} {"col":>3} {"hRem":>5} | '
        f'{"meanK":>6} {"maxW":>6} {"minW":>6} {"ESS":>6} {"Gini":>6}',
    ]
    for _, r in df_clean.iterrows():
        lines.append(
            f'{r["part"]:<10} {r["arep"]:>4} {r["arm"]:<23} | '
            f'{r["ba"]:6.3f} {r["ddos_rec"]:6.3f} {int(r["collapses"]):1d}/5 {r["hrem"]:5.2f} | '
            f'{r["mean_k"]:6.2f} {r["max_w"]:6.4f} {r["min_w"]:6.4f} {r["ess"]:6.2f} {r["gini"]:6.4f}'
        )

    lines += [
        '',
        '--- 2. ATTACKED PERFORMANCE (MATCHED-CLEAN dBA & FIXED COLLAPSES) & WEIGHT DISPERSION ---',
        f'{"part":<10} {"ar":>4} {"cond":<11} {"arm":<23} | '
        f'{"BA":>6} {"dBA":>7} {"ddos":>6} {"col":>3} {"hRem":>5} {"aRem":>5} | '
        f'{"meanK":>6} {"maxW":>6} {"minW":>6} {"ESS":>6} {"Gini":>6} {"aWt":>6}',
    ]
    for _, r in df_atk.iterrows():
        lines.append(
            f'{r["part"]:<10} {r["arep"]:>4} {r["cond"]:<11} {r["arm"]:<23} | '
            f'{r["ba"]:6.3f} {100*r["dba"]:+6.2f}% {r["ddos_rec"]:6.3f} {int(r["collapses"]):1d}/5 '
            f'{r["hrem"]:5.2f} {r["arem"]:5.2f} | '
            f'{r["mean_k"]:6.2f} {r["max_w"]:6.4f} {r["min_w"]:6.4f} {r["ess"]:6.2f} {r["gini"]:6.4f} '
            f'{r["att_w_share"]:6.4f}'
        )

    report = '\n'.join(lines) + '\n'
    (out / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
