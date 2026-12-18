"""Block 1 analysis: Defense scaling (N in {5, 10, 20}), combined wcap-1 + adap-1.5, sign-flip check, and dir0.1
heterogeneity check on TON-IoT (5 seeds).

    .venv/bin/python scripts/block1_defenses_analysis.py ../../logs/block1_defenses_analysis

Reports separately:
  1. Intrinsic clean-condition performance (fixed collapse rule vs clean fedavg-local E=1 floor, honest removals,
     clip/cap rates, largest-honest vs median-honest clean BA under dir0.5 and dir0.1).
  2. Attack-induced performance under continuous MR (s/T in {0, 0.5}) and continuous SF (s/T = 0.5), reporting BOTH
     the fixed collapse rule and matched-clean relative drop (delta BA vs each defense's own matched clean baseline),
     plus attacker ordinary vs counterfactual cosine, attacker weight, and honest removals.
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

DEFENSES = [
    ('baseline', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}'),
    ('wcap-1', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap1'),
    ('adap-1.5', 'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}'),
    ('wcap1+adap1.5', 'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}_wcap1'),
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


def resolve_attack_dir(threat, N, part, hyper, seed, dname):
    """Prefer exact hyper dir; for baseline MR falls back to _cfdiag if cos_cf is needed."""
    d = BASE / 'rffl' / threat / f'N{N}_{part}' / hyper / f'seed{seed}'
    if dname == 'baseline' and threat.startswith('mr-'):
        d_cf = BASE / 'rffl' / threat / f'N{N}_{part}' / (hyper + '_cfdiag') / f'seed{seed}'
        if (d_cf / 'summary.json').exists():
            return d_cf
    return d


def load_mat(d, name):
    p = Path(d) / f'{name}.csv'
    if not p.exists():
        return None
    return pd.read_csv(p).iloc[:, 1:].to_numpy(dtype=float)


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


def largest_vs_median_client_ba(run_dir, T):
    st = json.loads((run_dir / 'settings.json').read_text())
    sizes = st['partition']['sizes']
    df = pd.read_csv(run_dir / 'test_participants.csv')
    sub = df[(df['split'] == 'test') & (df['round'] == T)]
    if sub.empty:
        return float('nan'), float('nan')
    ba_by_c = {int(r['client']): float(r['balanced_accuracy']) for _, r in sub.iterrows()}
    order = sorted(ba_by_c.keys(), key=lambda c: sizes[c])
    largest = ba_by_c[order[-1]]
    med = ba_by_c[order[len(order) // 2]]
    return largest, med


def collect_clean():
    cells = [
        (5, 'iid', '0.95'), (5, 'dir0.5', '0.95'), (5, 'dir0.1', '0.95'),
        (10, 'iid', '0.95'), (10, 'dir0.5', '0.95'), (10, 'dir0.5', '0.5'), (10, 'dir0.1', '0.95'),
        (20, 'iid', '0.95'), (20, 'dir0.5', '0.95'), (20, 'dir0.1', '0.95'),
    ]
    rows = []
    for N, part, arep in cells:
        ref = fedavg_ref_mean(N, part)
        floor = ref - COLLAPSE_DROP
        for dname, htmpl in DEFENSES:
            hyper = htmpl.format(arep=arep)
            bas, f1s, cols, rems, clips, caps, lg_bas, md_bas = [], [], [], [], [], [], [], []
            for s in SEEDS:
                d = BASE / 'rffl' / 'none' / f'N{N}_{part}' / hyper / f'seed{s}'
                if not (d / 'summary.json').exists():
                    continue
                sm = json.loads((d / 'summary.json').read_text())
                ba = sm['final']['test']['balanced_accuracy']
                f1 = sm['final']['test']['macro_f1']
                div = sm.get('diverged') is not None
                bas.append(ba)
                f1s.append(f1)
                cols.append(int(div or ba < floor))
                rems.append(len(sm.get('rffl_removal_rounds') or {}))
                cl = sm.get('clipping') or {}
                wc = sm.get('weight_cap') or {}
                clips.append(cl.get('honest_clip_rate', float('nan')))
                caps.append(wc.get('honest_cap_rate', 0.0))
                lg, md = largest_vs_median_client_ba(d, sm['final']['round'])
                lg_bas.append(lg)
                md_bas.append(md)
            if not bas:
                continue
            rows.append({
                'N': N, 'part': part, 'arep': arep, 'defense': dname, 'n_seeds': len(bas),
                'fedavg_ref': ref, 'collapse_floor': floor,
                'clean_ba': float(np.mean(bas)), 'clean_ba_std': float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
                'clean_f1': float(np.mean(f1s)),
                'fixed_collapses': int(sum(cols)),
                'mean_hon_removed': float(np.mean(rems)),
                'hon_clip_rate': _nanmean(clips),
                'hon_cap_rate': _nanmean(caps),
                'largest_hon_ba': _nanmean(lg_bas),
                'median_hon_ba': _nanmean(md_bas),
            })
    return pd.DataFrame(rows)


def collect_attack():
    specs = []
    for N in (5, 10, 20):
        for part in ('iid', 'dir0.5'):
            specs.append((N, part, '0.95', f'mr-ddos_g{N}_k1_s0_cont', 'MR', '0'))
            specs.append((N, part, '0.95', f'mr-ddos_g{N}_k1_s0.5_cont', 'MR', '0.5'))
            specs.append((N, part, '0.95', 'sf-l1_k1_s0.5_cont', 'SF', '0.5'))
    specs.append((10, 'dir0.5', '0.5', 'mr-ddos_g10_k1_s0.5_cont', 'MR', '0.5'))
    specs.append((10, 'dir0.1', '0.95', 'mr-ddos_g10_k1_s0.5_cont', 'MR', '0.5'))

    rows = []
    for N, part, arep, threat, atk_short, sfrac in specs:
        ref = fedavg_ref_mean(N, part)
        floor = ref - COLLAPSE_DROP
        for dname, htmpl in DEFENSES:
            hyper = htmpl.format(arep=arep)
            bas, dbas, f1s, cols, divs, hrems, arems = [], [], [], [], [], [], []
            att_w, att_cos, att_cf, hclip, mclip, mcap = [], [], [], [], [], []
            for s in SEEDS:
                da = resolve_attack_dir(threat, N, part, hyper, s, dname)
                dc = BASE / 'rffl' / 'none' / f'N{N}_{part}' / hyper / f'seed{s}'
                if not (da / 'summary.json').exists() or not (dc / 'summary.json').exists():
                    continue
                sa = json.loads((da / 'summary.json').read_text())
                st = json.loads((da / 'settings.json').read_text())
                ai = st['attack_info']
                mal = ai['attackers']
                honest = [c for c in range(N) if c not in mal]
                s0, s1 = ai['start'], ai['end']
                T = st['rounds']
                div = sa.get('diverged') is not None
                last_a = sa['final']['round'] if div else T
                ma = matched_metrics(da, last_a, honest)
                mc = matched_metrics(dc, T, honest)
                ba = ma['balanced_accuracy']
                bas.append(ba)
                dbas.append(ba - mc['balanced_accuracy'])
                f1s.append(ma['macro_f1'])
                cols.append(int(div or ba < floor))
                divs.append(int(div))
                rem = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
                hrems.append(sum(1 for c in honest if c in rem))
                arems.append(int(any(c in rem for c in mal)))
                W = load_mat(da, 'weight')
                C = load_mat(da, 'cos')
                CF = load_mat(da, 'cos_cf')
                att_w.append(seg_mean(W[:, mal].sum(1) if W is not None else None, s0, s1))
                att_cos.append(seg_mean(C[:, mal].mean(1) if C is not None else None, s0, s1))
                att_cf.append(seg_mean(CF[:, mal].mean(1) if CF is not None else None, s0, s1))
                cl = sa.get('clipping') or {}
                wc = sa.get('weight_cap') or {}
                hclip.append(cl.get('honest_clip_rate_during_attack', float('nan')))
                mclip.append(cl.get('malicious_clip_rate_during_attack', float('nan')))
                mcap.append(wc.get('malicious_cap_rate', 0.0))
            if not bas:
                continue
            rows.append({
                'N': N, 'part': part, 'arep': arep, 'attack': atk_short, 's_frac': sfrac,
                'defense': dname, 'n_seeds': len(bas),
                'att_ba': float(np.mean(bas)),
                'delta_ba_vs_clean': float(np.mean(dbas)),
                'att_f1': float(np.mean(f1s)),
                'fixed_collapses': int(sum(cols)),
                'diverged': int(sum(divs)),
                'mean_hon_removed': float(np.mean(hrems)),
                'att_removed_cnt': int(sum(arems)),
                'att_weight_dur': _nanmean(att_w),
                'att_cos_dur': _nanmean(att_cos),
                'att_cos_cf_dur': _nanmean(att_cf),
                'cos_lift': _nanmean(att_cos) - _nanmean(att_cf),
                'hon_clip_dur': _nanmean(hclip),
                'mal_clip_dur': _nanmean(mclip),
                'mal_cap_rate': _nanmean(mcap),
            })
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'block1_defenses_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    df_c = collect_clean()
    df_a = collect_attack()
    df_c.to_csv(out_dir / 'clean_table.csv', index=False)
    df_a.to_csv(out_dir / 'attack_table.csv', index=False)

    lines = ['=== Block 1 Analysis: Defense Scaling (N=5,10,20), Combined wcap-1+adap-1.5, Sign-Flip & dir0.1 ===', '']
    lines.append('1. INTRINSIC CLEAN-CONDITION PERFORMANCE (separate from attacks; fixed floor = FedAvg-local E=1 - 0.20):')
    lines.append(f'{"N":>2} {"part":<6} {"arep":>4} {"defense":<14} {"n":>2} {"clnBA":>6} {"clnF1":>6} {"col":>3} '
                 f'{"hRem":>5} {"hClip":>6} {"hCap":>5} {"lgBA":>6} {"mdBA":>6}')
    for _, r in df_c.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {r.arep:>4} {r.defense:<14} {int(r.n_seeds):>2d} '
                     f'{r.clean_ba:>6.3f} {r.clean_f1:>6.3f} {int(r.fixed_collapses):>3d} '
                     f'{r.mean_hon_removed:>5.2f} {r.hon_clip_rate:>6.2f} {r.hon_cap_rate:>5.2f} '
                     f'{r.largest_hon_ba:>6.3f} {r.median_hon_ba:>6.3f}')
    lines.append('')
    lines.append('2. ATTACK-INDUCED PERFORMANCE (matched-clean dBA on identical honest sets + fixed collapses):')
    lines.append(f'{"N":>2} {"part":<6} {"arep":>4} {"atk":<3} {"s/T":>3} {"defense":<14} {"n":>2} '
                 f'{"attBA":>6} {"dBA":>7} {"col":>3} {"hRem":>5} {"aRem":>4} {"aWt":>5} '
                 f'{"aCos":>6} {"aCF":>6} {"hClp":>5} {"mClp":>5}')
    for _, r in df_a.iterrows():
        lines.append(f'{int(r.N):>2d} {r.part:<6} {r.arep:>4} {r.attack:<3} {r.s_frac:>3} {r.defense:<14} '
                     f'{int(r.n_seeds):>2d} {r.att_ba:>6.3f} {100*r.delta_ba_vs_clean:>+6.1f}% '
                     f'{int(r.fixed_collapses):>3d} {r.mean_hon_removed:>5.2f} {int(r.att_removed_cnt):>4d} '
                     f'{r.att_weight_dur:>5.2f} {r.att_cos_dur:>+6.2f} {r.att_cos_cf_dur:>+6.2f} '
                     f'{r.hon_clip_dur:>5.2f} {r.mal_clip_dur:>5.2f}')
    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
