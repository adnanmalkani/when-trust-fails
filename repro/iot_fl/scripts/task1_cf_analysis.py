"""Read-only analysis of Task 1: RFFL scaled model replacement self-reinforcing trust diagnostic.

    .venv/bin/python scripts/task1_cf_analysis.py ../../logs/task1_cf_analysis

Compares the attacker's per-round cosine similarity against:
  1. the ordinary aggregate u (including the attacker)          -> cos.csv
  2. the counterfactual aggregate u_{-a} (excluding attacker)   -> cos_cf.csv

Reports both:
  1. The predeclared fixed collapse rule (final test BA < mean(matching clean FedAvg-local) - 0.20),
     separating clean RFFL intrinsic collapse from attacked RFFL collapse.
  2. The performance drop relative to RFFL's own matched clean baseline (matched honest client sets).

Also checks exact parity with the existing Tier 2 model-replacement runs (without --tag cfdiag).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import matched_metrics, paired_tier2  # noqa: E402
from iot_fl.gridrun import job_dir  # noqa: E402
from iot_fl.grids import GRIDS  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
_REF_CACHE = {}


def parts(d):
    p = Path(d)
    return p.parents[4], p.parts[-5], p.parts[-4], p.parts[-3], p.parts[-2], int(p.parts[-1][4:])


def clean_rffl_of(d):
    base, alg, threat, cell, hyper, seed = parts(d)
    assert hyper.endswith('_cfdiag'), hyper
    clean_hyper = hyper[:-len('_cfdiag')]
    return base / alg / 'none' / cell / clean_hyper / f'seed{seed}'


def tier2_twin_of(d):
    base, alg, threat, cell, hyper, seed = parts(d)
    assert hyper.endswith('_cfdiag'), hyper
    return base / alg / threat / cell / hyper[:-len('_cfdiag')] / f'seed{seed}'


def fedavg_ref_mean(base, cell):
    key = (str(base), cell)
    if key not in _REF_CACHE:
        hs = sorted((base / 'fedavg-local' / 'none' / cell).glob('*'))
        assert len(hs) == 1, hs
        vals = [json.loads((hs[0] / f'seed{k}' / 'summary.json').read_text())['final']['test']['balanced_accuracy']
                for k in SEEDS]
        _REF_CACHE[key] = float(np.mean(vals))
    return _REF_CACHE[key]


def load_mat(d, name):
    return pd.read_csv(Path(d) / f'{name}.csv').iloc[:, 1:].to_numpy(dtype=float)


def seg_mean(x, a, b):
    a, b = max(a, 0), min(b, len(x))
    if b <= a:
        return np.nan
    v = x[a:b]
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'task1_cf_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = GRIDS['task1-cf-mr'](SEEDS)
    rows = []
    traj_rows = []
    parity_checked = 0
    parity_exact = 0
    parity_mismatches = []

    for j in jobs:
        d = job_dir(j)[0]
        if not (d / 'summary.json').exists():
            raise SystemExit(f'missing completed run: {d}')
        clean = clean_rffl_of(d)
        if not (clean / 'summary.json').exists():
            raise SystemExit(f'missing matching clean run: {clean}')

        # Byte-for-byte parity check against existing Tier 2 run if present
        twin = tier2_twin_of(d)
        if (twin / 'summary.json').exists():
            parity_checked += 1
            same = True
            for fn in ('cos.csv', 'weight.csv', 'trust.csv', 'q.csv', 'q_applied.csv', 'test.csv',
                       'test_participants.csv'):
                if (d / fn).read_bytes() != (twin / fn).read_bytes():
                    same = False
                    parity_mismatches.append((str(d), fn))
            if same:
                parity_exact += 1

        base, alg, threat, cell, hyper, seed = parts(d)
        st = json.loads((d / 'settings.json').read_text())
        sa = json.loads((d / 'summary.json').read_text())
        ai = st['attack_info']
        mal = ai['attackers'][0]
        N = st['N']
        honest = [c for c in range(N) if c != mal]
        s0, s1 = ai['start'], ai['end']
        T = st['rounds']
        clip = float(st['clip'])
        part_name = cell.split('_', 1)[1]

        cos_ord = load_mat(d, 'cos')
        cos_cf = load_mat(d, 'cos_cf')
        norm_pre = load_mat(d, 'norm')
        norm_post = np.minimum(norm_pre, clip)
        weight = load_mat(d, 'weight')
        trust = load_mat(d, 'trust')
        trust_c = load_mat(clean, 'trust')
        weight_c = load_mat(clean, 'weight')

        att_cos = cos_ord[:, mal]
        att_cf = cos_cf[:, mal]
        att_lift = att_cos - att_cf
        hon_cos = cos_ord[:, honest].mean(axis=1)
        hon_cf = cos_cf[:, honest].mean(axis=1)
        hon_med_norm = np.median(norm_post[:, honest], axis=1)
        norm_ratio = norm_post[:, mal] / np.maximum(hon_med_norm, 1e-12)

        for t in range(T):
            traj_rows.append(dict(
                N=N, partition=part_name, alpha_rep=st['alpha_rep'], sfrac=float(ai['switch_frac']),
                seed=seed, round=t, attacking=int(s0 <= t < s1),
                att_cos=float(att_cos[t]), att_cos_cf=float(att_cf[t]), att_lift=float(att_lift[t]),
                hon_cos=float(hon_cos[t]), hon_cos_cf=float(hon_cf[t]),
                att_weight=float(weight[t, mal]), att_trust=float(trust[t, mal]),
                att_norm_post=float(norm_post[t, mal]), hon_norm_post_med=float(hon_med_norm[t]),
                norm_ratio=float(norm_ratio[t]),
            ))

        # Outcome metrics: matched clean vs attacked + predeclared fixed collapse rule (clean vs attacked separated)
        ref = fedavg_ref_mean(base, cell)
        p2 = paired_tier2(d, clean)
        ma_fin = matched_metrics(d, T, honest)
        mc_fin = matched_metrics(clean, T, honest)
        # Clean RFFL full-set final BA (for intrinsic clean collapse check under the predeclared fixed rule)
        sc_sum = json.loads((clean / 'summary.json').read_text())
        clean_full_ba = sc_sum['final']['test']['balanced_accuracy']
        att_ba = sa['final']['test']['balanced_accuracy']
        d_ba = p2['damage']['final']['d_balanced_accuracy']
        d_ddos_norm = p2['damage']['final'].get('d_target_to_normal', np.nan)
        rem_a = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
        rem_c = {int(k): v for k, v in (sc_sum.get('rffl_removal_rounds') or {}).items()}

        atk_slice = slice(s0, s1)
        late_lo = max(s0, T - 10)
        early_hi = min(s1, s0 + 10)
        valid_atk = ~np.isnan(att_cf[atk_slice])
        n_cf_nan_atk = int((~valid_atk).sum())
        rows.append(dict(
            N=N, partition=part_name, alpha_rep=float(st['alpha_rep']), sfrac=float(ai['switch_frac']),
            seed=seed, attacker=mal,
            # Cosines before attack (when s > 0)
            cos_pre=seg_mean(att_cos, 0, s0),
            cos_cf_pre=seg_mean(att_cf, 0, s0),
            lift_pre=seg_mean(att_lift, 0, s0),
            # Cosines during attack (full window, early 10 rounds, late rounds [50, 60))
            cos_during=seg_mean(att_cos, s0, s1),
            cos_cf_during=seg_mean(att_cf, s0, s1),
            lift_during=seg_mean(att_lift, s0, s1),
            cos_early10=seg_mean(att_cos, s0, early_hi),
            cos_cf_early10=seg_mean(att_cf, s0, early_hi),
            lift_early10=seg_mean(att_lift, s0, early_hi),
            cos_late10=seg_mean(att_cos, late_lo, s1),
            cos_cf_late10=seg_mean(att_cf, late_lo, s1),
            lift_late10=seg_mean(att_lift, late_lo, s1),
            # Sign flip & lift frequencies during attack (over rounds where u_cf is defined)
            n_cf_nan_atk=n_cf_nan_atk,
            frac_lift_pos=float(np.mean(att_lift[atk_slice][valid_atk] > 0)) if valid_atk.any() else np.nan,
            frac_sign_flip=float(np.mean((att_cos[atk_slice][valid_atk] > 0) & (att_cf[atk_slice][valid_atk] <= 0)))
            if valid_atk.any() else np.nan,
            frac_cf_neg=float(np.mean(att_cf[atk_slice][valid_atk] < 0)) if valid_atk.any() else np.nan,
            frac_ord_neg=float(np.mean(att_cos[atk_slice] < 0)),
            # Honest client cosines during attack
            hon_cos_during=seg_mean(hon_cos, s0, s1),
            hon_cos_cf_during=seg_mean(hon_cf, s0, s1),
            # Norm ratio & reputation/weight dynamics
            norm_ratio_during=seg_mean(norm_ratio, s0, s1),
            norm_ratio_late10=seg_mean(norm_ratio, late_lo, s1),
            trust_during=seg_mean(trust[:, mal], s0, s1),
            trust_clean_during=seg_mean(trust_c[:, mal], s0, s1),
            trust_ratio_vs_clean=seg_mean(trust[:, mal], s0, s1) / max(seg_mean(trust_c[:, mal], s0, s1), 1e-12),
            weight_during=seg_mean(weight[:, mal], s0, s1),
            weight_clean_during=seg_mean(weight_c[:, mal], s0, s1),
            weight_ratio_vs_clean=seg_mean(weight[:, mal], s0, s1) / max(seg_mean(weight_c[:, mal], s0, s1), 1e-12),
            att_removed=int(mal in rem_a),
            att_removed_clean=int(mal in rem_c),
            hon_removed=sum(1 for c in rem_a if c != mal),
            hon_removed_clean=sum(1 for c in rem_c if c != mal),
            # Outcome metrics: clean vs attacked strictly separated
            fedavg_ref_ba=ref,
            clean_matched_ba=mc_fin['balanced_accuracy'],
            clean_full_ba=clean_full_ba,
            att_matched_ba=att_ba,
            d_ba=d_ba,
            d_ddos_to_normal=d_ddos_norm,
            clean_fixed_collapsed=int(clean_full_ba < ref - 0.20),
            att_fixed_collapsed=int(att_ba < ref - 0.20 or bool(sa.get('diverged'))),
            att_rel_collapsed=int(d_ba < -0.20 or bool(sa.get('diverged'))),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'task1_runs.csv', index=False)
    pd.DataFrame(traj_rows).to_csv(out_dir / 'task1_round_trajectory.csv', index=False)

    # Cell-level aggregation (median [q25, q75] over 5 seeds)
    grp_cols = ['N', 'partition', 'alpha_rep', 'sfrac']
    cell_rows = []
    for key, g in df.groupby(grp_cols, sort=True):
        N, part_name, arep, sfrac = key
        rec = dict(N=N, partition=part_name, alpha_rep=arep, sfrac=sfrac, n_seeds=len(g))
        for col in ('cos_pre', 'cos_cf_pre', 'lift_pre', 'cos_during', 'cos_cf_during', 'lift_during',
                    'cos_late10', 'cos_cf_late10', 'lift_late10', 'frac_lift_pos', 'frac_sign_flip',
                    'frac_cf_neg', 'frac_ord_neg', 'norm_ratio_during', 'norm_ratio_late10',
                    'trust_ratio_vs_clean', 'weight_ratio_vs_clean',
                    'clean_matched_ba', 'att_matched_ba', 'd_ba', 'd_ddos_to_normal'):
            vals = g[col].dropna().to_numpy()
            if len(vals):
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                rec[col + '_med'] = float(med)
                rec[col + '_q25'] = float(q25)
                rec[col + '_q75'] = float(q75)
            else:
                rec[col + '_med'] = rec[col + '_q25'] = rec[col + '_q75'] = np.nan
        rec['att_removed'] = int(g['att_removed'].sum())
        rec['clean_fixed_coll'] = int(g['clean_fixed_collapsed'].sum())
        rec['att_fixed_coll'] = int(g['att_fixed_collapsed'].sum())
        rec['att_rel_coll'] = int(g['att_rel_collapsed'].sum())
        rec['fedavg_ref_ba'] = float(g['fedavg_ref_ba'].iloc[0])
        cell_rows.append(rec)
    cdf = pd.DataFrame(cell_rows)
    cdf.to_csv(out_dir / 'task1_cells.csv', index=False)

    # Human-readable summary report
    lines = []
    lines.append('Task 1: Self-Reinforcing Trust Diagnostic (RFFL Scaled Model Replacement on TON-IoT)')
    lines.append('=' * 86)
    lines.append(f'Runs analysed: {len(df)} (16 cells x 5 seeds).')
    lines.append(f'Tier 2 byte-for-byte parity check: {parity_exact}/{parity_checked} exact matches'
                 + (f' (MISMATCHES: {parity_mismatches})' if parity_mismatches else ' (0 mismatches).'))
    lines.append('')
    lines.append('Overall summary across all 80 runs (median [IQR]):')
    for label, col in [
        ('Attacker ordinary cos (during attack)     ', 'cos_during'),
        ('Attacker counterfactual cos (during)      ', 'cos_cf_during'),
        ('Self-reinforcement lift (cos - cos_cf)    ', 'lift_during'),
        ('Attacker ordinary cos (late rounds 50-59) ', 'cos_late10'),
        ('Attacker counterfactual cos (rounds 50-59)', 'cos_cf_late10'),
        ('Self-reinforcement lift (rounds 50-59)    ', 'lift_late10'),
        ('Post-clip norm ratio att/honest (late 10) ', 'norm_ratio_late10'),
        ('Attacker trust ratio vs clean (during)    ', 'trust_ratio_vs_clean'),
        ('Attacker weight ratio vs clean (during)   ', 'weight_ratio_vs_clean'),
        ('Attacked - matched clean BA (pp)          ', 'd_ba'),
    ]:
        v = df[col].dropna().to_numpy()
        scale = 100.0 if col == 'd_ba' else 1.0
        q25, med, q75 = np.percentile(v * scale, [25, 50, 75])
        lines.append(f'  {label}: {med:+.4f} [{q25:+.4f}, {q75:+.4f}]')
    lines.append(f'  Pre-attack baseline (s/T=0.5, 50 runs)    : '
                 f'cos {df["cos_pre"].median():+.4f}, cos_cf {df["cos_cf_pre"].median():+.4f}, '
                 f'lift {df["lift_pre"].median():+.4f}')
    lines.append(f'  Rounds with lift > 0 (median across runs) : {df["frac_lift_pos"].median():.1%}')
    lines.append(f'  Rounds with cos>0 & cos_cf<=0 (sign flip) : {df["frac_sign_flip"].median():.1%} '
                 f'(mean {df["frac_sign_flip"].mean():.1%})')
    nan_runs = df[df['n_cf_nan_atk'] > 0]
    lines.append(f'  Runs with all honest weight = 0 (cf NaN)  : {len(nan_runs)}/{len(df)} '
                 f'(total {int(df["n_cf_nan_atk"].sum())} attack rounds)')
    for _, nr in nan_runs.iterrows():
        lines.append(f'    - N={int(nr.N)} {nr.partition} arep={nr.alpha_rep} s/T={nr.sfrac} seed={int(nr.seed)}: '
                     f'{int(nr.n_cf_nan_atk)} NaN rounds, hon_removed={int(nr.hon_removed)}/{int(nr.N)-1}')
    lines.append('')
    lines.append('Collapse counts across 80 runs (clean intrinsic vs attacked separated):')
    lines.append(f'  Clean RFFL (predeclared fixed rule < FedAvg - 0.20) : {int(df["clean_fixed_collapsed"].sum())}/80')
    lines.append(f'  Attacked RFFL (predeclared fixed rule)              : {int(df["att_fixed_collapsed"].sum())}/80')
    lines.append(f'  Attacked RFFL (drop > 20 pp vs matched clean RFFL)  : {int(df["att_rel_collapsed"].sum())}/80')
    lines.append('')
    lines.append('Per-cell table (median over 5 seeds):')
    hdr = (f'{"N":>2} {"part":>6} {"arep":>4} {"s/T":>4} | '
           f'{"cos":>6} {"cos_cf":>6} {"lift":>6} | {"late_c":>6} {"late_cf":>7} {"l_lift":>6} | '
           f'{"sgnFlp":>6} {"nRatL":>5} {"tr/cln":>6} | '
           f'{"clnBA":>5} {"attBA":>5} {"dBApp":>6} | {"clnC":>4} {"fixC":>4} {"relC":>4}')
    lines.append(hdr)
    lines.append('-' * len(hdr))
    for _, r in cdf.iterrows():
        lines.append(
            f'{int(r.N):>2} {r.partition:>6} {r.alpha_rep:>4.2f} {r.sfrac:>4.2g} | '
            f'{r.cos_during_med:>+6.3f} {r.cos_cf_during_med:>+6.3f} {r.lift_during_med:>+6.3f} | '
            f'{r.cos_late10_med:>+6.3f} {r.cos_cf_late10_med:>+7.3f} {r.lift_late10_med:>+6.3f} | '
            f'{r.frac_sign_flip_med:>5.0%} {r.norm_ratio_late10_med:>5.2f} {r.trust_ratio_vs_clean_med:>6.2f} | '
            f'{r.clean_matched_ba_med:>5.3f} {r.att_matched_ba_med:>5.3f} {100*r.d_ba_med:>+6.1f} | '
            f'{int(r.clean_fixed_coll):>2}/5 {int(r.att_fixed_coll):>2}/5 {int(r.att_rel_coll):>2}/5'
        )

    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
