"""Read-only analysis of Task 2: Weight cap (c in {1, 1.5, 2, 3}) and adaptive clipping (lambda in {1, 1.5, 2, 3})
on 10-client TON-IoT (RFFL, 5 reporting seeds).

    .venv/bin/python scripts/task2_defense_analysis.py ../../logs/task2_defense_analysis

Reports separately:
  1. Intrinsic clean-condition performance (including predeclared fixed collapse count and largest-honest vs.
     median-honest breakout for cap-hit rate, clipping frequency, and clean BA under dir0.5 and iid).
  2. Attacked performance under scaled model replacement (both the predeclared fixed collapse rule and the drop
     relative to each defense's own matched clean baseline on identical honest client sets), alongside self-reinforcing
     cosine lift (cos - cos_cf), honest vs. malicious clipping frequencies, and the Task 1 seed-5 runaway takeover cell.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import matched_metrics, paired_tier2  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
BASE_ROOT = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
_REF_CACHE = {}

CONFIGS = [
    ('baseline', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}', '_cfdiag'),
    ('wcap-1', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap1', ''),
    ('wcap-1.5', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap1.5', ''),
    ('wcap-2', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap2', ''),
    ('wcap-3', 'lr0.5_b32_E1_T60_clip3.0675_arep{arep}_wcap3', ''),
    ('adap-1', 'lr0.5_b32_E1_T60_clip-med1_arep{arep}', ''),
    ('adap-1.5', 'lr0.5_b32_E1_T60_clip-med1.5_arep{arep}', ''),
    ('adap-2', 'lr0.5_b32_E1_T60_clip-med2_arep{arep}', ''),
    ('adap-3', 'lr0.5_b32_E1_T60_clip-med3_arep{arep}', ''),
]

CLEAN_CELLS = [('iid', '0.95'), ('dir0.5', '0.95'), ('dir0.5', '0.5')]
ATTACK_CELLS = [
    ('iid', '0.95', '0'),
    ('iid', '0.95', '0.5'),
    ('dir0.5', '0.95', '0'),
    ('dir0.5', '0.95', '0.5'),
    ('dir0.5', '0.5', '0.5'),
]


def fedavg_ref_mean(part):
    if part not in _REF_CACHE:
        hs = sorted((BASE_ROOT / 'fedavg-local' / 'none' / f'N10_{part}').glob('*'))
        assert len(hs) == 1, hs
        vals = [json.loads((hs[0] / f'seed{k}' / 'summary.json').read_text())['final']['test']['balanced_accuracy']
                for k in SEEDS]
        _REF_CACHE[part] = float(np.mean(vals))
    return _REF_CACHE[part]


def load_mat(d, name):
    return pd.read_csv(Path(d) / f'{name}.csv').iloc[:, 1:].to_numpy(dtype=float)


def seg_mean(x, a, b):
    a, b = max(a, 0), min(b, len(x))
    if b <= a:
        return np.nan
    v = x[a:b]
    return float(np.nanmean(v)) if not np.all(np.isnan(v)) else np.nan


def participant_final_ba(run_dir, T):
    df = pd.read_csv(Path(run_dir) / 'test_participants.csv')
    sub = df[(df['split'] == 'test') & (df['round'] == T)]
    return {int(r['client']): float(r['balanced_accuracy']) for _, r in sub.iterrows()}


def collect_clean():
    rows = []
    for part, arep in CLEAN_CELLS:
        ref = fedavg_ref_mean(part)
        for cfg_name, hyper_tpl, _ in CONFIGS:
            hyper = hyper_tpl.format(arep=arep)
            for seed in SEEDS:
                d = BASE_ROOT / 'rffl' / 'none' / f'N10_{part}' / hyper / f'seed{seed}'
                if not (d / 'summary.json').exists():
                    raise SystemExit(f'missing clean run: {d}')
                st = json.loads((d / 'settings.json').read_text())
                sa = json.loads((d / 'summary.json').read_text())
                T = st['rounds']
                clients = pd.read_csv(d / 'clients.csv')
                n_rows = clients['n_rows'].to_numpy()
                largest_c = int(np.argmax(n_rows))
                ba_by_c = participant_final_ba(d, T)
                all_bas = np.array([ba_by_c[c] for c in range(10)], dtype=float)
                clipped = load_mat(d, 'clipped')
                per_clip = clipped.mean(axis=0)
                if (d / 'capped.csv').exists():
                    per_cap = load_mat(d, 'capped').mean(axis=0)
                else:
                    per_cap = np.zeros(10, dtype=float)
                if (d / 'defense.csv').exists():
                    dfd = pd.read_csv(d / 'defense.csv')
                    ct_med = float(dfd['clip_threshold'].median()) if dfd['clip_threshold'].notna().any() else float(st['clip'])
                    infeas = int(dfd['cap_infeasible'].fillna(0).sum())
                else:
                    ct_med = float(st['clip'])
                    infeas = 0
                rem = sa.get('rffl_removal_rounds') or {}
                fin_ba = sa['final']['test']['balanced_accuracy']
                rows.append(dict(
                    partition=part, alpha_rep=float(arep), config=cfg_name, seed=seed,
                    fedavg_ref_ba=ref, clean_ba=fin_ba,
                    clean_fixed_collapsed=int(fin_ba < ref - 0.20 or bool(sa.get('diverged'))),
                    hon_removed=len(rem),
                    hon_clip_rate=float(per_clip.mean()),
                    hon_cap_rate=float(per_cap.mean()),
                    infeasible_rounds=infeas,
                    clip_thresh_med=ct_med,
                    # Check 3: largest honest client vs median honest client
                    largest_client=largest_c,
                    largest_share=float(n_rows[largest_c] / n_rows.sum()),
                    largest_ba=ba_by_c[largest_c],
                    median_client_ba=float(np.median(all_bas)),
                    largest_clip_rate=float(per_clip[largest_c]),
                    median_client_clip_rate=float(np.median(per_clip)),
                    largest_cap_rate=float(per_cap[largest_c]),
                    median_client_cap_rate=float(np.median(per_cap)),
                    largest_removed=int(str(largest_c) in rem),
                ))
    df = pd.DataFrame(rows)
    # Add delta vs baseline clean RFFL (same partition, alpha_rep, seed)
    base_map = df[df['config'] == 'baseline'].set_index(['partition', 'alpha_rep', 'seed'])['clean_ba'].to_dict()
    df['d_clean_vs_base'] = [r['clean_ba'] - base_map[(r['partition'], r['alpha_rep'], r['seed'])]
                             for _, r in df.iterrows()]
    return df


def collect_attacked():
    rows = []
    for part, arep, sfrac in ATTACK_CELLS:
        ref = fedavg_ref_mean(part)
        threat = f'mr-ddos_g10_k1_s{sfrac}_cont'
        for cfg_name, hyper_tpl, att_suffix in CONFIGS:
            clean_hyper = hyper_tpl.format(arep=arep)
            att_hyper = clean_hyper + att_suffix
            for seed in SEEDS:
                d = BASE_ROOT / 'rffl' / threat / f'N10_{part}' / att_hyper / f'seed{seed}'
                clean = BASE_ROOT / 'rffl' / 'none' / f'N10_{part}' / clean_hyper / f'seed{seed}'
                if not (d / 'summary.json').exists():
                    raise SystemExit(f'missing attacked run: {d}')
                if not (clean / 'summary.json').exists():
                    raise SystemExit(f'missing clean run: {clean}')
                st = json.loads((d / 'settings.json').read_text())
                sa = json.loads((d / 'summary.json').read_text())
                sc = json.loads((clean / 'summary.json').read_text())
                ai = st['attack_info']
                mal = ai['attackers'][0]
                honest = [c for c in range(10) if c != mal]
                s0, s1, T = ai['start'], ai['end'], st['rounds']

                p2 = paired_tier2(d, clean)
                mc_fin = matched_metrics(clean, T, honest)
                att_ba = sa['final']['test']['balanced_accuracy']
                clean_full_ba = sc['final']['test']['balanced_accuracy']
                d_ba = p2['damage']['final']['d_balanced_accuracy']
                d_ddos = p2['damage']['final'].get('d_target_to_normal', np.nan)

                cos_ord = load_mat(d, 'cos')
                cos_cf = load_mat(d, 'cos_cf')
                weight = load_mat(d, 'weight')
                weight_c = load_mat(clean, 'weight')
                trust = load_mat(d, 'trust')
                trust_c = load_mat(clean, 'trust')
                clipped = load_mat(d, 'clipped')

                att_cos = cos_ord[:, mal]
                att_cf = cos_cf[:, mal]
                att_lift = att_cos - att_cf
                late_lo = max(s0, T - 10)
                rem_a = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
                rem_c = {int(k): v for k, v in (sc.get('rffl_removal_rounds') or {}).items()}

                if (d / 'defense.csv').exists():
                    dfd = pd.read_csv(d / 'defense.csv')
                    ct_atk_med = float(dfd.iloc[s0:s1]['clip_threshold'].median()) if dfd['clip_threshold'].notna().any() else float(st['clip'])
                    infeas = int(dfd['cap_infeasible'].fillna(0).sum())
                else:
                    ct_atk_med = float(st['clip'])
                    infeas = 0
                if (d / 'capped.csv').exists():
                    capped = load_mat(d, 'capped')
                    hon_cap_atk = float(capped[s0:s1, honest].mean())
                    mal_cap_atk = float(capped[s0:s1, mal].mean())
                else:
                    hon_cap_atk = mal_cap_atk = 0.0

                rows.append(dict(
                    partition=part, alpha_rep=float(arep), sfrac=float(sfrac), config=cfg_name, seed=seed,
                    attacker=mal, fedavg_ref_ba=ref,
                    clean_matched_ba=mc_fin['balanced_accuracy'],
                    clean_full_ba=clean_full_ba,
                    att_ba=att_ba, d_ba=d_ba, d_ddos_to_normal=d_ddos,
                    clean_fixed_collapsed=int(clean_full_ba < ref - 0.20),
                    att_fixed_collapsed=int(att_ba < ref - 0.20 or bool(sa.get('diverged'))),
                    att_rel_collapsed=int(d_ba < -0.20 or bool(sa.get('diverged'))),
                    cos_during=seg_mean(att_cos, s0, s1),
                    cos_cf_during=seg_mean(att_cf, s0, s1),
                    lift_during=seg_mean(att_lift, s0, s1),
                    cos_late10=seg_mean(att_cos, late_lo, s1),
                    cos_cf_late10=seg_mean(att_cf, late_lo, s1),
                    lift_late10=seg_mean(att_lift, late_lo, s1),
                    n_cf_nan_atk=int(np.isnan(att_cf[s0:s1]).sum()),
                    weight_final=float(weight[-1, mal]),
                    weight_during=seg_mean(weight[:, mal], s0, s1),
                    weight_ratio_vs_clean=seg_mean(weight[:, mal], s0, s1) / max(seg_mean(weight_c[:, mal], s0, s1), 1e-12),
                    trust_ratio_vs_clean=seg_mean(trust[:, mal], s0, s1) / max(seg_mean(trust_c[:, mal], s0, s1), 1e-12),
                    att_removed=int(mal in rem_a),
                    hon_removed=sum(1 for c in rem_a if c != mal),
                    hon_removed_clean=sum(1 for c in rem_c if c != mal),
                    hon_clip_all=float(clipped[:, honest].mean()),
                    mal_clip_all=float(clipped[:, mal].mean()),
                    hon_clip_atk=float(clipped[s0:s1, honest].mean()),
                    mal_clip_atk=float(clipped[s0:s1, mal].mean()),
                    hon_cap_atk=hon_cap_atk,
                    mal_cap_atk=mal_cap_atk,
                    clip_thresh_atk_med=ct_atk_med,
                    infeasible_rounds=infeas,
                ))
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'task2_defense_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    cdf = collect_clean()
    adf = collect_attacked()
    cdf.to_csv(out_dir / 'task2_clean_runs.csv', index=False)
    adf.to_csv(out_dir / 'task2_attacked_runs.csv', index=False)

    cfg_order = [c[0] for c in CONFIGS]
    lines = []
    lines.append('Task 2: Weight Cap & Adaptive Clipping on 10-Client TON-IoT (5 seeds)')
    lines.append('=' * 116)
    lines.append(f'Clean runs: {len(cdf)} (3 cells x 9 configs x 5 seeds); Attacked runs: {len(adf)} (5 cells x 9 configs x 5 seeds).')
    lines.append('')

    # --- Section 1: Clean intrinsic performance + Check 3 largest vs median honest breakout ---
    lines.append('1. CLEAN-CONDITION INTRINSIC PERFORMANCE (no attack; largest honest client vs. median honest client)')
    hdr_c = (f'{"part":>6} {"arep":>4} {"config":>9} | {"clnBA":>5} {"dBase":>6} {"fixC":>4} {"hRem":>4} {"infR":>4} | '
             f'{"lgBA":>5} {"mdBA":>5} | {"lgClp":>5} {"mdClp":>5} | {"lgCap":>5} {"mdCap":>5} | {"Ct":>5}')
    lines.append(hdr_c)
    lines.append('-' * len(hdr_c))
    clean_cell_rows = []
    for part, arep in CLEAN_CELLS:
        for cfg in cfg_order:
            g = cdf[(cdf['partition'] == part) & (cdf['alpha_rep'] == float(arep)) & (cdf['config'] == cfg)]
            rec = dict(partition=part, alpha_rep=float(arep), config=cfg)
            for col in ('clean_ba', 'd_clean_vs_base', 'largest_ba', 'median_client_ba',
                        'largest_clip_rate', 'median_client_clip_rate',
                        'largest_cap_rate', 'median_client_cap_rate', 'clip_thresh_med'):
                q25, med, q75 = np.percentile(g[col], [25, 50, 75])
                rec[col + '_med'], rec[col + '_q25'], rec[col + '_q75'] = float(med), float(q25), float(q75)
            rec['clean_fixed_coll'] = int(g['clean_fixed_collapsed'].sum())
            rec['hon_removed_tot'] = int(g['hon_removed'].sum())
            rec['infeas_tot'] = int(g['infeasible_rounds'].sum())
            clean_cell_rows.append(rec)
            lines.append(
                f'{part:>6} {float(arep):>4.2f} {cfg:>9} | '
                f'{rec["clean_ba_med"]:>5.3f} {100*rec["d_clean_vs_base_med"]:>+6.1f} '
                f'{rec["clean_fixed_coll"]:>2}/5 {rec["hon_removed_tot"]:>4} {rec["infeas_tot"]:>4} | '
                f'{rec["largest_ba_med"]:>5.3f} {rec["median_client_ba_med"]:>5.3f} | '
                f'{rec["largest_clip_rate_med"]:>5.2f} {rec["median_client_clip_rate_med"]:>5.2f} | '
                f'{rec["largest_cap_rate_med"]:>5.2f} {rec["median_client_cap_rate_med"]:>5.2f} | '
                f'{rec["clip_thresh_med_med"]:>5.2f}'
            )
        lines.append('-' * len(hdr_c))
    pd.DataFrame(clean_cell_rows).to_csv(out_dir / 'task2_clean_cells.csv', index=False)
    lines.append('')

    # --- Section 2: Attacked performance (per cell & pooled by config) ---
    lines.append('2. SCALED MODEL REPLACEMENT (gamma=10, k=1, continuous) — POOLED ACROSS ALL 5 CELLS (25 runs/config)')
    hdr_p = (f'{"config":>9} | {"clnBA":>5} {"attBA":>5} {"dBA_pp [IQR]":>20} | {"clnC":>5} {"fixC":>5} {"relC":>5} | '
             f'{"cos":>6} {"cosCF":>6} {"lift":>6} | {"tr/cl":>5} {"aRem":>4} {"hRem":>4} | {"hClp":>5} {"mClp":>5} {"Ct":>5}')
    lines.append(hdr_p)
    lines.append('-' * len(hdr_p))
    pooled_rows = []
    for cfg in cfg_order:
        g = adf[adf['config'] == cfg]
        q25, med, q75 = np.percentile(100.0 * g['d_ba'], [25, 50, 75])
        rec = dict(
            config=cfg, n_runs=len(g),
            clean_ba_med=float(g['clean_matched_ba'].median()),
            att_ba_med=float(g['att_ba'].median()),
            d_ba_pp_med=float(med), d_ba_pp_q25=float(q25), d_ba_pp_q75=float(q75),
            clean_fixed_coll=int(g['clean_fixed_collapsed'].sum()),
            att_fixed_coll=int(g['att_fixed_collapsed'].sum()),
            att_rel_coll=int(g['att_rel_collapsed'].sum()),
            cos_med=float(g['cos_during'].median()),
            cos_cf_med=float(g['cos_cf_during'].median()),
            lift_med=float(g['lift_during'].median()),
            trust_ratio_med=float(g['trust_ratio_vs_clean'].median()),
            att_removed=int(g['att_removed'].sum()),
            hon_removed=int(g['hon_removed'].sum()),
            hon_clip_atk_med=float(g['hon_clip_atk'].median()),
            mal_clip_atk_med=float(g['mal_clip_atk'].median()),
            ct_atk_med=float(g['clip_thresh_atk_med'].median()),
            infeas_tot=int(g['infeasible_rounds'].sum()),
        )
        pooled_rows.append(rec)
        lines.append(
            f'{cfg:>9} | {rec["clean_ba_med"]:>5.3f} {rec["att_ba_med"]:>5.3f} '
            f'{med:>+6.1f} [{q25:>+5.1f},{q75:>+5.1f}] | '
            f'{rec["clean_fixed_coll"]:>2}/25 {rec["att_fixed_coll"]:>2}/25 {rec["att_rel_coll"]:>2}/25 | '
            f'{rec["cos_med"]:>+6.3f} {rec["cos_cf_med"]:>+6.3f} {rec["lift_med"]:>+6.3f} | '
            f'{rec["trust_ratio_med"]:>5.2f} {rec["att_removed"]:>4} {rec["hon_removed"]:>4} | '
            f'{rec["hon_clip_atk_med"]:>5.2f} {rec["mal_clip_atk_med"]:>5.2f} {rec["ct_atk_med"]:>5.2f}'
        )
    pd.DataFrame(pooled_rows).to_csv(out_dir / 'task2_attacked_pooled.csv', index=False)
    lines.append('')

    lines.append('3. PER-CELL BREAKDOWN (median over 5 seeds per cell)')
    hdr_a = (f'{"part":>6} {"arep":>4} {"s/T":>3} {"config":>9} | {"clnBA":>5} {"attBA":>5} {"dBApp":>6} | '
             f'{"clnC":>4} {"fixC":>4} {"relC":>4} | {"cos":>6} {"cosCF":>6} {"lift":>6} | '
             f'{"tr/cl":>5} {"aRm":>3} {"hRm":>3} | {"hClp":>5} {"mClp":>5}')
    lines.append(hdr_a)
    lines.append('-' * len(hdr_a))
    att_cell_rows = []
    for part, arep, sfrac in ATTACK_CELLS:
        for cfg in cfg_order:
            g = adf[(adf['partition'] == part) & (adf['alpha_rep'] == float(arep)) &
                    (adf['sfrac'] == float(sfrac)) & (adf['config'] == cfg)]
            rec = dict(partition=part, alpha_rep=float(arep), sfrac=float(sfrac), config=cfg)
            for col in ('clean_matched_ba', 'att_ba', 'd_ba', 'cos_during', 'cos_cf_during', 'lift_during',
                        'trust_ratio_vs_clean', 'hon_clip_atk', 'mal_clip_atk', 'clip_thresh_atk_med'):
                q25, med, q75 = np.percentile(g[col].dropna(), [25, 50, 75])
                rec[col + '_med'], rec[col + '_q25'], rec[col + '_q75'] = float(med), float(q25), float(q75)
            rec['clean_fixed_coll'] = int(g['clean_fixed_collapsed'].sum())
            rec['att_fixed_coll'] = int(g['att_fixed_collapsed'].sum())
            rec['att_rel_coll'] = int(g['att_rel_collapsed'].sum())
            rec['att_removed'] = int(g['att_removed'].sum())
            rec['hon_removed'] = int(g['hon_removed'].sum())
            att_cell_rows.append(rec)
            lines.append(
                f'{part:>6} {float(arep):>4.2f} {float(sfrac):>3.2g} {cfg:>9} | '
                f'{rec["clean_matched_ba_med"]:>5.3f} {rec["att_ba_med"]:>5.3f} {100*rec["d_ba_med"]:>+6.1f} | '
                f'{rec["clean_fixed_coll"]:>2}/5 {rec["att_fixed_coll"]:>2}/5 {rec["att_rel_coll"]:>2}/5 | '
                f'{rec["cos_during_med"]:>+6.3f} {rec["cos_cf_during_med"]:>+6.3f} {rec["lift_during_med"]:>+6.3f} | '
                f'{rec["trust_ratio_vs_clean_med"]:>5.2f} {rec["att_removed"]:>3} {rec["hon_removed"]:>3} | '
                f'{rec["hon_clip_atk_med"]:>5.2f} {rec["mal_clip_atk_med"]:>5.2f}'
            )
        lines.append('-' * len(hdr_a))
    pd.DataFrame(att_cell_rows).to_csv(out_dir / 'task2_attacked_cells.csv', index=False)
    lines.append('')

    # --- Section 4: Dedicated check of the Task 1 runaway takeover (dir0.5, arep=0.5, s/T=0.5, seed=5) ---
    lines.append('4. TASK 1 RUNAWAY TAKEOVER CHECK: N=10, dir0.5, alpha_rep=0.5, s/T=0.5, seed=5')
    hdr_r = (f'{"config":>9} | {"hRem":>4} {"aRem":>4} {"wFin":>5} {"cfNaN":>5} | {"cos":>6} {"cosCF":>6} {"lift":>6} | '
             f'{"clnBA":>5} {"attBA":>5} {"dBApp":>6} | {"hClp":>5} {"mClp":>5} {"infR":>4}')
    lines.append(hdr_r)
    lines.append('-' * len(hdr_r))
    s5 = adf[(adf['partition'] == 'dir0.5') & (adf['alpha_rep'] == 0.5) & (adf['sfrac'] == 0.5) & (adf['seed'] == 5)]
    for cfg in cfg_order:
        r = s5[s5['config'] == cfg].iloc[0]
        lines.append(
            f'{cfg:>9} | {int(r.hon_removed):>2}/9 {int(r.att_removed):>4} {r.weight_final:>5.3f} {int(r.n_cf_nan_atk):>5} | '
            f'{r.cos_during:>+6.3f} {r.cos_cf_during:>+6.3f} {r.lift_during:>+6.3f} | '
            f'{r.clean_matched_ba:>5.3f} {r.att_ba:>5.3f} {100*r.d_ba:>+6.1f} | '
            f'{r.hon_clip_atk:>5.2f} {r.mal_clip_atk:>5.2f} {int(r.infeasible_rounds):>4}'
        )

    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
