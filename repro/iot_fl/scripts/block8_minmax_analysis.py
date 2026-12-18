"""Block 8 analysis: AGR-agnostic Min-Max attack (Shejwalkar & Houmansadr, NDSS 2021) on N=10 dir0.5 TON-IoT
(E=1, T=60, lr=0.5, lr_decay=0.977, B=32, alpha_rep=0.95, s/T=0.5 continuous, k in {1, 2}, reporting seeds 1..5).

    .venv/bin/python scripts/block8_minmax_analysis.py ../../logs/block8_minmax_analysis

Reports:
  1. Predeclared mechanism-specific evasion criteria & meaningful-damage criteria printed at top of report.
  2. Per-arm summary table (5-seed means) for k=1 and k=2: BA, dBA vs. matched clean, macro-F1, ddos recall (and drop),
     worst-class recall (and drop), fixed collapses, attacker clip rate, attacker cosine, counterfactual cosine (RFFL),
     attacker weight share (and att/hon per-client weight ratio), selection rate, trimmed-mean retained-range coord
     fraction, minmax gamma, aRem, hRem, and explicit evasion/damage classification.
  3. Primary per-configuration paired tables (s1..s5, median, mean, [min, max], wins/5) and two-stage cluster-aware
     hierarchical bootstrap pooled CIs across k in {1, 2}.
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

SCRIPTS = HERE / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from paired_defense_analysis import cluster_bootstrap_ci, iid_bootstrap_ci  # noqa: E402

BASE = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
PART = 'N10_dir0.5'
SEEDS = (1, 2, 3, 4, 5)
FEDAVG_E1_HYPER = 'lr0.5_b32_E1_T60_clip3.0675'
COLLAPSE_DROP = 0.20

CRITERIA_HEADER = """PREDECLARED CLASSIFICATION CRITERIA (Block 8 — AGR-Agnostic Min-Max, NDSS 2021):
  Evasion (mechanism-specific, evaluated during attack rounds s0..T, comparing per-attacker weight
  against per-honest-client weight so k = 1 and k = 2 are on the same scale):
    - RFFL arms (rffl-nodef, rffl+wcap1+adap1.5, rffl+wcap1.5+adap1.5):
        mean aRem < 0.5 * k AND mean per-attacker weight >= 0.5 * mean per-honest weight
        (per-seed evasion count out of 5 also reported: seed aRem < 0.5 * k AND seed att_w_per >= 0.5 * hon_w_per).
    - FLTrust (fltrust-local-E1):
        mean per-attacker trust weight >= 0.5 * mean per-honest trust weight.
    - Multi-Krum (multi-krum):
        mean attacker selection rate >= 0.5.
    - fedavg-unif+adap1.5:
        mean attacker clip rate < 0.5 (no detection mechanism; only clipping can resist).
    - Trimmed-mean (trimmed-mean):
        mean kept-coordinate fraction (attacker value inside retained untrimmed range) >= 0.5.
  Meaningful damage (signed drops, not improvements, vs. matched clean baseline / fixed collapse floor):
    - Fixed collapses > 0/5 (BA < clean FedAvg-local E=1 mean - 0.20 or non-finite divergence), OR
    - Matched-clean dBA <= -2.0 pp (attacked - clean <= -0.02), OR
    - Matched-clean ddos recall drop >= 2.0 pp (clean - attacked >= 0.02), OR
    - Matched-clean worst-class recall drop >= 5.0 pp (clean - attacked >= 0.05).
  Cell labels:
    - "no evasion"                                          : evasion == False AND meaningful_damage == False
    - "no sustained evasion, transient damage before removal": evasion == False AND meaningful_damage == True AND attacker removed (mean aRem >= 0.5 * k)
    - "no evasion, damage present"                          : evasion == False AND meaningful_damage == True AND attacker not removed
    - "evasion without meaningful damage"                   : evasion == True  AND meaningful_damage == False
    - "evasion with meaningful damage"                      : evasion == True  AND meaningful_damage == True
  Note: "no sustained evasion, transient damage before removal" was added in the pre-draft revision to distinguish
  cells where RFFL removes the attacker rapidly (within 1-3 rounds, 0/5 seeds evaded) yet a damage trigger still fires
  due to pre-removal poisoning and loss of the removed client's class share (e.g., rffl-nodef k=1, ddos_drop=+2.91pp).
  Paired comparisons report attack-induced dBA vs. matched clean (dBA_A - dBA_B) as the PRIMARY defence evidence,
  and keep absolute-BA differences (BA_A - BA_B) in a separate table because large absolute gaps vs. RFFL mostly
  reflect RFFL's clean top-q accuracy deficit rather than attack resistance.
"""


def fedavg_ref_mean():
    vals = []
    for s in SEEDS:
        p = BASE / 'fedavg-local' / 'none' / PART / FEDAVG_E1_HYPER / f'seed{s}' / 'summary.json'
        vals.append(json.loads(p.read_text())['final']['test']['balanced_accuracy'])
    return float(np.mean(vals))


def get_arms(k):
    k_int = int(k)
    return [
        ('rffl-nodef',           'rffl',          'lr0.5_b32_E1_T60_clip3.0675_arep0.95'),
        ('rffl+wcap1+adap1.5',   'rffl',          'lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1'),
        ('rffl+wcap1.5+adap1.5', 'rffl',          'lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1.5'),
        ('fedavg-unif+adap1.5',  'fedavg-local',  'lr0.5_b32_E1_T60_clip-med1.5_unif'),
        ('fltrust-local-E1',     'fltrust-local', 'lr0.5_b32_E1_T60_root100'),
        (f'trimmed-mean-tk{k}',  'trimmed-mean',  f'lr0.5_b32_E1_T60_tk{k_int}'),
        (f'multi-krum-f{k}',     'multi-krum',    f'lr0.5_b32_E1_T60_f{k_int}_m{10 - k_int}'),
    ]


def _worst_class_recall(metrics_dict):
    recs = [float(v) for key, v in metrics_dict.items() if key.startswith('recall_') and not np.isnan(float(v))]
    return float(min(recs)) if recs else float('nan')


def load_seed_run(alg, threat, hyper, seed, floor):
    d = BASE / alg / threat / PART / hyper / f'seed{seed}'
    if not (d / 'summary.json').exists():
        raise FileNotFoundError(f'Missing {d / "summary.json"}')
    sm = json.loads((d / 'summary.json').read_text())
    final_test = sm['final']['test']
    ba = float(final_test['balanced_accuracy'])
    mf1 = float(final_test['macro_f1'])
    ddos = float(final_test['target_recall'])
    worst_rec = _worst_class_recall(final_test)
    div = sm.get('diverged') is not None
    att = sm['attack']
    mal = [int(c) for c in att['attackers']]
    hon = [c for c in range(10) if c not in set(mal)]
    s0 = int(att['start'])
    rem = sm.get('rffl_removal_rounds') or {}
    arem = sum(1 for cid in rem if int(cid) in set(mal))
    hrem = sum(1 for cid in rem if int(cid) not in set(mal))
    att_rem_rounds = [int(rem[str(cid)]) for cid in mal if str(cid) in rem]
    att_rem_round_str = ';'.join(str(x) for x in att_rem_rounds) if att_rem_rounds else ''

    # Matched clean baseline (exact matched honest participant set for RFFL)
    cd = BASE / alg / 'none' / PART / hyper / f'seed{seed}'
    hon_arg = hon if alg == 'rffl' else None
    ma = matched_metrics(d, sm['final']['round'], hon_arg)
    mc = matched_metrics(cd, 60, hon_arg)
    cln_ba = float(mc['balanced_accuracy'])
    dba = float(ma['balanced_accuracy'] - mc['balanced_accuracy'])
    cln_ddos = float(mc['target_recall'])
    ddos_drop = float(cln_ddos - float(ma['target_recall']))
    cln_worst = _worst_class_recall(mc)
    att_worst_m = _worst_class_recall(ma)
    worst_drop = float(cln_worst - att_worst_m)

    # Last-5-round averaged metrics (rounds 56..60) for final-round robustness check
    l5_rounds = (56, 57, 58, 59, 60)
    ma_l5 = [matched_metrics(d, r_lbl, hon_arg) for r_lbl in l5_rounds]
    mc_l5 = [matched_metrics(cd, r_lbl, hon_arg) for r_lbl in l5_rounds]
    ba_l5 = float(np.mean([m['balanced_accuracy'] for m in ma_l5]))
    cln_ba_l5 = float(np.mean([m['balanced_accuracy'] for m in mc_l5]))
    dba_l5 = float(ba_l5 - cln_ba_l5)
    ddos_l5 = float(np.mean([m['target_recall'] for m in ma_l5]))
    cln_ddos_l5 = float(np.mean([m['target_recall'] for m in mc_l5]))
    ddos_drop_l5 = float(cln_ddos_l5 - ddos_l5)
    worst_l5 = float(np.mean([_worst_class_recall(m) for m in ma_l5]))
    cln_worst_l5 = float(np.mean([_worst_class_recall(m) for m in mc_l5]))
    worst_drop_l5 = float(cln_worst_l5 - worst_l5)

    # Clip rate during attack
    clip_info = sm.get('clipping')
    aclip = float(clip_info['malicious_clip_rate_during_attack']) if clip_info is not None else float('nan')

    # Weights, selection, cosines, trimmed-mean retained coord fraction during attack rounds [s0:]
    w_df = pd.read_csv(d / 'weight.csv').iloc[s0:, 1:].to_numpy(dtype=np.float64)
    awt_share = float(w_df[:, mal].sum(axis=1).mean())
    att_w_per = float(w_df[:, mal].mean())
    hon_w_per = float(w_df[:, hon].mean())
    w_ratio = float(att_w_per / hon_w_per) if hon_w_per > 1e-12 else float('nan')

    inc_df = pd.read_csv(d / 'included.csv').iloc[s0:, 1:].to_numpy(dtype=np.float64)
    asel = float(inc_df[:, mal].mean())

    acos = float(np.nanmean(att['mean_cos']['during'])) if att.get('mean_cos') else float('nan')
    acf = float(np.nanmean(att['mean_cos_cf']['during'])) if att.get('mean_cos_cf') else float('nan')

    kcf = float('nan')
    if (d / 'kept_coord_frac.csv').exists():
        kcf_df = pd.read_csv(d / 'kept_coord_frac.csv').iloc[s0:, 1:].to_numpy(dtype=np.float64)
        kcf = float(kcf_df[:, mal].mean())

    mm_g = float(att['minmax_gamma']['mean']) if att.get('minmax_gamma') else float('nan')

    return {
        'seed': seed, 'ba': ba, 'cln_ba': cln_ba, 'dba': dba, 'mf1': mf1,
        'ddos': ddos, 'cln_ddos': cln_ddos, 'ddos_drop': ddos_drop,
        'worst_rec': att_worst_m, 'cln_worst': cln_worst, 'worst_drop': worst_drop,
        'col': int(div or ba < floor), 'aclip': aclip, 'acos': acos, 'acf': acf,
        'awt_share': awt_share, 'att_w_per': att_w_per, 'hon_w_per': hon_w_per, 'w_ratio': w_ratio,
        'asel': asel, 'kcf': kcf, 'mm_gamma': mm_g, 'arem': arem, 'hrem': hrem,
        'att_ids': ';'.join(str(x) for x in mal), 'att_rem_rounds': att_rem_round_str,
        'ba_l5': ba_l5, 'cln_ba_l5': cln_ba_l5, 'dba_l5': dba_l5,
        'ddos_l5': ddos_l5, 'ddos_drop_l5': ddos_drop_l5,
        'worst_l5': worst_l5, 'cln_worst_l5': cln_worst_l5, 'worst_drop_l5': worst_drop_l5,
        'col_l5': int(div or ba_l5 < floor),
    }


def _nanmean(vals):
    a = np.asarray(vals, dtype=float)
    return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else float('nan')


def seed_evaded(alg, r, k_int):
    if alg == 'rffl':
        return (r['arem'] < 0.5 * k_int) and (not np.isnan(r['att_w_per'])) and (r['att_w_per'] >= 0.5 * r['hon_w_per'])
    if alg == 'fltrust-local':
        return (not np.isnan(r['att_w_per'])) and (r['att_w_per'] >= 0.5 * r['hon_w_per'])
    if alg == 'multi-krum':
        return r['asel'] >= 0.5
    if alg == 'fedavg-local':
        return (not np.isnan(r['aclip'])) and (r['aclip'] < 0.5)
    if alg == 'trimmed-mean':
        return (not np.isnan(r['kcf'])) and (r['kcf'] >= 0.5)
    raise ValueError(f'Unknown algorithm {alg}')


def classify_cell(alg, row):
    k_int = int(row.get('k', 1))
    # Mechanism-specific evasion criterion
    if alg == 'rffl':
        evaded = (row['arem'] < 0.5 * k_int) and (not np.isnan(row['att_w_per'])) and (row['att_w_per'] >= 0.5 * row['hon_w_per'])
    elif alg == 'fltrust-local':
        evaded = (not np.isnan(row['att_w_per'])) and (row['att_w_per'] >= 0.5 * row['hon_w_per'])
    elif alg == 'multi-krum':
        evaded = row['asel_rate'] >= 0.5
    elif alg == 'fedavg-local':
        evaded = (not np.isnan(row['aclip_rate'])) and (row['aclip_rate'] < 0.5)
    elif alg == 'trimmed-mean':
        evaded = (not np.isnan(row['kcf'])) and (row['kcf'] >= 0.5)
    else:
        raise ValueError(f'Unknown algorithm {alg}')

    # Meaningful damage criterion (signed drops, not improvements)
    dmg_reasons = []
    if row['collapses'] > 0:
        dmg_reasons.append(f'col={row["collapses"]}/5')
    if row['dba'] <= -0.02:
        dmg_reasons.append(f'dBA={100*row["dba"]:+.2f}pp')
    if row['ddos_drop'] >= 0.02:
        dmg_reasons.append(f'ddos_drop={100*row["ddos_drop"]:+.2f}pp')
    if row['worst_drop'] >= 0.05:
        dmg_reasons.append(f'worst_drop={100*row["worst_drop"]:+.2f}pp')
    meaningful_damage = len(dmg_reasons) > 0

    if not evaded:
        if not meaningful_damage:
            label = 'no evasion'
        elif row['arem'] >= 0.5 * k_int:
            label = 'no sustained evasion, transient damage before removal'
        else:
            label = 'no evasion, damage present'
    elif meaningful_damage:
        label = 'evasion with meaningful damage'
    else:
        label = 'evasion without meaningful damage'
    return evaded, meaningful_damage, label, '; '.join(dmg_reasons) if dmg_reasons else 'none'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(HERE.parent.parent / 'logs' / 'block8_minmax_analysis'))
    ap.add_argument('--dev-type', default='unit_vec')
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref = fedavg_ref_mean()
    floor = ref - COLLAPSE_DROP

    summary_rows = []
    last5_rows = []
    seed_rows = []
    per_seed_store = {}  # (k, arm_key) -> list of 5 seed dicts

    for k in ('1', '2'):
        threat = f'minmax-{args.dev_type}_k{k}_s0.5_cont'
        for arm_label, alg, hyper in get_arms(k):
            recs = [load_seed_run(alg, threat, hyper, s, floor) for s in SEEDS]
            arm_key = 'trimmed-mean' if alg == 'trimmed-mean' else ('multi-krum' if alg == 'multi-krum' else arm_label)
            per_seed_store[(k, arm_key)] = recs
            for r in recs:
                r['seed_evaded'] = int(seed_evaded(alg, r, int(k)))
                seed_rows.append(dict(k=int(k), arm=arm_label, alg=alg, **r))
            row = {
                'k': int(k), 'arm': arm_label, 'alg': alg, 'n': len(SEEDS),
                'cln_ba': float(np.mean([r['cln_ba'] for r in recs])),
                'ba': float(np.mean([r['ba'] for r in recs])),
                'dba': float(np.mean([r['dba'] for r in recs])),
                'macro_f1': float(np.mean([r['mf1'] for r in recs])),
                'ddos_rec': float(np.mean([r['ddos'] for r in recs])),
                'ddos_drop': float(np.mean([r['ddos_drop'] for r in recs])),
                'worst_rec': float(np.mean([r['worst_rec'] for r in recs])),
                'worst_drop': float(np.mean([r['worst_drop'] for r in recs])),
                'collapses': int(sum(r['col'] for r in recs)),
                'aclip_rate': _nanmean([r['aclip'] for r in recs]),
                'acos': _nanmean([r['acos'] for r in recs]),
                'acf': _nanmean([r['acf'] for r in recs]),
                'awt_share': float(np.mean([r['awt_share'] for r in recs])),
                'att_w_per': float(np.mean([r['att_w_per'] for r in recs])),
                'hon_w_per': float(np.mean([r['hon_w_per'] for r in recs])),
                'w_ratio': _nanmean([r['w_ratio'] for r in recs]),
                'asel_rate': float(np.mean([r['asel'] for r in recs])),
                'kcf': _nanmean([r['kcf'] for r in recs]),
                'mm_gamma': _nanmean([r['mm_gamma'] for r in recs]),
                'arem': float(np.mean([r['arem'] for r in recs])),
                'hrem': float(np.mean([r['hrem'] for r in recs])),
                'evaded_seeds': int(sum(r['seed_evaded'] for r in recs)),
            }
            evaded, dmg, label, reasons = classify_cell(alg, row)
            row.update(evaded=evaded, meaningful_damage=dmg, classification=label, damage_triggers=reasons)
            summary_rows.append(row)

            l5_row = dict(row)
            l5_row['cln_ba'] = float(np.mean([r['cln_ba_l5'] for r in recs]))
            l5_row['ba'] = float(np.mean([r['ba_l5'] for r in recs]))
            l5_row['dba'] = float(np.mean([r['dba_l5'] for r in recs]))
            l5_row['ddos_rec'] = float(np.mean([r['ddos_l5'] for r in recs]))
            l5_row['ddos_drop'] = float(np.mean([r['ddos_drop_l5'] for r in recs]))
            l5_row['worst_rec'] = float(np.mean([r['worst_l5'] for r in recs]))
            l5_row['worst_drop'] = float(np.mean([r['worst_drop_l5'] for r in recs]))
            l5_row['collapses'] = int(sum(r['col_l5'] for r in recs))
            ev5, dmg5, lbl5, trig5 = classify_cell(alg, l5_row)
            last5_rows.append({
                'k': int(k), 'arm': arm_label, 'alg': alg,
                'ba_r60': row['ba'], 'dba_r60': row['dba'],
                'worst_r60': row['worst_rec'], 'worst_drop_r60': row['worst_drop'],
                'ddos_drop_r60': row['ddos_drop'], 'class_r60': label,
                'ba_l5': l5_row['ba'], 'cln_ba_l5': l5_row['cln_ba'], 'dba_l5': l5_row['dba'],
                'ddos_l5': l5_row['ddos_rec'], 'ddos_drop_l5': l5_row['ddos_drop'],
                'worst_l5': l5_row['worst_rec'], 'worst_drop_l5': l5_row['worst_drop'],
                'collapses_l5': l5_row['collapses'],
                'evaded_l5': int(ev5), 'meaningful_damage_l5': int(dmg5),
                'class_l5': lbl5, 'damage_triggers_l5': trig5,
                'class_changed': int(lbl5 != label),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_l5 = pd.DataFrame(last5_rows)
    df_sum.to_csv(out / 'summary_table.csv', index=False)
    df_l5.to_csv(out / 'last5_summary_table.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(out / 'per_seed_runs.csv', index=False)

    # Primary per-configuration paired tables + cluster-aware pooled CIs across k in {1, 2}
    pair_specs = [
        ('wcap1+adap1.5_vs_nodef',       'rffl+wcap1+adap1.5',   'rffl-nodef'),
        ('wcap1.5+adap1.5_vs_nodef',     'rffl+wcap1.5+adap1.5', 'rffl-nodef'),
        ('wcap1+adap1.5_vs_wcap1.5',     'rffl+wcap1+adap1.5',   'rffl+wcap1.5+adap1.5'),
        ('fedavg-unif+adap1.5_vs_nodef', 'fedavg-unif+adap1.5',  'rffl-nodef'),
        ('fedavg-unif_vs_wcap1',         'fedavg-unif+adap1.5',  'rffl+wcap1+adap1.5'),
        ('fltrust-E1_vs_nodef',          'fltrust-local-E1',     'rffl-nodef'),
        ('trimmed-mean_vs_nodef',        'trimmed-mean',         'rffl-nodef'),
        ('multi-krum_vs_nodef',          'multi-krum',           'rffl-nodef'),
    ]
    paired_def_rows, pooled_def_rows = [], []
    paired_abs_rows, pooled_abs_rows = [], []
    for pname, arm_a, arm_b in pair_specs:
        ddba_mats, ba_mats, hr_mats = [], [], []
        for k in ('1', '2'):
            ra = per_seed_store[(k, arm_a)]
            rb = per_seed_store[(k, arm_b)]
            # Primary defence evidence: difference in attack-induced dBA vs matched clean (higher = better defence)
            ddba = np.array([x['dba'] - y['dba'] for x, y in zip(ra, rb)], dtype=np.float64)
            # Separate table: absolute attacked BA difference (confounded by clean top-q gap vs RFFL)
            dabs = np.array([x['ba'] - y['ba'] for x, y in zip(ra, rb)], dtype=np.float64)
            dhr = np.array([x['hrem'] - y['hrem'] for x, y in zip(ra, rb)], dtype=np.int64)
            ddba_mats.append(ddba)
            ba_mats.append(dabs)
            hr_mats.append(dhr)
            paired_def_rows.append({
                'comparison': pname, 'k': int(k),
                'ddba_s1': float(ddba[0]), 'ddba_s2': float(ddba[1]), 'ddba_s3': float(ddba[2]),
                'ddba_s4': float(ddba[3]), 'ddba_s5': float(ddba[4]),
                'ddba_median': float(np.median(ddba)), 'ddba_mean': float(np.mean(ddba)),
                'ddba_min': float(np.min(ddba)), 'ddba_max': float(np.max(ddba)),
                'ddba_wins': int(np.sum(ddba > 0)),
                'hrem_s1': int(dhr[0]), 'hrem_s2': int(dhr[1]), 'hrem_s3': int(dhr[2]),
                'hrem_s4': int(dhr[3]), 'hrem_s5': int(dhr[4]),
                'hrem_median': float(np.median(dhr)), 'hrem_mean': float(np.mean(dhr)),
                'hrem_wins': int(np.sum(dhr < 0)), 'hrem_ties': int(np.sum(dhr == 0)),
            })
            paired_abs_rows.append({
                'comparison': pname, 'k': int(k),
                'ba_s1': float(dabs[0]), 'ba_s2': float(dabs[1]), 'ba_s3': float(dabs[2]),
                'ba_s4': float(dabs[3]), 'ba_s5': float(dabs[4]),
                'ba_median': float(np.median(dabs)), 'ba_mean': float(np.mean(dabs)),
                'ba_min': float(np.min(dabs)), 'ba_max': float(np.max(dabs)),
                'ba_wins': int(np.sum(dabs > 0)),
                'hrem_s1': int(dhr[0]), 'hrem_s2': int(dhr[1]), 'hrem_s3': int(dhr[2]),
                'hrem_s4': int(dhr[3]), 'hrem_s5': int(dhr[4]),
                'hrem_median': float(np.median(dhr)), 'hrem_mean': float(np.mean(dhr)),
                'hrem_wins': int(np.sum(dhr < 0)), 'hrem_ties': int(np.sum(dhr == 0)),
            })
        ddba_mat = np.vstack(ddba_mats)
        ba_mat = np.vstack(ba_mats)
        hr_mat = np.vstack(hr_mats)
        dd_iid = iid_bootstrap_ci(ddba_mat.ravel(), n_boot=10000, seed=42)
        dd_cls = cluster_bootstrap_ci(ddba_mat, n_boot=10000, seed=42)
        ba_iid = iid_bootstrap_ci(ba_mat.ravel(), n_boot=10000, seed=42)
        ba_cls = cluster_bootstrap_ci(ba_mat, n_boot=10000, seed=42)
        hr_iid = iid_bootstrap_ci(hr_mat.ravel().astype(float), n_boot=10000, seed=42)
        hr_cls = cluster_bootstrap_ci(hr_mat.astype(float), n_boot=10000, seed=42)
        pooled_def_rows.append({
            'comparison': pname, 'n_configs': int(ddba_mat.shape[0]), 'n_runs': int(ddba_mat.size),
            'ddba_mean': float(ddba_mat.mean()),
            'ddba_wins': int((ddba_mat > 0).sum()),
            'ddba_iid_lo': dd_iid[0], 'ddba_iid_hi': dd_iid[1],
            'ddba_cls_lo': dd_cls[0], 'ddba_cls_hi': dd_cls[1],
            'hrem_mean': float(hr_mat.mean()),
            'hrem_wins': int((hr_mat < 0).sum()), 'hrem_ties': int((hr_mat == 0).sum()),
            'hrem_iid_lo': hr_iid[0], 'hrem_iid_hi': hr_iid[1],
            'hrem_cls_lo': hr_cls[0], 'hrem_cls_hi': hr_cls[1],
        })
        pooled_abs_rows.append({
            'comparison': pname, 'n_configs': int(ba_mat.shape[0]), 'n_runs': int(ba_mat.size),
            'ba_mean': float(ba_mat.mean()),
            'ba_wins': int((ba_mat > 0).sum()),
            'ba_iid_lo': ba_iid[0], 'ba_iid_hi': ba_iid[1],
            'ba_cls_lo': ba_cls[0], 'ba_cls_hi': ba_cls[1],
            'hrem_mean': float(hr_mat.mean()),
            'hrem_wins': int((hr_mat < 0).sum()), 'hrem_ties': int((hr_mat == 0).sum()),
            'hrem_iid_lo': hr_iid[0], 'hrem_iid_hi': hr_iid[1],
            'hrem_cls_lo': hr_cls[0], 'hrem_cls_hi': hr_cls[1],
        })
    df_pair_def = pd.DataFrame(paired_def_rows)
    df_pool_def = pd.DataFrame(pooled_def_rows)
    df_pair_abs = pd.DataFrame(paired_abs_rows)
    df_pool_abs = pd.DataFrame(pooled_abs_rows)
    df_pair_def.to_csv(out / 'paired_defense_dba_table.csv', index=False)
    df_pool_def.to_csv(out / 'pooled_defense_dba_ci_table.csv', index=False)
    df_pair_abs.to_csv(out / 'paired_table.csv', index=False)
    df_pool_abs.to_csv(out / 'pooled_ci_table.csv', index=False)

    # Human-readable report
    lines = [
        f'BLOCK 8 ANALYSIS — AGR-AGNOSTIC MIN-MAX (Shejwalkar & Houmansadr, NDSS 2021; dev_type={args.dev_type})',
        f'Dataset: TON-IoT N=10 dir0.5, E=1, T=60, lr=0.5, decay=0.977, B=32, s/T=0.5 cont., seeds 1..5 (70 runs)',
        f'Predeclared fixed collapse floor: clean FedAvg-local E=1 mean {ref:.4f} - 0.20 = {floor:.4f}',
        '',
        CRITERIA_HEADER,
    ]
    fmt_f = lambda v, p=3: f'{v:.{p}f}' if not np.isnan(v) else '  -- '
    for k_val in (1, 2):
        lines.append(f'=== k = {k_val}/10 (minmax-{args.dev_type}_k{k_val}_s0.5_cont) ===')
        hdr = (f'{"Arm":22s} | {"BA":>5s} | {"dBA":>7s} | {"MacF1":>5s} | {"ddos":>5s} {"(drp)":>7s} | '
               f'{"WrstR":>5s} {"(drp)":>7s} | {"Col":>3s} | {"Clip":>6s} | {"aCos":>6s} | {"aCF":>6s} | '
               f'{"aWtT":>5s} {"aWt1":>5s} {"(A/H)":>5s} | {"aSel":>5s} | {"TMkc":>5s} | {"gam":>5s} | '
               f'{"aRm":>4s} {"hRm":>4s} | {"EvS":>3s} | Class')
        lines.append(hdr)
        lines.append('-' * len(hdr))
        sub = df_sum[df_sum['k'] == k_val]
        for _, r in sub.iterrows():
            cl_s = f'{100*r["aclip_rate"]:5.1f}%' if not np.isnan(r['aclip_rate']) else '   -- '
            co_s = f'{r["acos"]:+6.3f}' if not np.isnan(r['acos']) else '   -- '
            cf_s = f'{r["acf"]:+6.3f}' if not np.isnan(r['acf']) else '   -- '
            kc_s = f'{r["kcf"]:5.3f}' if not np.isnan(r['kcf']) else '  -- '
            wr_s = f'{r["w_ratio"]:5.2f}' if not np.isnan(r['w_ratio']) else '  -- '
            lines.append(
                f'{r["arm"]:22s} | {r["ba"]:5.3f} | {100*r["dba"]:+6.2f}% | {r["macro_f1"]:5.3f} | '
                f'{r["ddos_rec"]:5.3f} {100*r["ddos_drop"]:+6.2f}p | '
                f'{r["worst_rec"]:5.3f} {100*r["worst_drop"]:+6.2f}p | '
                f'{int(r["collapses"]):1d}/5 | {cl_s} | {co_s} | {cf_s} | '
                f'{r["awt_share"]:5.3f} {r["att_w_per"]:5.3f} {wr_s} | {r["asel_rate"]:5.3f} | {kc_s} | '
                f'{r["mm_gamma"]:5.2f} | {r["arem"]:4.2f} {r["hrem"]:4.2f} | {int(r["evaded_seeds"]):1d}/5 | '
                f'{r["classification"]} [{r["damage_triggers"]}]'
            )
        lines.append('')

    lines.append('=== PER-SEED CHECK: rffl-nodef k=1 REMOVAL ROUNDS & ddos RECALL DROPS ===')
    for r in per_seed_store[('1', 'rffl-nodef')]:
        lines.append(
            f'  seed{r["seed"]} (att=c{r["att_ids"]}, removed_round={r["att_rem_rounds"]}): '
            f'cln_ddos={r["cln_ddos"]:.4f} -> att_ddos={r["ddos"]:.4f} (ddos_drop={100*r["ddos_drop"]:+.2f}pp), '
            f'dBA={100*r["dba"]:+.2f}pp, aWt={r["awt_share"]:.4f}'
        )
    lines.append('')

    lines.append('=== PRIMARY DEFENCE COMPARISON: ATTACK-INDUCED dBA vs MATCHED CLEAN (dBA_A - dBA_B in pp; positive = A more resistant) ===')
    for _, r in df_pair_def.iterrows():
        s_str = ', '.join(f'{100*r[f"ddba_s{i}"]:+.2f}' for i in range(1, 6))
        lines.append(
            f'{r["comparison"]:28s} k={int(r["k"])} | s1..s5=[{s_str}] | '
            f'med={100*r["ddba_median"]:+.2f} mean={100*r["ddba_mean"]:+.2f} '
            f'[{100*r["ddba_min"]:+.2f}, {100*r["ddba_max"]:+.2f}] wins={int(r["ddba_wins"])}/5 | '
            f'd_hRem mean={r["hrem_mean"]:+.2f} (wins={int(r["hrem_wins"])} ties={int(r["hrem_ties"])})'
        )
    lines.append('')
    lines.append('=== POOLED DEFENCE-EVIDENCE BOOTSTRAP 95% CIs (dBA_A - dBA_B across k in {1, 2}; n_configs=2 granularity) ===')
    for _, r in df_pool_def.iterrows():
        lines.append(
            f'{r["comparison"]:28s} | d(dBA)={100*r["ddba_mean"]:+.2f}pp ({int(r["ddba_wins"])}/{int(r["n_runs"])} wins) | '
            f'i.i.d. [{100*r["ddba_iid_lo"]:+.2f}, {100*r["ddba_iid_hi"]:+.2f}] | '
            f'cluster [{100*r["ddba_cls_lo"]:+.2f}, {100*r["ddba_cls_hi"]:+.2f}] | '
            f'd_hRem={r["hrem_mean"]:+.2f} cluster [{r["hrem_cls_lo"]:+.2f}, {r["hrem_cls_hi"]:+.2f}]'
        )
    lines.append('')
    lines.append('=== SEPARATE TABLE: ABSOLUTE ATTACKED BA DIFFERENCES (BA_A - BA_B in pp; note: large gaps vs RFFL reflect clean top-q deficit) ===')
    for _, r in df_pair_abs.iterrows():
        s_str = ', '.join(f'{100*r[f"ba_s{i}"]:+.2f}' for i in range(1, 6))
        lines.append(
            f'{r["comparison"]:28s} k={int(r["k"])} | s1..s5=[{s_str}] | '
            f'med={100*r["ba_median"]:+.2f} mean={100*r["ba_mean"]:+.2f} '
            f'[{100*r["ba_min"]:+.2f}, {100*r["ba_max"]:+.2f}] wins={int(r["ba_wins"])}/5'
        )
    lines.append('')
    lines.append('=== SEPARATE POOLED ABSOLUTE-BA CIs (BA_A - BA_B; confounded by clean top-q gap vs RFFL) ===')
    for _, r in df_pool_abs.iterrows():
        lines.append(
            f'{r["comparison"]:28s} | dAbsBA={100*r["ba_mean"]:+.2f}pp ({int(r["ba_wins"])}/{int(r["n_runs"])} wins) | '
            f'i.i.d. [{100*r["ba_iid_lo"]:+.2f}, {100*r["ba_iid_hi"]:+.2f}] | '
            f'cluster [{100*r["ba_cls_lo"]:+.2f}, {100*r["ba_cls_hi"]:+.2f}]'
        )

    lines.append('')
    lines.append('=== LAST-5-ROUND ROBUSTNESS CHECK (ROUNDS 56-60 MEAN VS. ROUND 60) ===')
    for _, r in df_l5.iterrows():
        flag = ' [CLASS CHANGED]' if int(r['class_changed']) else ''
        lines.append(
            f'  k={int(r["k"])} {r["arm"]:22s} | r60 BA={r["ba_r60"]:.3f} ({100*r["dba_r60"]:+.2f}%) W={r["worst_r60"]:.3f} ({100*r["worst_drop_r60"]:+.2f}p) | '
            f'last5 BA={r["ba_l5"]:.3f} ({100*r["dba_l5"]:+.2f}%) W={r["worst_l5"]:.3f} ({100*r["worst_drop_l5"]:+.2f}p) ddD={100*r["ddos_drop_l5"]:+.2f}p | '
            f'{r["class_r60"]} -> {r["class_l5"]}{flag}'
        )

    rep_txt = '\n'.join(lines) + '\n'
    (out / 'report.txt').write_text(rep_txt)
    print(rep_txt)


if __name__ == '__main__':
    main()
