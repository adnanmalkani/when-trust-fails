"""Read-only analysis of Task 3: FLTrust protocol harmonization on 10-client TON-IoT (5 reporting seeds).

    .venv/bin/python scripts/task3_fltrust_analysis.py ../../logs/task3_fltrust_analysis

Compares:
  - Published FLTrust (FedSGD, T = 4,250, 4,250 local steps)
  - Harmonized FLTrust-local (E in {1, 3, 5}, drop-last root batching, B = 32, lr = 0.5)
  - RFFL (E = 1, T = 60, alpha_rep = 0.95) and FedAvg-local (E in {1, 3, 5})

Slices reported:
  1. Clean training strength across equal rounds (T = 60), exact equal local steps (60 epochs: T = 60, 20, 12),
     and approx. FedSGD-matched local steps (~4,250 steps: t = 10, 3, 2).
  2. Honest-to-root signed cosine similarity (cos.csv pre-ReLU vs. trust.csv post-ReLU), fraction negative,
     honest zero-trust rate, all-zero-trust rounds, and root-update norm ||Delta_0||_2 across E = 1, 3, 5.
  3. Adversarial robustness (model-replacement, sign-flip, lf-target) under both equal-round and equal-local-step
     comparisons, reporting separately:
       - Predeclared fixed collapse rule anchored to the single E = 1 clean fedavg-local mean (for all local protocols
         across E = 1, 3, 5) and clean fedavg-sgd mean (for published FedSGD), keeping clean intrinsic collapse
         strictly separate from attacked collapse.
       - Matched-clean relative drop against each method's OWN same-E, same-T clean baseline.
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
BASE_ROOT = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
PARTS = ('iid', 'dir0.5')


def test_at(run_dir, round_label, clients=None):
    return matched_metrics(run_dir, round_label, clients=clients, split='test')


def load_mat(run_dir, name):
    return pd.read_csv(Path(run_dir) / f'{name}.csv').iloc[:, 1:].to_numpy(dtype=float)


def fedavg_e1_floor(part):
    """Fixed operational collapse floor: mean_seeds1..5(clean fedavg-local E=1 T=60) - 0.20."""
    vals = []
    for k in SEEDS:
        d = BASE_ROOT / 'fedavg-local' / 'none' / f'N10_{part}' / 'lr0.5_b32_E1_T60_clip3.0675' / f'seed{k}'
        vals.append(json.loads((d / 'summary.json').read_text())['final']['test']['balanced_accuracy'])
    m = float(np.mean(vals))
    return m, m - 0.20


def fedsgd_floor(part):
    vals = []
    for k in SEEDS:
        d = BASE_ROOT / 'fedavg-sgd' / 'none' / f'N10_{part}' / 'lr0.1_b32_T4250' / f'seed{k}'
        vals.append(json.loads((d / 'summary.json').read_text())['final']['test']['balanced_accuracy'])
    m = float(np.mean(vals))
    return m, m - 0.20


def honest_cos_stats(run_dir, honest_ids, max_rounds=None):
    cos = load_mat(run_dir, 'cos')
    trust = load_mat(run_dir, 'trust')
    rnd = pd.read_csv(Path(run_dir) / 'round.csv')
    if max_rounds is not None:
        cos = cos[:max_rounds]
        trust = trust[:max_rounds]
        rnd = rnd.iloc[:max_rounds]
    hc = cos[:, honest_ids]
    ht = trust[:, honest_ids]
    return dict(
        hcos_med=float(np.nanmedian(hc)),
        hcos_mean=float(np.nanmean(hc)),
        hcos_q25=float(np.nanpercentile(hc, 25)),
        hcos_q75=float(np.nanpercentile(hc, 75)),
        hcos_neg=float(np.nanmean(hc < 0)),
        hztrust=float(np.nanmean(ht <= 0)),
        all0_rounds=int(rnd['all_zero_trust'].fillna(0).sum()),
        all0_frac=float(rnd['all_zero_trust'].fillna(0).mean()),
        g0_norm_med=float(rnd['root_norm'].median()),
    )


def fltrust_local_dir(threat, part, E, T, seed):
    return BASE_ROOT / 'fltrust-local' / threat / f'N10_{part}' / f'lr0.5_b32_E{E}_T{T}_root100' / f'seed{seed}'


def fltrust_sgd_dir(threat, part, seed):
    return BASE_ROOT / 'fltrust' / threat / f'N10_{part}' / 'lr0.1_b32_T4250_root100' / f'seed{seed}'


def fedavg_local_dir(threat, part, E, T, seed):
    return BASE_ROOT / 'fedavg-local' / threat / f'N10_{part}' / f'lr0.5_b32_E{E}_T{T}_clip3.0675' / f'seed{seed}'


def rffl_dir(threat, part, seed):
    return BASE_ROOT / 'rffl' / threat / f'N10_{part}' / 'lr0.5_b32_E1_T60_clip3.0675_arep0.95' / f'seed{seed}'


def collect_clean():
    rows = []
    for part in PARTS:
        loc_ref, loc_thr = fedavg_e1_floor(part)
        sgd_ref, sgd_thr = fedsgd_floor(part)
        for seed in SEEDS:
            # 1. Published FLTrust (FedSGD, T = 4250)
            d = fltrust_sgd_dir('none', part, seed)
            ba = test_at(d, 4250)['balanced_accuracy']
            cs = honest_cos_stats(d, list(range(10)))
            rows.append(dict(partition=part, method='fltrust-sgd', E=0, T_eval=4250, slice='published',
                             seed=seed, ba=ba, ref_mean=sgd_ref, fixed_collapsed=int(ba < sgd_thr), **cs))
            # 2. Clean FedAvg-local E=1, 3, 5 (equal-round T=60, equal-step 60/E, FedSGD-step ~10/E)
            for E in (1, 3, 5):
                d = fedavg_local_dir('none', part, E, 60, seed)
                for sl, r_ev in [('equal-round', 60), ('equal-step', 60 // E),
                                 ('fedsgd-step', {1: 10, 3: 3, 5: 2}[E])]:
                    ba = test_at(d, r_ev)['balanced_accuracy']
                    rows.append(dict(partition=part, method=f'fedavg-local-E{E}', E=E, T_eval=r_ev, slice=sl,
                                     seed=seed, ba=ba, ref_mean=loc_ref, fixed_collapsed=int(ba < loc_thr),
                                     hcos_med=np.nan, hcos_mean=np.nan, hcos_q25=np.nan, hcos_q75=np.nan,
                                     hcos_neg=np.nan, hztrust=np.nan, all0_rounds=np.nan, all0_frac=np.nan,
                                     g0_norm_med=np.nan))
            # 3. Clean RFFL (E=1, alpha_rep=0.95)
            d = rffl_dir('none', part, seed)
            for sl, r_ev in [('equal-round', 60), ('equal-step', 60), ('fedsgd-step', 10)]:
                ba = test_at(d, r_ev, clients=list(range(10)))['balanced_accuracy']
                rows.append(dict(partition=part, method='rffl-E1', E=1, T_eval=r_ev, slice=sl,
                                 seed=seed, ba=ba, ref_mean=loc_ref, fixed_collapsed=int(ba < loc_thr),
                                 hcos_med=np.nan, hcos_mean=np.nan, hcos_q25=np.nan, hcos_q75=np.nan,
                                 hcos_neg=np.nan, hztrust=np.nan, all0_rounds=np.nan, all0_frac=np.nan,
                                 g0_norm_med=np.nan))
            # 4. Harmonized FLTrust-local E=1, 3, 5
            for E in (1, 3, 5):
                d = fltrust_local_dir('none', part, E, 60, seed)
                for sl, r_ev in [('equal-round', 60), ('equal-step', 60 // E),
                                 ('fedsgd-step', {1: 10, 3: 3, 5: 2}[E])]:
                    ba = test_at(d, r_ev)['balanced_accuracy']
                    cs = honest_cos_stats(d, list(range(10)), max_rounds=r_ev)
                    rows.append(dict(partition=part, method=f'fltrust-local-E{E}', E=E, T_eval=r_ev, slice=sl,
                                     seed=seed, ba=ba, ref_mean=loc_ref, fixed_collapsed=int(ba < loc_thr), **cs))
    return pd.DataFrame(rows)


def collect_attacked():
    rows = []
    # Attack specs: (label, threat_dir, sfrac, compare_slices)
    attack_specs = [
        ('mr-s0', 'mr-ddos_g10_k1_s0_cont', 0.0, ('equal-round', 'equal-step')),
        ('mr-s0.5', 'mr-ddos_g10_k1_s0.5_cont', 0.5, ('equal-round', 'equal-step')),
        ('sf-s0.5', 'sf-l1_k1_s0.5_cont', 0.5, ('equal-round', 'equal-step')),
        ('lf-s0.5', 'lf-ddos_k1_s0.5_cont', 0.5, ('equal-step',)),
    ]
    for part in PARTS:
        loc_ref, loc_thr = fedavg_e1_floor(part)
        sgd_ref, sgd_thr = fedsgd_floor(part)
        for atk_label, threat, sfrac, slices in attack_specs:
            for seed in SEEDS:
                # --- Published FLTrust (FedSGD) ---
                d_att = fltrust_sgd_dir(threat, part, seed)
                d_cln = fltrust_sgd_dir('none', part, seed)
                st = json.loads((d_att / 'settings.json').read_text())
                sa = json.loads((d_att / 'summary.json').read_text())
                mal = st['attack_info']['attackers'][0]
                honest = [c for c in range(10) if c != mal]
                ma = test_at(d_att, 4250)
                mc = test_at(d_cln, 4250)
                cs = honest_cos_stats(d_att, honest)
                w_att = load_mat(d_att, 'weight')[st['attack_info']['start']:, mal].mean()
                for sl in slices:
                    rows.append(dict(
                        slice=sl, partition=part, attack=atk_label, method='fltrust-sgd', E=0, T_eval=4250, seed=seed,
                        clean_ba=mc['balanced_accuracy'], att_ba=ma['balanced_accuracy'],
                        d_ba=ma['balanced_accuracy'] - mc['balanced_accuracy'],
                        d_ddos_norm=ma.get('target_to_normal', np.nan) - mc.get('target_to_normal', np.nan),
                        clean_fixed_coll=int(mc['balanced_accuracy'] < sgd_thr),
                        att_fixed_coll=int(ma['balanced_accuracy'] < sgd_thr or bool(sa.get('diverged'))),
                        att_rel_coll=int((ma['balanced_accuracy'] - mc['balanced_accuracy']) < -0.20
                                         or bool(sa.get('diverged'))),
                        att_weight_atk=float(w_att), **cs,
                    ))
                # --- RFFL (E=1, T=60, matched honest participant set) ---
                d_att = rffl_dir(threat, part, seed)
                d_cln = rffl_dir('none', part, seed)
                st = json.loads((d_att / 'settings.json').read_text())
                sa = json.loads((d_att / 'summary.json').read_text())
                sc = json.loads((d_cln / 'summary.json').read_text())
                mal = st['attack_info']['attackers'][0]
                honest = [c for c in range(10) if c != mal]
                ma = test_at(d_att, 60, clients=honest)
                mc = test_at(d_cln, 60, clients=honest)
                w_att = load_mat(d_att, 'weight')[st['attack_info']['start']:, mal].mean()
                for sl in slices:
                    rows.append(dict(
                        slice=sl, partition=part, attack=atk_label, method='rffl-E1', E=1, T_eval=60, seed=seed,
                        clean_ba=mc['balanced_accuracy'], att_ba=ma['balanced_accuracy'],
                        d_ba=ma['balanced_accuracy'] - mc['balanced_accuracy'],
                        d_ddos_norm=ma.get('target_to_normal', np.nan) - mc.get('target_to_normal', np.nan),
                        clean_fixed_coll=int(sc['final']['test']['balanced_accuracy'] < loc_thr),
                        att_fixed_coll=int(ma['balanced_accuracy'] < loc_thr or bool(sa.get('diverged'))),
                        att_rel_coll=int((ma['balanced_accuracy'] - mc['balanced_accuracy']) < -0.20
                                         or bool(sa.get('diverged'))),
                        att_weight_atk=float(w_att),
                        hcos_med=np.nan, hcos_mean=np.nan, hcos_q25=np.nan, hcos_q75=np.nan,
                        hcos_neg=np.nan, hztrust=np.nan, all0_rounds=np.nan, all0_frac=np.nan, g0_norm_med=np.nan,
                    ))
                # --- Harmonized FLTrust-local E in {1, 3, 5} ---
                for sl in slices:
                    for E in (1, 3, 5):
                        T_eval = 60 if sl == 'equal-round' else (60 // E)
                        # For mr-s0, T=60 run provides exact equal-step prefix at T_eval = 60 // E
                        T_run = 60 if (sl == 'equal-round' or atk_label == 'mr-s0' or E == 1) else T_eval
                        d_att = fltrust_local_dir(threat, part, E, T_run, seed)
                        d_cln = fltrust_local_dir('none', part, E, 60, seed)
                        if not (d_att / 'summary.json').exists():
                            raise SystemExit(f'missing attacked run: {d_att}')
                        st = json.loads((d_att / 'settings.json').read_text())
                        sa = json.loads((d_att / 'summary.json').read_text())
                        mal = st['attack_info']['attackers'][0]
                        honest = [c for c in range(10) if c != mal]
                        div = sa.get('diverged')
                        r_att = min(T_eval, sa['final']['round']) if div else T_eval
                        ma = test_at(d_att, r_att)
                        mc = test_at(d_cln, T_eval)
                        cs = honest_cos_stats(d_att, honest, max_rounds=r_att)
                        s0 = st['attack_info']['start']
                        w_slice = load_mat(d_att, 'weight')[s0:r_att, mal]
                        w_att = float(np.nanmean(w_slice)) if len(w_slice) else float('nan')
                        rows.append(dict(
                            slice=sl, partition=part, attack=atk_label, method=f'fltrust-local-E{E}', E=E,
                            T_eval=T_eval, seed=seed,
                            clean_ba=mc['balanced_accuracy'], att_ba=ma['balanced_accuracy'],
                            d_ba=ma['balanced_accuracy'] - mc['balanced_accuracy'],
                            d_ddos_norm=ma.get('target_to_normal', np.nan) - mc.get('target_to_normal', np.nan),
                            clean_fixed_coll=int(mc['balanced_accuracy'] < loc_thr),
                            att_fixed_coll=int(ma['balanced_accuracy'] < loc_thr or bool(div)),
                            att_rel_coll=int((ma['balanced_accuracy'] - mc['balanced_accuracy']) < -0.20 or bool(div)),
                            att_weight_atk=w_att, **cs,
                        ))
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'task3_fltrust_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    cdf = collect_clean()
    adf = collect_attacked()
    cdf.to_csv(out_dir / 'task3_clean_runs.csv', index=False)
    adf.to_csv(out_dir / 'task3_attacked_runs.csv', index=False)

    lines = []
    lines.append('Task 3: FLTrust Protocol Harmonization on 10-Client TON-IoT (5 reporting seeds)')
    lines.append('=' * 116)
    for part in PARTS:
        m_loc, t_loc = fedavg_e1_floor(part)
        m_sgd, t_sgd = fedsgd_floor(part)
        lines.append(f'Fixed collapse floors ({part}): local (anchored to E=1 clean fedavg-local) = '
                     f'{m_loc:.4f} - 0.20 = {t_loc:.4f} | FedSGD = {m_sgd:.4f} - 0.20 = {t_sgd:.4f}')
    lines.append('')

    # --- 1. Clean comparison across slices ---
    lines.append('1. CLEAN TRAINING STRENGTH & HONEST-TO-ROOT COSINE (median over 5 seeds)')
    hdr_c = (f'{"slice":>11} {"part":>6} {"method":>16} {"T":>4} | {"clnBA [IQR]":>18} {"fixC":>4} | '
             f'{"hCos [IQR]":>21} {"neg%":>5} {"zTr%":>5} {"all0":>4} {"|g0|":>5}')
    lines.append(hdr_c)
    lines.append('-' * len(hdr_c))
    method_order = ['fltrust-sgd', 'fedavg-local-E1', 'rffl-E1', 'fltrust-local-E1',
                    'fedavg-local-E3', 'fltrust-local-E3', 'fedavg-local-E5', 'fltrust-local-E5']
    clean_cell_rows = []
    for sl in ('published', 'equal-round', 'equal-step', 'fedsgd-step'):
        for part in PARTS:
            for meth in method_order:
                g = cdf[(cdf['slice'] == sl) & (cdf['partition'] == part) & (cdf['method'] == meth)]
                if g.empty:
                    continue
                q25, med, q75 = np.percentile(g['ba'], [25, 50, 75])
                fixC = int(g['fixed_collapsed'].sum())
                T_ev = int(g['T_eval'].iloc[0])
                rec = dict(slice=sl, partition=part, method=meth, T_eval=T_ev,
                           ba_med=float(med), ba_q25=float(q25), ba_q75=float(q75), fixed_coll=fixC)
                if g['hcos_med'].notna().any():
                    hq25, hmed, hq75 = np.percentile(g['hcos_med'], [25, 50, 75])
                    neg = float(g['hcos_neg'].median())
                    ztr = float(g['hztrust'].median())
                    all0 = int(g['all0_rounds'].sum())
                    g0m = float(g['g0_norm_med'].median())
                    rec.update(hcos_med=float(hmed), hcos_q25=float(hq25), hcos_q75=float(hq75),
                               hcos_neg_med=neg, hztrust_med=ztr, all0_tot=all0, g0_norm_med=g0m)
                    cos_str = f'{hmed:>+6.3f} [{hq25:>+5.3f},{hq75:>+5.3f}]'
                    tail_str = f'{100*neg:>4.1f}% {100*ztr:>4.1f}% {all0:>4d} {g0m:>5.3f}'
                else:
                    cos_str = ' ' * 21
                    tail_str = '    -     -    -     -'
                clean_cell_rows.append(rec)
                lines.append(f'{sl:>11} {part:>6} {meth:>16} {T_ev:>4d} | '
                             f'{med:.3f} [{q25:.3f},{q75:.3f}] {fixC:>2}/5 | {cos_str} {tail_str}')
        lines.append('-' * len(hdr_c))
    pd.DataFrame(clean_cell_rows).to_csv(out_dir / 'task3_clean_cells.csv', index=False)
    lines.append('')

    # --- 2. Adversarial robustness: equal-round and equal-local-step ---
    att_methods = ['fltrust-sgd', 'rffl-E1', 'fltrust-local-E1', 'fltrust-local-E3', 'fltrust-local-E5']
    att_cell_rows = []
    for sl_idx, sl in enumerate(('equal-round', 'equal-step'), start=2):
        lines.append(f'{sl_idx}. ATTACK COMPARISON — {sl.upper()} (median over 5 seeds; fixed collapse anchored to E=1 fedavg-local)')
        hdr_a = (f'{"part":>6} {"attack":>7} {"method":>16} {"T":>4} | {"clnBA":>5} {"attBA":>5} {"dBA_pp [IQR]":>19} {"dD2N":>5} | '
                 f'{"clnC":>4} {"fixC":>4} {"relC":>4} | {"hCos":>6} {"zTr%":>5} {"all0":>4} {"wAtt":>5}')
        lines.append(hdr_a)
        lines.append('-' * len(hdr_a))
        for part in PARTS:
            for atk in ('mr-s0', 'mr-s0.5', 'sf-s0.5', 'lf-s0.5'):
                sub_atk = adf[(adf['slice'] == sl) & (adf['partition'] == part) & (adf['attack'] == atk)]
                if sub_atk.empty:
                    continue
                for meth in att_methods:
                    g = sub_atk[sub_atk['method'] == meth]
                    if g.empty:
                        continue
                    q25, med, q75 = np.percentile(100.0 * g['d_ba'], [25, 50, 75])
                    cln_m = float(g['clean_ba'].median())
                    att_m = float(g['att_ba'].median())
                    d2n_m = float(100.0 * g['d_ddos_norm'].median())
                    clnC = int(g['clean_fixed_coll'].sum())
                    fixC = int(g['att_fixed_coll'].sum())
                    relC = int(g['att_rel_coll'].sum())
                    wAtt = float(g['att_weight_atk'].median())
                    T_ev = int(g['T_eval'].iloc[0])
                    rec = dict(slice=sl, partition=part, attack=atk, method=meth, T_eval=T_ev,
                               clean_ba_med=cln_m, att_ba_med=att_m, d_ba_pp_med=float(med),
                               d_ba_pp_q25=float(q25), d_ba_pp_q75=float(q75), d_ddos_norm_pp_med=d2n_m,
                               clean_fixed_coll=clnC, att_fixed_coll=fixC, att_rel_coll=relC, att_weight_med=wAtt)
                    if g['hcos_med'].notna().any():
                        hc = float(g['hcos_med'].median())
                        zt = float(g['hztrust'].median())
                        a0 = int(g['all0_rounds'].sum())
                        rec.update(hcos_med=hc, hztrust_med=zt, all0_tot=a0)
                        c_str = f'{hc:>+6.3f} {100*zt:>4.1f}% {a0:>4d}'
                    else:
                        c_str = '     -     -    -'
                    att_cell_rows.append(rec)
                    lines.append(
                        f'{part:>6} {atk:>7} {meth:>16} {T_ev:>4d} | '
                        f'{cln_m:>5.3f} {att_m:>5.3f} {med:>+5.1f} [{q25:>+5.1f},{q75:>+5.1f}] {d2n_m:>+5.1f} | '
                        f'{clnC:>2}/5 {fixC:>2}/5 {relC:>2}/5 | {c_str} {wAtt:>5.3f}'
                    )
                lines.append('-' * len(hdr_a))
        lines.append('')
    pd.DataFrame(att_cell_rows).to_csv(out_dir / 'task3_attacked_cells.csv', index=False)

    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
