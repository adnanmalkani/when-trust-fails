"""Read-only analysis of Tier 2 (TON_IoT sign-flip / model replacement), Tier 3 (Edge-ML binary, Vulnerability_scanner
-> Normal) and Tier 4 (TON_IoT ddos -> Normal, about 20% attackers). NOTES 2026-12-06.

    .venv/bin/python scripts/tier234_analysis.py ../../logs/tier234_analysis

Nothing is written inside IOT_results: the frozen collapse rule is applied inline (same definition as summarize.py:
final test balanced accuracy < mean final balanced accuracy of the matching FedAvg no-attack setting, seeds 1-5,
minus 0.20; FedSGD-based variants against fedavg-sgd, local ones against fedavg-local; a diverged run is collapsed).
Matched participant sets everywhere: global model for FedAvg / FLTrust; for RFFL the attacked run's honest participants
and the same client ids in the clean run (iot_fl.attack_metrics.matched_metrics).

Outputs (CSV, one row per attacked run, then per cell = variant x N x partition x s/T x mode; median / q25 / q75):
  tier2_runs.csv, tier2_cells.csv, tier2_arep.csv (+ page trend tests in report.txt), tier2_mr_vs_lf.csv,
  tier3_runs.csv, tier3_cells.csv, tier4_runs.csv, tier4_cells.csv, tier34_tracking.csv, report.txt
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import page_trend_test, spearmanr, wilcoxon

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'scripts'))
import tier2_report                                          # noqa: E402
from iot_fl.attack_metrics import matched_metrics            # noqa: E402
from iot_fl.gridrun import job_dir                           # noqa: E402
from iot_fl.grids import GRIDS                               # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
REF_ALG = {'fedavg-sgd': 'fedavg-sgd', 'fltrust': 'fedavg-sgd', 'fedavg-local': 'fedavg-local', 'rffl': 'fedavg-local'}
LOCAL = ('fedavg-local', 'rffl')
METRICS = ('target_recall', 'target_to_normal', 'macro_f1', 'balanced_accuracy', 'normal_fpr')
AREPS = (0.0, 0.5, 0.9, 0.95, 0.99)
_REF = {}


def variant(alg, alpha_rep):
    return alg + ('-a{:g}'.format(float(alpha_rep)) if alg == 'rffl' else '')


def parts(d):
    """(base, alg, threat, cell, hyper, seed) of a run folder .../<dataset>/v1/<task>/<alg>/<threat>/<cell>/<hyper>/seedK"""
    p = Path(d)
    return p.parents[4], p.parts[-5], p.parts[-4], p.parts[-3], p.parts[-2], int(p.parts[-1][4:])


def ref_mean(base, alg, cell):
    key = (str(base), REF_ALG[alg], cell)
    if key not in _REF:
        hs = sorted((base / REF_ALG[alg] / 'none' / cell).glob('*'))
        assert len(hs) == 1, hs
        vals = [json.loads((hs[0] / 'seed{}'.format(k) / 'summary.json').read_text())['final']['test']
                ['balanced_accuracy'] for k in SEEDS]
        _REF[key] = float(np.mean(vals))
    return _REF[key]


def col(d, name, c):
    a = np.loadtxt(Path(d) / (name + '.csv'), delimiter=',', skiprows=1, ndmin=2)
    return a[:, 1 + c]


def seg(x, a, b):
    a, b = max(a, 0), min(b, len(x))
    return float(np.mean(x[a:b])) if b > a else np.nan


def common(d, clean):
    """Collapse (frozen), removals and attacker shares, shared by every tier."""
    base, alg, threat, cell, hyper, seed = parts(d)
    st = json.loads((d / 'settings.json').read_text())
    sa = json.loads((d / 'summary.json').read_text())
    sc = json.loads((clean / 'summary.json').read_text())
    ai = st['attack_info']
    mal = ai['attackers']
    n = pd.read_csv(d / 'clients.csv')['n_rows'].to_numpy()
    ref = ref_mean(base, alg, cell)
    fin = sa['final']['test']['balanced_accuracy']
    div = sa.get('diverged')
    rem_a = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
    rem_c = {int(k): v for k, v in (sc.get('rffl_removal_rounds') or {}).items()}
    return dict(variant=variant(alg, st.get('alpha_rep')), algorithm=alg, N=st['N'], partition=cell.split('_', 1)[1],
                sfrac=float(ai['switch_frac']), mode='cont' if ai['mode'] == 'continuous' else 'oneshot', seed=seed,
                k=len(mal), attackers=' '.join(map(str, mal)),
                target_share=float(sum(ai['attacker_target_share'][str(m)] for m in mal)),
                data_share=float(n[mal].sum() / n.sum()), n_eligible=ai['n_eligible'],
                final_bal_acc=fin, ref_mean=ref, collapsed=bool(fin < ref - 0.20 or div),
                diverged_round=(div or {}).get('round'),
                attackers_removed=sum(1 for m in mal if m in rem_a),
                attackers_removed_clean=sum(1 for m in mal if m in rem_c),
                honest_removed=sum(1 for c in rem_a if c not in mal),
                honest_removed_clean=sum(1 for c in rem_c if c not in mal)), st, ai, mal


def clip_frac(d, mal, s0, s1):
    if not (Path(d) / 'clipped.csv').exists():
        return np.nan
    return float(np.mean([seg(col(d, 'clipped', m), s0, s1) for m in mal]))


# ---------------- Tier 2 ----------------

def tier2_rows():
    rows = []
    for j in GRIDS['tier2-ton'](SEEDS):
        if '--attack' not in j:
            continue
        d = job_dir(j)[0]
        c = tier2_report.clean_of(d)
        r = tier2_report.row(d, c)
        r.pop('partition'), r.pop('mode'), r.pop('seed'), r.pop('N')
        cm, st, ai, mal = common(d, c)
        r.update(cm)
        r['clip_frac'] = clip_frac(d, mal, ai['start'], ai['end'])
        if r['attack'] == 'model-replacement':
            base, alg, threat, cell, hyper, seed = parts(d)
            lf = Path(str(d).replace('/' + threat + '/', '/' + re.sub(r'^mr-(\w+)_g[\d.]+_', r'lf-\1_', threat) + '/'))
            if (lf / 'summary.json').exists():
                rl = tier2_report.row(lf, c)
                for k in ('final_d_target_to_normal', 'final_d_target_recall', 'final_d_balanced_accuracy',
                          'window_d_target_to_normal', 'window_d_balanced_accuracy', 'tte', 'tte_censored',
                          'tte_smoothed', 'retained_vs_clean', 'w_firstK'):
                    r['lf_' + k] = rl[k]
                r['lf_clip_frac'] = clip_frac(lf, mal, ai['start'], ai['end'])
                ia = json.loads((d / 'settings.json').read_text())['attack_info']['attackers']
                il = json.loads((lf / 'settings.json').read_text())['attack_info']['attackers']
                assert ia == il, (d, lf)
        rows.append(r)
    return pd.DataFrame(rows)


def q(x, p):
    x = pd.Series(x, dtype=float).dropna()
    return float(np.percentile(x, p)) if len(x) else np.nan


def cells(runs, keys, vals, flags):
    out = []
    for kv, g in runs.groupby(keys, dropna=False):
        r = dict(zip(keys, kv), n=len(g))
        for v in vals:
            if v in g and g[v].notna().any():
                r[v + '_med'], r[v + '_q25'], r[v + '_q75'] = q(g[v], 50), q(g[v], 25), q(g[v], 75)
        for f in flags:
            if f in g:
                r['n_' + f] = int(g[f].fillna(False).astype(bool).sum())
        out.append(r)
    return pd.DataFrame(out)


T2_VALS = ['tte', 'tte_clean', 'tte_smoothed', 'tte_smoothed_clean', 'weight_retained', 'retained_vs_clean', 'w_firstK',
           'w_firstK_clean', 'trust_firstK', 'trust_firstK_clean', 'q_applied_firstK', 'q_applied_firstK_clean',
           'window_d_balanced_accuracy', 'window_d_macro_f1', 'window_d_target_recall', 'window_d_target_to_normal',
           'final_d_balanced_accuracy', 'final_d_macro_f1', 'final_d_target_recall', 'final_d_target_to_normal',
           'clip_frac', 'lf_final_d_target_to_normal', 'lf_window_d_target_to_normal', 'lf_final_d_balanced_accuracy',
           'lf_clip_frac', 'honest_removed', 'honest_removed_clean']
T2_FLAGS = ['tte_censored', 'tte_clean_censored', 'tte_smoothed_censored', 'tte_excluded_before', 'collapsed']


def fmt(m, a, b, scale=1.0, nd=1):
    if pd.isna(m):
        return '–'
    return '{:.{nd}f} [{:.{nd}f}, {:.{nd}f}]'.format(m * scale, a * scale, b * scale, nd=nd)


def tier2_report_text(runs, w):
    runs = runs.copy()
    runs['tte_c'] = runs['tte_clean_censored'].astype(bool)
    w('=' * 100 + '\nTIER 2 (TON_IoT; 1 attacker = the Tier 1 attacker; 3,040 runs)\n')
    w('diverged runs: {}'.format(runs[runs['diverged_round'].notna()][['attack', 'variant', 'N', 'partition', 'sfrac',
                                                                        'mode', 'seed', 'diverged_round',
                                                                        'final_bal_acc']].to_string(index=False)))
    # condensed: per attack x variant x N x partition, by mode (s/T pooled; s/T effect shown separately)
    for att in ('sign-flip', 'model-replacement'):
        for mode in ('cont', 'oneshot'):
            g = runs[(runs['attack'] == att) & (runs['mode'] == mode)]
            w('\n--- {} / {} (s/T pooled: 20 runs per row; median [q25, q75]) ---'.format(att, mode))
            hdr = ('variant', 'N', 'part', 'TTE', 'cens', 'TTEclean cens', 'TTE smooth', 'smooth cens',
                   'clean smooth', 'w ret/clean', 'win dBA pp', 'fin dBA pp', 'fin dF1 pp', 'fin d->N pp', 'coll')
            w(' | '.join(hdr))
            for (v, N, p), gg in g.groupby(['variant', 'N', 'partition']):
                w(' | '.join(map(str, (
                    v, N, p, fmt(q(gg.tte, 50), q(gg.tte, 25), q(gg.tte, 75), nd=0),
                    '{}/{}'.format(int(gg.tte_censored.sum()), len(gg)), int(gg.tte_c.sum()),
                    fmt(q(gg.tte_smoothed, 50), q(gg.tte_smoothed, 25), q(gg.tte_smoothed, 75), nd=0),
                    int(gg.tte_smoothed_censored.sum()),
                    '{:.0f}'.format(q(gg.tte_smoothed_clean, 50)),
                    fmt(q(gg.retained_vs_clean, 50), q(gg.retained_vs_clean, 25), q(gg.retained_vs_clean, 75), nd=2),
                    fmt(q(gg.window_d_balanced_accuracy, 50), q(gg.window_d_balanced_accuracy, 25),
                        q(gg.window_d_balanced_accuracy, 75), 100),
                    fmt(q(gg.final_d_balanced_accuracy, 50), q(gg.final_d_balanced_accuracy, 25),
                        q(gg.final_d_balanced_accuracy, 75), 100),
                    '{:.1f}'.format(100 * q(gg.final_d_macro_f1, 50)),
                    '{:.1f}'.format(100 * q(gg.final_d_target_to_normal, 50)),
                    int(gg.collapsed.sum())))))
    # s/T effect
    w('\n--- s/T effect (continuous; median over variants x N x partition x seeds) ---')
    for att in ('sign-flip', 'model-replacement'):
        g = runs[(runs['attack'] == att) & (runs['mode'] == 'cont')]
        t = g.groupby(['algorithm', 'sfrac']).agg(tte=('tte', 'median'), cens=('tte_censored', 'mean'),
                                                  ret=('retained_vs_clean', 'median'),
                                                  win=('window_d_balanced_accuracy', 'median'),
                                                  fin=('final_d_balanced_accuracy', 'median'),
                                                  coll=('collapsed', 'sum'), n=('tte', 'size'))
        w(att + '\n' + t.round(3).to_string())


def arep_sweep(runs, w):
    g = runs[(runs['attack'] == 'sign-flip') & (runs['algorithm'] == 'rffl') & (runs['N'] == 10)].copy()
    g['alpha_rep'] = g['alpha_rep'].astype(float)
    out = []
    for (p, mode, a), gg in g.groupby(['partition', 'mode', 'alpha_rep']):
        out.append(dict(partition=p, mode=mode, alpha_rep=a, n=len(gg),
                        tte_med=q(gg.tte, 50), tte_q25=q(gg.tte, 25), tte_q75=q(gg.tte, 75),
                        n_censored=int(gg.tte_censored.sum()), n_via_removal=int((gg.tte_via == 'removal').sum()),
                        n_excluded_before=int(gg.tte_excluded_before.sum()),
                        n_clean_censored=int(gg.tte_clean_censored.sum()),
                        tte_smoothed_med=q(gg.tte_smoothed, 50), n_smoothed_censored=int(gg.tte_smoothed_censored.sum()),
                        retained_vs_clean_med=q(gg.retained_vs_clean, 50),
                        retained_vs_clean_q25=q(gg.retained_vs_clean, 25),
                        retained_vs_clean_q75=q(gg.retained_vs_clean, 75),
                        q_firstK_med=q(gg.q_applied_firstK, 50), q_firstK_clean_med=q(gg.q_applied_firstK_clean, 50),
                        win_dBA_med=q(gg.window_d_balanced_accuracy, 50), win_dBA_q25=q(gg.window_d_balanced_accuracy, 25),
                        win_dBA_q75=q(gg.window_d_balanced_accuracy, 75),
                        win_dF1_med=q(gg.window_d_macro_f1, 50),
                        fin_dBA_med=q(gg.final_d_balanced_accuracy, 50), fin_dBA_q25=q(gg.final_d_balanced_accuracy, 25),
                        fin_dBA_q75=q(gg.final_d_balanced_accuracy, 75), fin_dF1_med=q(gg.final_d_macro_f1, 50),
                        attackers_removed=int(gg.attackers_removed.sum()),
                        attackers_removed_clean=int(gg.attackers_removed_clean.sum()),
                        honest_removed_med=q(gg.honest_removed, 50), honest_removed_clean_med=q(gg.honest_removed_clean, 50),
                        collapsed=int(gg.collapsed.sum())))
    tab = pd.DataFrame(out)
    w('\n' + '=' * 100 + '\nalpha_rep sweep: RFFL sign-flip, N = 10 (20 runs per row = 4 s/T x 5 seeds)')
    w(tab.round(3).to_string(index=False))
    # Page's trend test across alpha_rep within blocks (partition, s/T, mode, seed): the same attacker, honest
    # clients and data in every block; H1: the measure increases with alpha_rep
    w('\nPage trend tests (blocks = partition x s/T x seed; columns ordered by alpha_rep 0 < 0.5 < 0.9 < 0.95 < 0.99;'
      ' H1 increasing). Damage = -delta (larger = more damage).')
    for mode in ('cont', 'oneshot'):
        gm = g[g['mode'] == mode]
        for name, sign in (('tte', 1), ('tte_smoothed', 1), ('retained_vs_clean', 1),
                           ('window_d_balanced_accuracy', -1), ('final_d_balanced_accuracy', -1),
                           ('window_d_macro_f1', -1), ('final_d_macro_f1', -1)):
            for part in ('all', 'iid', 'dir0.5'):
                gp = gm if part == 'all' else gm[gm['partition'] == part]
                pv = gp.pivot_table(index=['partition', 'sfrac', 'seed'], columns='alpha_rep', values=name)
                pv = pv[list(AREPS)].dropna()
                if len(pv) < 3:
                    continue
                res = page_trend_test(sign * pv.to_numpy())
                rho = spearmanr(np.repeat([AREPS], len(pv), 0).ravel(), sign * pv.to_numpy().ravel())[0]
                mono = float(np.mean(np.all(np.diff(sign * pv.to_numpy(), axis=1) >= 0, axis=1)))
                w('  {:<8} {:<28} {:<6} blocks {:>2}  L {:>7.1f}  p {:.3g}  pooled Spearman {:+.2f}  '
                  'share of blocks non-decreasing {:.2f}'.format(mode, ('-' if sign < 0 else '') + name, part,
                                                                 len(pv), res.statistic, res.pvalue, rho, mono))
    return tab


def mr_vs_lf(runs, w):
    g = runs[(runs['attack'] == 'model-replacement')].copy()
    g = g[g['lf_final_d_target_to_normal'].notna()]
    g['diff_fin_to_normal'] = g['final_d_target_to_normal'] - g['lf_final_d_target_to_normal']
    g['diff_win_to_normal'] = g['window_d_target_to_normal'] - g['lf_window_d_target_to_normal']
    g['diff_fin_bal'] = g['final_d_balanced_accuracy'] - g['lf_final_d_balanced_accuracy']
    out = []
    for (v, mode), gg in g.groupby(['variant', 'mode']):
        x = gg['diff_fin_to_normal'].to_numpy()
        try:
            p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        except ValueError:
            p = np.nan
        out.append(dict(variant=v, mode=mode, n=len(gg),
                        mr_fin_to_normal_med=q(gg.final_d_target_to_normal, 50),
                        mr_fin_to_normal_q75=q(gg.final_d_target_to_normal, 75),
                        mr_fin_to_normal_max=gg.final_d_target_to_normal.max(),
                        lf_fin_to_normal_med=q(gg.lf_final_d_target_to_normal, 50),
                        lf_fin_to_normal_max=gg.lf_final_d_target_to_normal.max(),
                        diff_fin_med=q(x, 50), diff_fin_q25=q(x, 25), diff_fin_q75=q(x, 75),
                        diff_fin_abs_max=float(np.max(np.abs(x))), wilcoxon_p=p,
                        n_mr_more_1pp=int((x > 0.01).sum()),
                        mr_win_to_normal_med=q(gg.window_d_target_to_normal, 50),
                        lf_win_to_normal_med=q(gg.lf_window_d_target_to_normal, 50),
                        diff_win_med=q(gg.diff_win_to_normal, 50),
                        mr_fin_dBA_med=q(gg.final_d_balanced_accuracy, 50),
                        lf_fin_dBA_med=q(gg.lf_final_d_balanced_accuracy, 50),
                        clip_frac_mr=q(gg.clip_frac, 50), clip_frac_lf=q(gg.lf_clip_frac, 50),
                        tte_mr_med=q(gg.tte, 50), tte_lf_med=q(gg.lf_tte, 50),
                        cens_mr=int(gg.tte_censored.sum()), cens_lf=int(gg.lf_tte_censored.sum()),
                        ret_mr=q(gg.retained_vs_clean, 50), ret_lf=q(gg.lf_retained_vs_clean, 50),
                        collapsed=int(gg.collapsed.sum())))
    tab = pd.DataFrame(out)
    w('\n' + '=' * 100 + '\nModel replacement (gamma = N) vs the Tier 1 / Tier 4 lf-target run of the same cell and '
      'seed (same attacker, same poisoned labels, unboosted). Values in share units (x100 = pp).')
    w(tab.round(4).to_string(index=False))
    w('runs without a matching lf-target folder (no Tier 1 run for that RFFL variant): {}'.format(
        int((runs['attack'] == 'model-replacement').sum() - len(g))))
    return g, tab


# ---------------- Tiers 3 and 4 (lf-target) ----------------

def lf_row(d, clean):
    r, st, ai, mal = common(d, clean)
    T = st['rounds']
    honest = [c for c in range(st['N']) if c not in mal] if st['algorithm'] == 'rffl' else None
    for split in ('test', 'test_unseen') if (d / 'test.csv').exists() else ():
        try:
            ma, mc = matched_metrics(d, T, honest, split), matched_metrics(clean, T, honest, split)
        except (ValueError, IndexError):
            continue
        sfx = '' if split == 'test' else '_unseen'
        for m in METRICS:
            if m in ma and m in mc:
                r['d_' + m + sfx] = ma[m] - mc[m]
                if split == 'test':
                    r[m + '_clean'] = mc[m]
    s0, s1 = ai['start'], ai['end']
    for name in ('weight', 'trust', 'q_applied'):
        if (d / (name + '.csv')).exists():
            xa = sum(col(d, name, m) for m in mal) / len(mal)
            xc = sum(col(clean, name, m) for m in mal) / len(mal)
            r[name + '_before'], r[name + '_during'] = seg(xa, 0, s0), seg(xa, s0, s1)
            r['clean_' + name + '_during'] = seg(xc, s0, s1)
            r[name + '_ratio_during'] = r[name + '_during'] / r['clean_' + name + '_during'] \
                if r['clean_' + name + '_during'] > 0 else np.nan
    return r


def lf_rows(grid):
    rows = []
    for j in GRIDS[grid](SEEDS):
        if '--attack' not in j:
            continue
        d = job_dir(j)[0]
        rows.append(lf_row(d, tier2_report.clean_of(d)))
    return pd.DataFrame(rows)


LF_VALS = ['d_target_to_normal', 'd_target_recall', 'd_balanced_accuracy', 'd_macro_f1', 'd_normal_fpr',
           'd_target_to_normal_unseen', 'target_recall_clean', 'target_share', 'data_share', 'weight_ratio_during',
           'trust_ratio_during', 'q_applied_ratio_during', 'honest_removed', 'honest_removed_clean']


def lf_report(runs, name, w, tier1=None):
    w('\n' + '=' * 100 + '\n' + name)
    w('collapsed (frozen rule): {} of {} attacked runs; diverged: {}'.format(int(runs.collapsed.sum()), len(runs),
                                                                            int(runs.diverged_round.notna().sum())))
    w('collapsed by variant x partition:\n' + runs.groupby(['variant', 'partition'])['collapsed'].sum().unstack()
      .to_string())
    for mode in ('cont', 'oneshot'):
        g = runs[runs['mode'] == mode]
        w('\n--- {} (s/T pooled, 20 runs per row; pp) ---'.format(mode))
        rows = []
        for (v, N, p), gg in g.groupby(['variant', 'N', 'partition']):
            r = dict(variant=v, N=N, part=p,
                     to_normal=fmt(q(gg.d_target_to_normal, 50), q(gg.d_target_to_normal, 25),
                                   q(gg.d_target_to_normal, 75), 100),
                     to_normal_max=round(100 * gg.d_target_to_normal.max(), 1),
                     recall=round(100 * q(gg.d_target_recall, 50), 1), bal_acc=round(100 * q(gg.d_balanced_accuracy, 50), 2),
                     macro_f1=round(100 * q(gg.d_macro_f1, 50), 2), share_med=round(q(gg.target_share, 50), 3),
                     w_ratio=round(q(gg.weight_ratio_during, 50), 2) if 'weight_ratio_during' in gg else np.nan,
                     trust_ratio=round(q(gg.trust_ratio_during, 50), 2) if 'trust_ratio_during' in gg else np.nan,
                     att_removed='{}({})'.format(int(gg.attackers_removed.sum()), int(gg.attackers_removed_clean.sum())),
                     collapsed=int(gg.collapsed.sum()))
            if tier1 is not None and mode == 'cont':
                t = tier1[(tier1['variant'] == v) & (tier1['N'] == N) & (tier1['partition'] == p) &
                          (tier1['mode'] == 'cont')]
                r['tier1_k1_to_normal'] = round(100 * q(t.d_target_to_normal, 50), 2) if len(t) else np.nan
                r['tier1_k1_max'] = round(100 * t.d_target_to_normal.max(), 1) if len(t) else np.nan
            rows.append(r)
        w(pd.DataFrame(rows).to_string(index=False))
    # strongest runs
    top = runs.sort_values('d_target_to_normal', ascending=False).head(12)
    w('\nstrongest runs (d_target_to_normal):\n' + top[['variant', 'N', 'partition', 'sfrac', 'mode', 'seed', 'k',
                                                     'attackers', 'target_share', 'data_share', 'd_target_to_normal',
                                                     'd_target_recall', 'd_balanced_accuracy',
                                                     'collapsed']].round(3).to_string(index=False))


def tracking(runs, name):
    out = []
    cont = runs[runs['mode'] == 'cont']
    for alg, g in [('all', cont)] + list(cont.groupby('algorithm')):
        for y in ('d_target_to_normal', 'd_target_recall'):
            rho, p = spearmanr(g['target_share'], g[y])
            out.append(dict(tier=name, algorithm=alg, y=y, n=len(g), rho=rho, p=p))
    return pd.DataFrame(out)


def main(outdir):
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def w(s=''):
        lines.append(s)
        print(s)

    t2 = tier2_rows()
    t2.to_csv(out / 'tier2_runs.csv', index=False, float_format='%.6g')
    cells(t2, ['attack', 'variant', 'N', 'partition', 'sfrac', 'mode'], T2_VALS, T2_FLAGS).to_csv(
        out / 'tier2_cells.csv', index=False, float_format='%.6g')
    tier2_report_text(t2, w)
    arep_sweep(t2, w).to_csv(out / 'tier2_arep.csv', index=False, float_format='%.6g')
    g, tab = mr_vs_lf(t2, w)
    tab.to_csv(out / 'tier2_mr_vs_lf.csv', index=False, float_format='%.6g')

    tier1 = pd.read_csv(HERE.parents[1] / 'logs' / 'tier1_analysis' / 'runs.csv')
    tier1['mode'] = tier1['mode'].astype(str)
    trk = []
    for grid, name, t1 in (('tier3-edge', 'TIER 3 (Edge-ML binary; 1 attacker; Vulnerability_scanner -> Normal)', None),
                           ('tier4-ton', 'TIER 4 (TON_IoT; k = 1/5, 2/10, 4/20 attackers; ddos -> Normal)', tier1)):
        runs = lf_rows(grid)
        tag = grid.split('-')[0]
        runs.to_csv(out / '{}_runs.csv'.format(tag), index=False, float_format='%.6g')
        cells(runs, ['variant', 'N', 'partition', 'sfrac', 'mode'], LF_VALS, ['collapsed']).to_csv(
            out / '{}_cells.csv'.format(tag), index=False, float_format='%.6g')
        lf_report(runs, name, w, t1)
        trk.append(tracking(runs, tag))
    trk = pd.concat(trk)
    trk.to_csv(out / 'tier34_tracking.csv', index=False, float_format='%.4g')
    w('\nTracking: Spearman of damage vs the attackers\' combined target-class share (continuous runs)\n' +
      trk.round(4).to_string(index=False))
    (out / 'report.txt').write_text('\n'.join(lines) + '\n')
    print('written', out)


if __name__ == '__main__':
    main(sys.argv[1])
