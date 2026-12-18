"""Read-only analysis of Tier 1 (TON_IoT, 1 attacker, lf-target ddos -> Normal; NOTES 2026-12-05).

    .venv/bin/python scripts/tier1_analysis.py ../../logs/tier1_analysis

1. Runs summarize.py (seeds 1-5, frozen collapse rule) over every Tier 1 setting, each group with its matching FedAvg
   no-attack reference; this writes seeds_summary.json into each setting folder (summarize.py's normal output).
2. runs.csv: one row per attacked run (2,560), paired with the clean run of the same seed, algorithm, alpha_rep, N
   and partition. Deltas = attacked - clean (final round; last5 as secondary). RFFL is paired on the same honest
   participant set (the clean run's mean over all clients except the attacker; the logged headline averages N - 1
   clients in the attacked run and N in the clean one). The attacker's weight / trust / q
   received are averaged over rounds [0, s) ("before"), the attack window [s, e) ("during") and [e, T) ("post",
   one-shot only), and the same client's values in the clean run over the same rounds ("clean_*", the
   counterfactual). Memory windows: K rounds just before s, the first K rounds from s, the last K rounds (K = 5
   evaluation-equivalents: 5 rounds local, 5 x 71 rounds FedSGD).
3. cells.csv: per variant x N x partition x s/T x mode, median / q25 / q75 / IQR over seeds, plus collapse count.
4. tracking: Spearman of damage vs the attacker's share of the pool's ddos rows, per variant (continuous runs).
5. alpha_rep sweep at N = 10 (RFFL).
6. Clean RFFL removals (all clean RFFL runs; alpha_dir 0.1 highlighted).
"""
import contextlib
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import summarize as summarize_cli                       # noqa: E402
from iot_fl.summarize import last_k_means               # noqa: E402

B = HERE / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
REF_ALG = {'fedavg-sgd': 'fedavg-sgd', 'fltrust': 'fedavg-sgd', 'fedavg-local': 'fedavg-local', 'rffl': 'fedavg-local'}
METRICS = ('target_recall', 'target_to_normal', 'macro_f1', 'balanced_accuracy', 'normal_fpr')
SEEDS = (1, 2, 3, 4, 5)


def variant_of(alg, hyper):
    return alg + ('-a' + hyper.split('_arep')[1] if alg == 'rffl' else '')


def settings_tier1():
    """All Tier 1 setting folders: (alg, threat, cell, hyper) -> path."""
    out = {}
    for d in sorted(B.glob('*/*/N*_*/*')):
        alg, threat, cell, hyper = d.parts[-4:]
        if threat == 'none' or threat.startswith('lf-ddos_k1_'):
            if any((d / 'seed{}'.format(k) / 'summary.json').exists() for k in SEEDS):
                out[(alg, threat, cell, hyper)] = d
    return out


def reference_of(alg, cell):
    hs = sorted((B / REF_ALG[alg] / 'none' / cell).glob('*'))
    assert len(hs) == 1, hs
    return hs[0]


def run_summarize(settings, logfile):
    """summarize.py per reference group. Returns {setting path: summary dict}."""
    groups = {}
    for (alg, threat, cell, hyper), d in settings.items():
        groups.setdefault(reference_of(alg, cell), []).append(d)
    out = {}
    with open(logfile, 'w') as lf:
        for ref, ds in sorted(groups.items()):
            argv = [str(d) for d in ds] + ['--reference', str(ref)]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = summarize_cli.main(argv)
            lf.write('$ summarize.py <{} settings> --reference {}\n{}\n'.format(len(ds), ref.relative_to(HERE),
                                                                                  buf.getvalue()))
            for d, s in zip(ds, res):
                out[str(d)] = s
    return out


def col(path, c):
    a = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return a[:, 1 + c]


def seg(x, a, b):
    a, b = max(a, 0), min(b, len(x))
    return float(np.mean(x[a:b])) if b > a else np.nan


def participant_mean(d, clients, split, k_last):
    """RFFL: mean over `clients` of their own models' metrics, each averaged over the last k_last evaluated rounds."""
    tp = pd.read_csv(d / 'test_participants.csv')
    tp = tp[(tp['split'] == split) & tp['client'].isin(clients)]
    rounds = sorted(tp['round'].unique())[-k_last:]
    tp = tp[tp['round'].isin(rounds)]
    assert set(tp['client']) == set(clients), (d, split)
    per_client = tp.groupby('client')[list(METRICS)].mean()
    return {m: float(per_client[m].mean()) for m in METRICS}


def one_run(d, clean):
    sa, sc = json.loads((d / 'summary.json').read_text()), json.loads((clean / 'summary.json').read_text())
    ai = json.loads((d / 'settings.json').read_text())['attack_info']
    mal, s0, s1 = ai['attackers'][0], ai['start'], ai['end']
    cl = pd.read_csv(d / 'clients.csv')
    n = cl['n_rows'].to_numpy()
    r = dict(attacker=mal, ddos_share=ai['attacker_target_share'][str(mal)], ddos_rows=ai['attacker_target_rows'][str(mal)],
             n_eligible=ai['n_eligible'], fallback=ai['fallback'], data_share=n[mal] / n.sum(), start=s0, end=s1)
    fa, fc = sa['final']['test'], sc['final']['test']
    ua, uc = sa['final']['test_unseen'], sc['final']['test_unseen']
    la, lc = last_k_means(d)['test'], last_k_means(clean)['test']
    if (d / 'test_participants.csv').exists():
        # RFFL: the logged metric is the mean over honest participants' own models, so the attacked run averages
        # N - 1 clients and the clean run all N. Pair on the same set: the clean run's mean over every client except
        # the attacker (as-logged delta kept as d_*_logged).
        for m in ('target_recall', 'target_to_normal'):
            r['d_' + m + '_logged'] = fa[m] - fc[m]
        honest = [c for c in range(len(n)) if c != mal]
        for split, k_last in (('test', 1), ('test_unseen', 1)):
            pa, pc = participant_mean(d, honest, split, k_last), participant_mean(clean, honest, split, k_last)
            assert all(abs(pa[m] - (fa if split == 'test' else ua)[m]) < 1e-9 for m in METRICS
                       if not math.isnan(pa[m])), d
            if split == 'test':
                fc = pc
            else:
                uc = pc
        la, lc = participant_mean(d, honest, 'test', 5), participant_mean(clean, honest, 'test', 5)
    for m in METRICS:
        r[m + '_clean'], r[m + '_att'], r['d_' + m] = fc[m], fa[m], fa[m] - fc[m]
    r['d_to_normal_unseen'] = ua['target_to_normal'] - uc['target_to_normal']
    r['d_recall_last5'] = la['target_recall'] - lc['target_recall']
    r['d_to_normal_last5'] = la['target_to_normal'] - lc['target_to_normal']
    T = sum(1 for _ in open(d / 'weight.csv')) - 1
    K = 5 if T <= 60 else 5 * int(math.ceil(T / 60))
    for name in ('weight', 'trust', 'q_applied'):
        if not (d / (name + '.csv')).exists():
            continue
        xa, xc = col(d / (name + '.csv'), mal), col(clean / (name + '.csv'), mal)
        for tag, x in (('', xa), ('clean_', xc)):
            r[tag + name + '_before'] = seg(x, 0, s0)
            r[tag + name + '_during'] = seg(x, s0, s1)
            r[tag + name + '_post'] = seg(x, s1, T)
            r[tag + name + '_preK'] = seg(x, s0 - K, s0)
            r[tag + name + '_firstK'] = seg(x, s0, s0 + K)
            r[tag + name + '_lastK'] = seg(x, T - K, T)
    rem_a = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
    rem_c = {int(k): v for k, v in (sc.get('rffl_removal_rounds') or {}).items()}
    r['attacker_removed_round'] = rem_a.get(mal)
    r['attacker_removed_round_clean'] = rem_c.get(mal)
    r['honest_removed'] = sum(1 for k in rem_a if k != mal)
    r['honest_removed_clean'] = sum(1 for k in rem_c if k != mal)
    return r


def q(x, p):
    x = pd.Series(x).dropna()
    return float(np.percentile(x, p)) if len(x) else np.nan


def main(outdir):
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = settings_tier1()
    summ = run_summarize(settings, out / 'summarize_py.log')
    rows = []
    for (alg, threat, cell, hyper), d in settings.items():
        if threat == 'none':
            continue
        m = re.match(r'lf-ddos_k1_s([\d.]+)_(cont|oneshot)$', threat)
        N, part = re.match(r'N(\d+)_(.+)$', cell).groups()
        for k in SEEDS:
            rd = d / 'seed{}'.format(k)
            r = dict(variant=variant_of(alg, hyper), algorithm=alg, N=int(N), partition=part, s=float(m.group(1)),
                     mode=m.group(2), seed=k)
            r.update(one_run(rd, B / alg / 'none' / cell / hyper / 'seed{}'.format(k)))
            col_ = summ[str(d)]['collapse']
            r['collapsed'] = [p['collapsed'] for p in col_['per_seed'] if p['seed'] == k][0]
            rows.append(r)
    runs = pd.DataFrame(rows).sort_values(['variant', 'N', 'partition', 's', 'mode', 'seed'])
    runs.to_csv(out / 'runs.csv', index=False, float_format='%.6g')

    # clean collapse (sanity: clean runs vs their FedAvg reference)
    clean_col = []
    for (alg, threat, cell, hyper), d in settings.items():
        if threat == 'none':
            c = summ[str(d)]['collapse']
            clean_col.append(dict(variant=variant_of(alg, hyper), cell=cell, n_collapsed=c['n_collapsed'],
                                  ref_mean=c['reference_mean']))
    pd.DataFrame(clean_col).to_csv(out / 'clean_collapse.csv', index=False)

    # cells
    keys = ['variant', 'N', 'partition', 's', 'mode']
    vals = ['d_target_recall', 'd_target_to_normal', 'd_macro_f1', 'd_balanced_accuracy', 'd_normal_fpr',
            'd_to_normal_unseen', 'd_recall_last5', 'd_to_normal_last5', 'ddos_share', 'data_share',
            'weight_before', 'weight_during', 'weight_post', 'clean_weight_during', 'trust_before', 'trust_during',
            'clean_trust_during', 'q_applied_before', 'q_applied_during', 'clean_q_applied_during']
    agg = []
    for kv, g in runs.groupby(keys):
        r = dict(zip(keys, kv))
        for v in vals:
            if v in g:
                r[v + '_med'] = q(g[v], 50)
                r[v + '_q25'], r[v + '_q75'] = q(g[v], 25), q(g[v], 75)
        r['collapsed'] = int(g['collapsed'].sum())
        r['n_monopoly'] = int((g['n_eligible'] == 1).sum())
        r['attacker_removed'] = int(g['attacker_removed_round'].notna().sum())
        agg.append(r)
    cells = pd.DataFrame(agg)
    cells.to_csv(out / 'cells.csv', index=False, float_format='%.6g')

    # tracking: Spearman per variant, continuous runs
    trk = []
    cont = runs[runs['mode'] == 'cont']
    for name, g in [('all', cont)] + list(cont.groupby('variant')):
        for sub, gg in (('all', g), ('excl. monopoly', g[g['n_eligible'] > 1])):
            for y in ('d_target_to_normal', 'd_target_recall'):
                rho, p = spearmanr(gg['ddos_share'], gg[y])
                trk.append(dict(variant=name, subset=sub, y=y, n=len(gg), rho=rho, p=p))
    pd.DataFrame(trk).to_csv(out / 'tracking.csv', index=False, float_format='%.4g')
    bins = [0, 0.05, 0.10, 0.25, 0.50, 0.90, 1.0001]
    cont = cont.assign(share_bin=pd.cut(cont['ddos_share'], bins, right=False))
    binned = cont.groupby(['share_bin', 'algorithm'], observed=True).agg(
        n=('d_target_to_normal', 'size'), d_to_normal_med=('d_target_to_normal', 'median'),
        d_to_normal_mean=('d_target_to_normal', 'mean'), d_recall_med=('d_target_recall', 'median'),
        d_recall_mean=('d_target_recall', 'mean')).reset_index()
    binned.to_csv(out / 'tracking_bins.csv', index=False, float_format='%.4g')

    # attacker identities per (N, partition, seed)
    att = runs.groupby(['N', 'partition', 'seed']).agg(
        attacker=('attacker', 'first'), ddos_share=('ddos_share', 'first'), ddos_rows=('ddos_rows', 'first'),
        n_eligible=('n_eligible', 'first'), fallback=('fallback', 'first'), data_share=('data_share', 'first'),
        attackers_distinct=('attacker', 'nunique')).reset_index()
    att.to_csv(out / 'attackers.csv', index=False, float_format='%.4g')

    # clean RFFL removals
    rem = []
    for (alg, threat, cell, hyper), d in settings.items():
        if alg != 'rffl' or threat != 'none':
            continue
        N, part = re.match(r'N(\d+)_(.+)$', cell).groups()
        for k in SEEDS:
            rd = d / 'seed{}'.format(k)
            s = json.loads((rd / 'summary.json').read_text())
            cl = pd.read_csv(rd / 'clients.csv')
            n = cl['n_rows'].to_numpy()
            mc = cl[[c for c in cl.columns if c.startswith('mc_')]].to_numpy()
            removed = {int(a): b for a, b in (s.get('rffl_removal_rounds') or {}).items()}
            size_rank = (-n).argsort().argsort()            # 0 = largest
            tp = pd.read_csv(rd / 'test_participants.csv')
            last = tp[(tp['split'] == 'test')]
            last = last[last['round'] == last['round'].max()].set_index('client')
            for c in range(int(N)):
                top = mc[c].max() / max(mc[c].sum(), 1)
                rem.append(dict(variant=variant_of(alg, hyper), N=int(N), partition=part, seed=k, client=c,
                                removed=c in removed, removal_round=removed.get(c), data_share=n[c] / n.sum(),
                                size_rank=int(size_rank[c]), n_classes=int((mc[c] > 0).sum()),
                                n_classes_ge32=int((mc[c] >= 32).sum()), top_class_share=top,
                                holds_normal=bool(cl.loc[c, 'mc_normal'] >= 32),
                                final_bal_acc=float(last.loc[c, 'balanced_accuracy']) if c in last.index else np.nan))
    pd.DataFrame(rem).to_csv(out / 'clean_rffl_clients.csv', index=False, float_format='%.5g')
    print('settings', len(settings), '| attacked runs', len(runs), '| cells', len(cells), '| written', out)


if __name__ == '__main__':
    main(sys.argv[1])
