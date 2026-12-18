"""Seeds -> summary for iot_fl result settings (IOT_PHASE2_PLAN §2, §11; collapse definition frozen 2026-12-03).

A *setting* folder holds one run per seed: <setting>/seed<k>/{summary.json, settings.json, test.csv, ...}.
- Reporting seeds are 1-5; seed 0 is the tuning seed and is excluded unless include_seed0=True.
- Runs without summary.json are incomplete; they are listed and excluded.
- Statistics per metric: n, mean, std (ddof = 1), median, q25, q75, IQR, min, max, per-seed values. NaN values (for
  example the recall of a class absent from the unseen subset) are skipped and n says how many values were used.
- Summarised blocks: final test / test_unseen / val, the best-on-validation round's test metrics, and for RFFL the
  test_min / test_max over participants.

Collapse (predeclared collapse rule): a run has collapsed if its final balanced accuracy (test
split) is more than 20 percentage points below the mean final balanced accuracy of the matching FedAvg no-attack runs
(same dataset and configuration; mean over that setting's reporting seeds). Strictly below ref - 0.20. Onset = the first
evaluation round from which the run's test balanced accuracy stays below that threshold until the end.

Secondary metric (declared 2026-12-04, before any attack run): "last5" = for every split and metric, the mean over
the run's last 5 evaluations in test.csv (FedSGD: evaluated every 25 rounds, so the last 100 rounds; local protocols:
every round, so the last 5 rounds). The headline stays the final round; collapse uses the final round only.

Matching reference: same dataset, version, task, partition, alpha_dir and N (and min client size, batch size); the
FedAvg of the same protocol (fedavg-sgd for fedavg-sgd / fltrust, fedavg-local for fedavg-local / rffl); no attack.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

COLLAPSE_DROP = 0.20
COLLAPSE_METRIC = 'balanced_accuracy'
MATCH_KEYS = ('dataset', 'version', 'task', 'partition', 'alpha_dir', 'N', 'min_client_size', 'batch_size')
REFERENCE_ALGORITHM = {'fedavg-sgd': 'fedavg-sgd', 'fltrust': 'fedavg-sgd', 'fedavg-local': 'fedavg-local',
                       'rffl': 'fedavg-local', 'rffl-agg': 'fedavg-local', 'fltrust-local': 'fedavg-local',
                       'coord-median': 'fedavg-local', 'trimmed-mean': 'fedavg-local', 'multi-krum': 'fedavg-local'}
BLOCKS = ('test', 'test_unseen', 'val', 'test_min', 'test_max')


def seed_of(run_dir):
    name = Path(run_dir).name
    if not name.startswith('seed') or not name[4:].isdigit():
        raise ValueError('not a seed folder: {}'.format(run_dir))
    return int(name[4:])


def load_setting(setting_dir, include_seed0=False):
    """Returns (runs, incomplete). runs: list of dicts with seed, summary, settings, dir."""
    runs, incomplete = [], []
    for d in sorted(Path(setting_dir).glob('seed[0-9]*'), key=seed_of):
        k = seed_of(d)
        if k == 0 and not include_seed0:
            continue
        if not (d / 'summary.json').exists():
            incomplete.append(str(d))
            continue
        runs.append({'seed': k, 'dir': d, 'summary': json.loads((d / 'summary.json').read_text()),
                     'settings': json.loads((d / 'settings.json').read_text())})
    return runs, incomplete


def stats(values):
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    out = {'n': int(len(v))}
    if len(v) == 0:
        return out
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    out.update(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else float('nan'), median=float(med),
               q25=float(q25), q75=float(q75), iqr=float(q75 - q25), min=float(v.min()), max=float(v.max()))
    return out


def metric_table(blocks):
    """blocks: list over seeds of metric dicts -> {metric: stats + values}."""
    keys = []
    for b in blocks:
        for k, v in b.items():
            if k not in keys and isinstance(v, (int, float)) and k not in ('round',):
                keys.append(k)
    table = {}
    for k in keys:
        vals = [b.get(k, float('nan')) for b in blocks]
        table[k] = dict(stats(vals), values=[None if (isinstance(x, float) and math.isnan(x)) else x for x in vals])
    return table


LAST_K = 5


def last_k_means(run_dir, k=LAST_K):
    """{split: {metric: mean over the last k evaluation rows of that split}} from test.csv."""
    rows = {}
    with open(Path(run_dir) / 'test.csv') as f:
        for row in csv.DictReader(f):
            rows.setdefault(row['split'], []).append(row)
    out = {}
    for split, rs in rows.items():
        rs = sorted(rs, key=lambda r: int(r['round']))[-k:]
        metrics = {}
        for key in rs[0]:
            if key in ('round', 'split'):
                continue
            vals = [float(r[key]) for r in rs if r[key] != '']
            metrics[key] = float(np.mean(vals)) if vals else float('nan')
        metrics['first_round'], metrics['last_round'] = int(rs[0]['round']), int(rs[-1]['round'])
        out[split] = metrics
    return out


def test_curve(run_dir, split='test', metric=COLLAPSE_METRIC):
    rounds, vals = [], []
    with open(Path(run_dir) / 'test.csv') as f:
        for row in csv.DictReader(f):
            if row['split'] == split:
                rounds.append(int(row['round']))
                vals.append(float(row[metric]) if row[metric] != '' else float('nan'))
    return rounds, vals


def collapse_onset(rounds, vals, threshold):
    """First evaluation round from which every later value (inclusive) is below threshold; None if the run never
    stays below until the end."""
    onset = None
    for r, v in zip(rounds, vals):
        if v < threshold:
            if onset is None:
                onset = r
        else:
            onset = None
    return onset


def _match_value(settings, k):
    """run_fl.py stores `partition` as a dict whose class histograms and sizes differ per seed; only its
    seed-invariant kind is a matching key (alpha_dir and min_client_size are separate keys). Fixed 2026-12-05: the
    whole dict was compared, so real runs never matched a reference of another seed."""
    v = settings.get(k)
    if k == 'partition' and isinstance(v, dict):
        return v.get('kind')
    return v


def check_reference(run_settings, ref_settings):
    problems = []
    for k in MATCH_KEYS:
        if _match_value(run_settings, k) != _match_value(ref_settings, k):
            problems.append('{}: run {!r} vs reference {!r}'.format(k, _match_value(run_settings, k),
                                                                    _match_value(ref_settings, k)))
    want = REFERENCE_ALGORITHM.get(run_settings['algorithm'])
    if ref_settings['algorithm'] != want:
        problems.append('reference algorithm {!r}; the matching FedAvg for {!r} is {!r}'.format(
            ref_settings['algorithm'], run_settings['algorithm'], want))
    if ref_settings.get('attack', 'none') not in (None, 'none'):
        problems.append('reference has an attack ({!r}); it must be no-attack'.format(ref_settings.get('attack')))
    if problems:
        raise ValueError('reference does not match: ' + '; '.join(problems))


def reference_mean(ref_dir, runs, include_seed0=False):
    """Mean final test balanced accuracy of the reference's reporting seeds; every run is checked against every
    reference run."""
    ref_runs, _ = load_setting(ref_dir, include_seed0)
    if not ref_runs:
        raise ValueError('reference {} has no complete runs'.format(ref_dir))
    for run in runs:
        for r in ref_runs:
            check_reference(run['settings'], r['settings'])
    vals = [r['summary']['final']['test'][COLLAPSE_METRIC] for r in ref_runs]
    return float(np.mean(vals)), [r['seed'] for r in ref_runs], vals


def summarize_setting(setting_dir, reference_dir=None, include_seed0=False):
    runs, incomplete = load_setting(setting_dir, include_seed0)
    out = {'setting': str(setting_dir), 'seeds': [r['seed'] for r in runs], 'incomplete': incomplete,
           'n_runs': len(runs)}
    if not runs:
        return out
    algos = {r['settings']['algorithm'] for r in runs}
    if len(algos) != 1:
        raise ValueError('mixed algorithms in {}: {}'.format(setting_dir, algos))
    out['algorithm'] = algos.pop()
    out['final'] = {b: metric_table([r['summary']['final'][b] for r in runs])
                    for b in BLOCKS if all(b in r['summary']['final'] for r in runs)}
    last = [last_k_means(r['dir']) for r in runs]
    out['last5'] = {b: metric_table([x[b] for x in last]) for b in BLOCKS if all(b in x for x in last)}
    best = [r['summary'].get('best_on_validation') for r in runs]
    if all(best):
        out['best_on_validation'] = {'round': metric_table([{'round_': b['round']} for b in best])['round_'],
                                     'test': metric_table([b['test'] for b in best])}
    for key in ('all_zero_trust_rounds', 'wall_s'):
        vals = [r['summary'].get(key) for r in runs]
        if all(v is not None for v in vals):
            out[key] = dict(stats(vals), values=vals)
    removals = [r['summary'].get('rffl_removal_rounds') for r in runs]
    if all(x is not None for x in removals):
        out['rffl_removal_rounds'] = {str(r['seed']): x for r, x in zip(runs, removals)}
    if reference_dir is not None:
        ref_mean, ref_seeds, ref_vals = reference_mean(reference_dir, runs, include_seed0)
        threshold = ref_mean - COLLAPSE_DROP
        per_seed = []
        for r in runs:
            final = r['summary']['final']['test'][COLLAPSE_METRIC]
            # a diverged run (non-finite update; run_fl, 2026-12-06) is collapsed whatever its last evaluation
            collapsed = bool(final < threshold) or bool(r['summary'].get('diverged'))
            onset = collapse_onset(*test_curve(r['dir']), threshold) if collapsed else None
            per_seed.append({'seed': r['seed'], 'final_balanced_accuracy': final, 'collapsed': collapsed,
                             'onset_round': onset, 'diverged_round': (r['summary'].get('diverged') or {}).get('round')})
        n_c = sum(p['collapsed'] for p in per_seed)
        out['collapse'] = {'definition': 'final test balanced accuracy < reference mean - 0.20 (frozen 2026-12-03)',
                           'reference': str(reference_dir), 'reference_seeds': ref_seeds,
                           'reference_values': ref_vals, 'reference_mean': ref_mean, 'threshold': threshold,
                           'n_collapsed': n_c, 'proportion_collapsed': n_c / len(per_seed), 'per_seed': per_seed}
    return out


def headline(summary, metrics=('balanced_accuracy', 'macro_f1', 'normal_fpr', 'target_recall', 'target_to_normal')):
    """Short text table: mean +- std | median [IQR] | per-seed, for final test and test_unseen."""
    lines = ['{} ({} runs: seeds {}){}'.format(summary['setting'], summary['n_runs'], summary['seeds'],
                                               '; INCOMPLETE: {}'.format(summary['incomplete'])
                                               if summary['incomplete'] else '')]
    for block in ('test', 'test_unseen'):
        t = summary.get('final', {}).get(block, {})
        for m in metrics:
            s = t.get(m)
            if not s or s['n'] == 0:
                continue
            lines.append('  final {:<11} {:<17} {:.4f} ± {:.4f} | median {:.4f} [IQR {:.4f}] | {}'.format(
                block, m, s['mean'], s['std'] if not math.isnan(s['std']) else 0.0, s['median'], s['iqr'],
                ' '.join('{:.4f}'.format(v) if v is not None else 'nan' for v in s['values'])))
            l5 = summary.get('last5', {}).get(block, {}).get(m)
            if l5 and l5['n']:
                lines.append('  last5 {:<11} {:<17} {:.4f} ± {:.4f} | median {:.4f} [IQR {:.4f}]  (secondary)'.format(
                    block, m, l5['mean'], l5['std'] if not math.isnan(l5['std']) else 0.0, l5['median'], l5['iqr']))
    c = summary.get('collapse')
    if c:
        lines.append('  collapse: {}/{} ({:.0%}) below {:.4f} (reference mean {:.4f}); onsets {}'.format(
            c['n_collapsed'], len(c['per_seed']), c['proportion_collapsed'], c['threshold'], c['reference_mean'],
            {p['seed']: p['onset_round'] for p in c['per_seed'] if p['collapsed']}))
    return '\n'.join(lines)
