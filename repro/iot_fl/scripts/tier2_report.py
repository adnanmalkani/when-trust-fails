"""Tier 2 report (read-only): the declared Tier 2 metrics (iot_fl/attack_metrics.py) for every attacked run of a grid,
paired with its matching clean run.

    .venv/bin/python scripts/tier2_report.py smoke-tier2 --seeds 0
    .venv/bin/python scripts/tier2_report.py tier2-ton --seeds 1,2,3,4,5 --csv ../../logs/tier2_runs.csv

Prints one row per attacked run; --csv writes the same rows (put it outside the repo, e.g. under logs/).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import paired_tier2      # noqa: E402
from iot_fl.gridrun import job_dir, status          # noqa: E402
from iot_fl.grids import GRIDS                      # noqa: E402


def clean_of(att_dir):
    p = Path(att_dir).parts
    i = p.index('multiclass') if 'multiclass' in p else p.index('binary')
    return Path(*p[:i + 2], 'none', *p[i + 3:])


def row(att, clean):
    p = paired_tier2(att, clean)
    m = p['attackers'][0]
    pa = p['per_attacker'][m]
    st = Path(att).parts
    r = dict(attack=p['attack'], algorithm=p['algorithm'], alpha_rep=p['alpha_rep'], N=p['N'],
             partition=st[-3].split('_', 1)[1], s=p['s'], mode=p['mode'], seed=int(st[-1][4:]), attacker=m, K=p['K'],
             tte=pa['tte']['tte'], tte_censored=pa['tte']['censored'], tte_via=pa['tte']['via'],
             tte_excluded_before=pa['tte']['excluded_before_switch'],
             tte_clean=pa['tte_clean']['tte'], tte_clean_censored=pa['tte_clean']['censored'],
             tte_smoothed=pa['tte_smoothed']['tte'], tte_smoothed_censored=pa['tte_smoothed']['censored'],
             tte_smoothed_clean=pa['tte_smoothed_clean']['tte'],
             w_pre=pa['retained']['pre_mean'], w_firstK=pa['retained']['post_mean'],
             weight_retained=pa['retained']['retained'], w_firstK_clean=pa['retained_clean']['post_mean'],
             retained_vs_clean=pa['retained_vs_clean'], diverged_round=p['diverged_round'])
    for name in ('trust', 'q_applied'):
        if name in pa:
            r[name + '_pre'] = pa[name]['pre_mean']
            r[name + '_firstK'] = pa[name]['first_K_mean']
            r[name + '_firstK_clean'] = pa[name]['clean_first_K_mean']
    for label in ('window', 'final'):
        dmg = p['damage'][label]
        r[label + '_round'] = dmg['round']
        for k, v in dmg.items():
            if k.startswith('d_'):
                r[label + '_' + k] = v
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('grid', choices=sorted(GRIDS))
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--csv', default=None)
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(',')]
    rows, missing = [], 0
    for j in GRIDS[a.grid](seeds):
        if '--attack' not in j:
            continue
        d = job_dir(j)[0]
        c = clean_of(d)
        if status(d) != 'done' or not (c / 'summary.json').exists():
            missing += 1
            continue
        rows.append(row(d, c))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 60)
    pd.set_option('display.max_rows', 500)
    if len(df):
        cols = ['attack', 'algorithm', 'alpha_rep', 'N', 'partition', 's', 'mode', 'seed', 'attacker', 'tte',
                'tte_censored', 'tte_via', 'tte_clean', 'tte_smoothed', 'tte_smoothed_clean', 'w_pre', 'w_firstK',
                'weight_retained', 'retained_vs_clean', 'trust_pre', 'trust_firstK', 'trust_firstK_clean',
                'window_round', 'window_d_balanced_accuracy', 'window_d_macro_f1', 'final_d_balanced_accuracy',
                'final_d_macro_f1', 'final_d_target_to_normal', 'diverged_round']
        print(df[[c for c in cols if c in df]].round(3).to_string(index=False))
    print('{} attacked runs reported; {} not complete (or clean reference missing)'.format(len(df), missing))
    if a.csv:
        df.to_csv(a.csv, index=False, float_format='%.6g')
        print('written', a.csv)
    return df


if __name__ == '__main__':
    main()
