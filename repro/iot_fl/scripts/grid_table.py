"""Tabulate one seed of the TON_IoT clean grid (scripts/clean_grid.sh): per algorithm x partition x N, final test
balanced accuracy, macro-F1, unseen-subset balanced accuracy, wall time (+ RFFL min participant, removals; FLTrust
all-zero-trust rounds). Read-only.

    .venv/bin/python scripts/grid_table.py <seed>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'
HYPER = {'fedavg-sgd': 'lr0.1_b32_T4250', 'fltrust': 'lr0.1_b32_T4250_root100',
         'fedavg-local': 'lr0.5_b32_E1_T60_clip3.0675', 'rffl': 'lr0.5_b32_E1_T60_clip3.0675_arep0.95'}
PARTS = ['iid', 'dir1', 'dir0.5', 'dir0.1']


def main(seed):
    rows = []
    for alg, hyper in HYPER.items():
        for part in PARTS:
            for N in (5, 10, 20):
                d = ROOT / alg / 'none' / 'N{}_{}'.format(N, part) / hyper / 'seed{}'.format(seed)
                if not (d / 'summary.json').exists():
                    rows.append((alg, part, N, None))
                    continue
                s = json.loads((d / 'summary.json').read_text())
                f = s['final']
                extra = ''
                if alg == 'rffl':
                    extra = 'min participant {:.3f}; removed {}'.format(f['test_min']['balanced_accuracy'],
                                                                         s['rffl_removal_rounds'] or 'none')
                if alg == 'fltrust':
                    extra = 'all-zero-trust rounds {}'.format(s['all_zero_trust_rounds'])
                rows.append((alg, part, N, (f['test']['balanced_accuracy'], f['test']['macro_f1'],
                                            f['test_unseen']['balanced_accuracy'], s['wall_s'], extra)))
    print('| Algorithm | Partition | N | Test bal. acc. | Test macro-F1 | Unseen bal. acc. | Wall (s) | Notes |')
    print('|---|---|---|---|---|---|---|---|')
    total = 0.0
    for alg, part, N, r in rows:
        if r is None:
            print('| {} | {} | {} | missing | | | | |'.format(alg, part, N))
            continue
        total += r[3]
        print('| {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.0f} | {} |'.format(alg, part, N, *r[:3], r[3], r[4]))
    print('\ncomplete runs: {} / {}; total wall {:.1f} min'.format(sum(r[3] is not None for r in rows), len(rows),
                                                                  total / 60))
    return rows


if __name__ == '__main__':
    main(int(sys.argv[1]))
