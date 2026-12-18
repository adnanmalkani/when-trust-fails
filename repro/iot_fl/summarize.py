"""Summarise iot_fl result settings over seeds (median, IQR, mean ± std, per-seed values, collapse).

    .venv/bin/python summarize.py IOT_results/ton-iot/v1/multiclass/fltrust/none/N10_dir0.5/<hyper> \\
        --reference IOT_results/ton-iot/v1/multiclass/fedavg-sgd/none/N10_dir0.5/<hyper>

Writes seeds_summary.json into each setting folder (use --no-write to only print). Seed 0 (tuning) is excluded unless
--include-seed0. Collapse needs --reference (the matching FedAvg no-attack setting); the definition is frozen.
"""
import argparse
import json
from pathlib import Path

from iot_fl.summarize import headline, summarize_setting


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('settings', nargs='+')
    p.add_argument('--reference', default=None, help='matching FedAvg no-attack setting folder (for collapse)')
    p.add_argument('--include-seed0', action='store_true')
    p.add_argument('--no-write', action='store_true')
    a = p.parse_args(argv)
    out = []
    for s in a.settings:
        summ = summarize_setting(s, a.reference, a.include_seed0)
        print(headline(summ))
        if not a.no_write and summ['n_runs']:
            (Path(s) / 'seeds_summary.json').write_text(json.dumps(summ, indent=1, default=str))
        out.append(summ)
    return out


if __name__ == '__main__':
    main()
