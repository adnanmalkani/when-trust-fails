"""Run a named grid resumably in parallel lanes (iot_fl/gridrun.py).

    .venv/bin/python -u run_grid.py clean-ton --seeds 1,2,3,4,5 --lanes 2 --threads 4
    .venv/bin/python -u run_grid.py clean-ton --seeds 2 --dry-run

Safe to Ctrl+C and to rerun: completed runs are skipped, interrupted ones quarantined and rerun, nothing is overwritten.
Several runners (for example Tabs 1 and 3) may work on the same grid; per-run locks keep them apart.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from iot_fl.gridrun import job_dir, run_jobs, status
from iot_fl.grids import GRIDS

HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('grid', choices=sorted(GRIDS))
    p.add_argument('--seeds', required=True, help='comma-separated, e.g. 1,2,3,4,5')
    p.add_argument('--lanes', type=int, default=1)
    p.add_argument('--threads', type=int, default=None, help='torch threads per run')
    p.add_argument('--dry-run', action='store_true', help='only list job states')
    a = p.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(',')]
    jobs = GRIDS[a.grid](seeds)
    if a.dry_run:
        counts = {}
        for j in jobs:
            st = status(job_dir(j)[0])
            counts[st] = counts.get(st, 0) + 1
        print('{} jobs: {}'.format(len(jobs), counts))
        return 0
    stamp = time.strftime('%Y%m%d-%H%M%S')
    logdir = HERE.parent.parent / 'logs'
    logfile = logdir / 'grid_{}_seeds{}_{}.log'.format(a.grid, a.seeds.replace(',', '-'), stamp)
    with open(logfile, 'w') as lf:
        def log(msg):
            line = '{} {}'.format(time.strftime('%H:%M:%S'), msg)
            print(line, flush=True)
            lf.write(line + '\n')
            lf.flush()
        log('grid {} seeds {} lanes {} threads {}: {} jobs'.format(a.grid, seeds, a.lanes, a.threads, len(jobs)))
        rec = run_jobs(jobs, a.lanes, a.threads, log=log, joblog_dir=HERE / 'IOT_results' / '_joblogs')
        log('summary: ok {} | failed {} | already done {} | locked elsewhere {} | quarantined {} | not started {} | '
            'interrupted {} | elapsed {:.1f} min'.format(rec['ok'], len(rec['failed']), rec['done_before'],
                                                        rec['locked_elsewhere'], len(rec['quarantined']),
                                                        rec['not_started'], rec['interrupted'], rec['elapsed_s'] / 60))
        for f in rec['failed']:
            log('FAILED: {}'.format(f))
    print('log: {}'.format(logfile))
    return 130 if rec['interrupted'] else (1 if rec['failed'] else 0)


if __name__ == '__main__':
    sys.exit(main())
