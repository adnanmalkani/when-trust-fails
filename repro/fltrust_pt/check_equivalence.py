"""Step A vs Step B equivalence check: same seed and settings, loop/CPU vs vmap/MPS, short runs.

Cases: FLTrust no attack, FLTrust Trim attack, FedAvg no attack. For each case it runs the implementations into
FLTRUST_results/_equiv/<impl>-<device>/ (overwriting earlier check runs) and compares them with compare_runs.py.
Verdict: test error within --tol (default 0.005) at every evaluation, for every case.

Control (on by default): vmap on CPU vs loop on CPU. Same device and same maths; only the float summation order
differs. Step A and Step B can never be bit-identical (measured per-client gradient differences reach ~1e-3 relative
on a few ill-conditioned batches). The demo's learning rate is in a chaotic regime, so such differences can grow
over the run. Reading the results:
  - round-1 cos/weight agree to ~1e-4 and the control passes  -> implementations equivalent;
  - main comparison fails but the control fails similarly     -> numerical divergence, not an implementation error;
  - round 1 already disagrees, or only the MPS pair fails     -> investigate.

Usage: python check_equivalence.py [--seed 1] [--niter 50] [--eval-every 10] [--no-control]
"""
import argparse
import subprocess
import sys
from pathlib import Path

from compare_runs import compare

HERE = Path(__file__).resolve().parent
CASES = [('fltrust', 'no'), ('fltrust', 'trim_attack'), ('fedavg', 'no')]


def run(impl, device, agg, byz, a, out_root):
    out = out_root / '{}-{}'.format(impl, device)
    cmd = [sys.executable, '-u', str(HERE / 'run_fltrust.py'), '--seed', str(a.seed), '--niter', str(a.niter),
           '--eval-every', str(a.eval_every), '--aggregation', agg, '--byz_type', byz,
           '--impl', impl, '--device', device, '--out', str(out), '--overwrite']
    print('\n$', ' '.join(cmd[1:]), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    tail = [l for l in res.stdout.splitlines() if l.startswith(('run dir:', 'final'))]
    print('\n'.join(tail))
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-2000:])
        sys.exit('run failed: {} {} {} {}'.format(impl, device, agg, byz))
    return Path(tail[0].split('run dir:', 1)[1].strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--niter', type=int, default=50)
    p.add_argument('--eval-every', dest='eval_every', type=int, default=10)
    p.add_argument('--tol', type=float, default=0.005)
    p.add_argument('--no-control', dest='control', action='store_false',
                   help='skip the vmap-on-CPU control runs')
    a = p.parse_args()
    out_root = HERE / 'FLTRUST_results' / '_equiv'
    results = []
    for agg, byz in CASES:
        A = run('loop', 'cpu', agg, byz, a, out_root)
        B = run('vmap', 'mps', agg, byz, a, out_root)
        print('\n[{} / {}] loop-cpu vs vmap-mps'.format(agg, byz))
        results.append(('{}/{} loop-cpu vs vmap-mps'.format(agg, byz), compare(A, B, a.tol)['pass']))
        if a.control:
            C = run('vmap', 'cpu', agg, byz, a, out_root)
            print('\n[{} / {}] CONTROL loop-cpu vs vmap-cpu'.format(agg, byz))
            results.append(('{}/{} CONTROL loop-cpu vs vmap-cpu'.format(agg, byz), compare(A, C, a.tol)['pass']))
    print('\n==== SUMMARY (tol {}) ===='.format(a.tol))
    for name, ok in results:
        print('{:45s} {}'.format(name, 'PASS' if ok else 'FAIL'))
    ok = all(r[1] for r in results)
    print('OVERALL:', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
