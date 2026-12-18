"""PyTorch port of the FLTrust demo (fltrust/test_byz_p.py). --impl loop (Step A) or vmap (Step B), on CPU or MPS.
NNPACK is disabled on import of fltrust_pt, and every run starts with a float32-vs-float64 gradient self-check.

Defaults reproduce the demo. Flags select the paper's version of each known mismatch:
  --root-sampling uniform     paper Case I/II instead of the demo's 10-per-class stratified draw
  --server-batch 32           paper Alg. 2 server batch instead of all root examples
  --attacker-sees-server 0    Trim attacker without the server update (paper threat model)
"""
import argparse
import copy
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from fltrust_pt import nnpack_enabled
from fltrust_pt.aggregation import fedavg, fltrust
from fltrust_pt.attacks import ATTACKS
from fltrust_pt.clients import VmapClientGrads, draw_minibatches, flat_grad, loop_client_grads
from fltrust_pt.data import assign_data, load_fmnist
from fltrust_pt.model import make_cnn, mxnet_xavier_init_
from fltrust_pt.runlog import RunLogger, write_json

HERE = Path(__file__).resolve().parent


def nonneg_int(s):
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError('must be >= 0 (the demo crashed on its default -1)')
    return v


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # demo flags and defaults (test_byz_p.py:13-26)
    p.add_argument('--server_pc', type=int, default=100, help='root dataset size')
    p.add_argument('--dataset', default='FashionMNIST', choices=['FashionMNIST'])
    p.add_argument('--bias', type=float, default=0.5, help='non-IID degree q')
    p.add_argument('--net', default='cnn', choices=['cnn'])
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.006)
    p.add_argument('--nworkers', type=int, default=100)
    p.add_argument('--niter', type=int, default=2500)
    p.add_argument('--nbyz', type=int, default=20)
    p.add_argument('--byz_type', default='no', choices=sorted(ATTACKS))
    p.add_argument('--aggregation', default='fltrust', choices=['fltrust', 'fedavg'])
    p.add_argument('--p', type=float, default=0.1, help='root-set bias probability toward class 1')
    # replaces --nrepeats (default -1 crashed at test_byz_p.py:172)
    p.add_argument('--seed', type=nonneg_int, required=True)
    # paper-vs-demo switches; defaults = demo
    p.add_argument('--root-sampling', dest='root_sampling', default='stratified', choices=['stratified', 'uniform'])
    p.add_argument('--server-batch', dest='server_batch', default='full', choices=['full', '32'])
    p.add_argument('--attacker-sees-server', dest='attacker_sees_server', type=int, default=1, choices=[0, 1])
    # run plumbing
    p.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    p.add_argument('--impl', default='loop', choices=['loop', 'vmap'],
                   help='client gradients: loop = Step A (one call per client); vmap = Step B (all clients at once)')
    p.add_argument('--vmap-chunk', dest='vmap_chunk', type=int, default=None,
                   help='clients per vmap chunk (memory bound); default all')
    p.add_argument('--eval-every', dest='eval_every', type=int, default=50)
    p.add_argument('--data-root', dest='data_root', default=str(HERE.parent / 'datasets'))
    p.add_argument('--out', default=str(HERE / 'FLTRUST_results'))
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args(argv)


def run_dir(args):
    srv = args.attacker_sees_server if args.aggregation == 'fltrust' else 'na'
    setting = 'q{}_n{}_m{}_p{}_root-{}_sb-{}_srv-{}_lr{}_b{}_it{}'.format(
        args.bias, args.nworkers, args.nbyz, args.p, args.root_sampling, args.server_batch, srv,
        args.lr, args.batch_size, args.niter)
    return Path(args.out) / 'fmnist' / args.aggregation / args.byz_type / setting / 'seed{}'.format(args.seed)


def git_state():
    try:
        rev = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(HERE), 'status', '--porcelain', '--', '*.py'],
                                    capture_output=True, text=True).stdout.strip())
        return {'commit': rev or None, 'dirty_py': dirty}
    except OSError:
        return {'commit': None, 'dirty_py': None}


# Whole-gradient relative L2 limit, plus a looser per-tensor limit. Small bias gradients that sum near-cancelling
# terms reach ~5e-5 from ordinary float32 rounding; the NNPACK bug gave 2e-1 to 8e-1 per tensor.
SELFCHECK_TOL = 1e-4
SELFCHECK_TENSOR_TOL = 1e-3


def gradient_selfcheck(model, client_grads, X, y, client_idx_t, X_root, y_root, batch_size):
    """Compare the run's actual gradient paths (client path on its device/impl, server flat_grad) with float64 on CPU.

    Uses the first `batch_size` samples of clients 0 and 1 and the full root set: fixed indices, no RNG, so the run is
    unaffected. Returns the max relative L2 errors; the caller aborts above SELFCHECK_TOL.
    """
    m64 = copy.deepcopy(model).to('cpu').double()
    p64 = list(m64.parameters())
    mb = torch.stack([c[:batch_size] for c in client_idx_t[:2]]).to(X.device)
    U = client_grads(X, y, mb).detach().cpu().double()               # .cpu() first: MPS has no float64
    U64 = torch.stack([flat_grad(m64, p64, X[idx].cpu().double(), y[idx].cpu()) for idx in mb])
    g0 = flat_grad(model, list(model.parameters()), X_root, y_root).detach().cpu().double()
    g064 = flat_grad(m64, p64, X_root.cpu().double(), y_root.cpu())
    sizes = [p.numel() for p in p64]
    worst = 0.0
    for a, b in list(zip(U, U64)) + [(g0, g064)]:          # per parameter tensor, so small bias tensors count
        for x, r in zip(a.split(sizes), b.split(sizes)):
            worst = max(worst, float((x - r).norm() / r.norm().clamp(min=1e-30)))
    return {'client_rel_l2': max(float((a - b).norm() / b.norm()) for a, b in zip(U, U64)),
            'server_rel_l2': float((g0 - g064).norm() / g064.norm()),
            'worst_param_rel_l2': worst, 'tol': SELFCHECK_TOL, 'tensor_tol': SELFCHECK_TENSOR_TOL}


@torch.no_grad()
def root_loss(model, X, y):
    """Mean cross-entropy over the full root set; diagnostic only (no RNG use, no effect on training)."""
    return F.cross_entropy(model(X), y).item()


@torch.no_grad()
def test_error(model, X, y, bs=1000):
    wrong = 0
    for i in range(0, len(y), bs):
        wrong += (model(X[i:i + bs]).argmax(1) != y[i:i + bs]).sum().item()
    return wrong / len(y)


def main(args):
    out = run_dir(args)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit('refusing to overwrite existing run: {} (pass --overwrite)'.format(out))
    out.mkdir(parents=True, exist_ok=True)
    if args.nbyz > args.nworkers:
        sys.exit('--nbyz must be <= --nworkers')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        sys.exit('--device mps requested but MPS is not available')
    device = torch.device(args.device)

    # independent, seeded streams: partition, minibatches, attack noise; torch seed for init
    ss = np.random.SeedSequence(args.seed).spawn(3)
    data_rng = np.random.RandomState(int(ss[0].generate_state(1)[0]))
    train_rng = np.random.RandomState(int(ss[1].generate_state(1)[0]))
    attack_gen = torch.Generator().manual_seed(int(ss[2].generate_state(1)[0]))
    torch.manual_seed(args.seed)

    X_train, y_train, X_test, y_test = load_fmnist(args.data_root)
    root_idx, client_idx, client_group = assign_data(
        y_train.numpy(), args.bias, args.nworkers, args.server_pc, args.p, args.root_sampling, data_rng)
    sizes = np.array([len(c) for c in client_idx])
    if sizes.min() < args.batch_size:
        sys.exit('a client has {} < batch_size samples'.format(sizes.min()))
    if args.server_batch == '32' and len(root_idx) < 32:
        sys.exit('root set smaller than 32')
    client_idx_t = [torch.from_numpy(c) for c in client_idx]
    root_idx_t = torch.from_numpy(root_idx)
    X_root, y_root = X_train[root_idx_t].to(device), y_train[root_idx_t].to(device)
    X_tr, y_tr = X_train.to(device), y_train.to(device)        # training images on the compute device (~190 MB)
    X_test, y_test = X_test.to(device), y_test.to(device)

    model = mxnet_xavier_init_(make_cnn()).to(device)          # initialised on CPU (same weights on every device)
    params = list(model.parameters())
    client_grads = VmapClientGrads(model, args.vmap_chunk) if args.impl == 'vmap' else \
        (lambda X, y, mb: loop_client_grads(model, params, X, y, mb))
    d = sum(p.numel() for p in params)
    attack = ATTACKS[args.byz_type]
    n = args.nworkers

    # gradient self-check before anything is written to the run folder (aborting leaves it empty)
    selfcheck = gradient_selfcheck(model, client_grads, X_tr, y_tr, client_idx_t, X_root, y_root, args.batch_size)
    print('gradient self-check vs float64: client {client_rel_l2:.1e} | server {server_rel_l2:.1e} (tol {tol:.0e}) | '
          'worst parameter tensor {worst_param_rel_l2:.1e} (tol {tensor_tol:.0e}) | NNPACK {nn}'.format(
              nn='on' if nnpack_enabled() else 'off', **selfcheck))
    if max(selfcheck['client_rel_l2'], selfcheck['server_rel_l2']) > SELFCHECK_TOL or \
            selfcheck['worst_param_rel_l2'] > SELFCHECK_TENSOR_TOL:
        sys.exit('ABORT: float32 gradients deviate from float64 beyond tolerance. A CPU/GPU backend is computing '
                 'wrong gradients (NNPACK gradient mismatch).')

    root_counts = np.bincount(y_train.numpy()[root_idx], minlength=10).tolist()
    with open(out / 'clients.csv', 'w') as f:
        f.write('client,malicious,group,n_samples,' + ','.join('label{}'.format(k) for k in range(10)) + '\n')
        for i, c in enumerate(client_idx):
            hist = np.bincount(y_train.numpy()[c], minlength=10)
            f.write('{},{},{},{},{}\n'.format(i, int(i < args.nbyz), client_group[i], len(c), ','.join(map(str, hist))))
    settings = dict(vars(args), run_dir=str(out), n_params=d, root_class_counts=root_counts,
                    client_sizes={'min': int(sizes.min()), 'max': int(sizes.max()), 'mean': float(sizes.mean())},
                    torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(), git=git_state(),
                    python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                    loss_reduction='sum', nnpack_enabled=nnpack_enabled(), gradient_selfcheck=selfcheck)
    write_json(out / 'settings.json', settings)
    print('run dir:', out)
    print('params {} | clients {} (malicious {}) | samples/client min {} max {} | root {} per class {} | threads {} | {} on {}'.format(
        d, n, args.nbyz, sizes.min(), sizes.max(), len(root_idx), root_counts, torch.get_num_threads(), args.impl, device))

    per_client = ['cos', 'ts', 'weight', 'included', 'norm'] if args.aggregation == 'fltrust' else ['weight', 'included', 'norm']
    log = RunLogger(out, n, per_client)
    n_samples = torch.from_numpy(sizes).to(device)
    all_zero_rounds, evals = 0, []
    t0 = time.time()
    try:
        for it in range(1, args.niter + 1):
            mb_idx = draw_minibatches(train_rng, client_idx_t, args.batch_size).to(device)   # :223-224
            U = client_grads(X_tr, y_tr, mb_idx)                                             # :225-229
            server = None
            if args.aggregation == 'fltrust':                      # :231-238
                ridx = root_idx_t if args.server_batch == 'full' else \
                    root_idx_t[torch.from_numpy(train_rng.choice(len(root_idx), size=32, replace=False))]
                ridx = ridx.to(device)
                g0 = flat_grad(model, params, X_tr[ridx], y_tr[ridx])
                server = g0 if args.attacker_sees_server else None
            Ua = attack(U, args.nbyz, server=server, generator=attack_gen)
            if args.aggregation == 'fltrust':
                g, diag = fltrust(Ua, g0)
                all_zero_rounds += int(not diag['included'].any())
            else:
                g, diag = fedavg(Ua, n_samples)
            diag['root_loss'] = root_loss(model, X_root, y_root)  # pre-update model, same weights g0 was taken at
            with torch.no_grad():                                  # nd_aggregation.py:40-43
                vector_to_parameters(parameters_to_vector(params) - args.lr * g, params)
            log.log_round(it, diag)
            if it % args.eval_every == 0 or it == args.niter:     # :246-249
                err = test_error(model, X_test, y_test)
                el = time.time() - t0
                evals.append((it, err))
                log.log_test(it, err, el)
                print('iter {:5d}  test_err {:.4f}  elapsed {:7.1f}s'.format(it, err, el), flush=True)
    finally:
        log.close()

    best_it, best_err = min(evals, key=lambda e: (e[1], e[0]))
    summary = {'status': 'complete', 'final_iter': evals[-1][0], 'final_test_err': evals[-1][1],
               'best_iter': best_it, 'best_test_err': best_err, 'n_evals': len(evals),
               'rounds_all_ts_zero': all_zero_rounds, 'wall_s': round(time.time() - t0, 1)}
    write_json(out / 'summary.json', summary)
    print('final test_err {:.4f} (iter {}) | best {:.4f} (iter {}) | wall {:.1f}s'.format(
        summary['final_test_err'], summary['final_iter'], best_err, best_it, summary['wall_s']))


if __name__ == '__main__':
    main(parse_args())
