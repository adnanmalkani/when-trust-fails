"""One federated run on frozen processed data (IOT_PHASE2_PLAN.md). Algorithms: fedavg-sgd, fltrust (FedSGD); fedavg-local, rffl (local epochs; RFFL corrected by default).
Attacks (Phase 3): --attack lf-target (targeted label flip to Normal) with --switch-frac and --attack-mode.
Tier 2: --attack sign-flip (--sf-lambda) and --attack model-replacement (--mr-boost); same schedule and attacker rule.

    .venv/bin/python -u run_fl.py --dataset ton-iot --algorithm fedavg-sgd --N 10 --partition iid --seed 0 \\
        --rounds 500 --lr 0.1

Results: <out>/<dataset>/<version>/<task>/<algorithm>/<threat>/N<N>_<partition>/<hyper>/seed<k>/
Never overwrites an existing run folder unless --overwrite. summary.json is written last.
"""
import argparse
import csv
import copy
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import iot_fl  # noqa: F401  (NNPACK guard)
from iot_fl import data_fl, provenance
from iot_fl.aggregation import coord_median, fedavg, fltrust, multi_krum, trimmed_mean
from iot_fl.attacks import (ADAPTIVE_ATTACKS, CLEAN_DROPOUT_ATTACK, DEFAULT_TARGET, MANIPULATING, MINMAX_ATTACK,
                            MINMAX_DEFAULT_DEV, MINMAX_DEV_TYPES, MINMAX_GAMMA_INIT, MINMAX_TOL, POISONED_LABELS,
                            apply_adaptive_attack, attack_window, is_attack_round, labels_for_round,
                            manipulate_updates, minmax_attack, poisoned_labels, select_attackers, update_factor)
from iot_fl.attack_metrics import metric_window, time_to_exclusion, weight_retained, window_eval_round
from iot_fl.clients import VmapClientGrads, draw_minibatches, flat_grad, loop_client_grads
from iot_fl.local import VmapLocalTrainer, adaptive_clip_threshold, clip_updates, epoch_orders, loop_local_train
from iot_fl.rffl import (REMOVAL_START, RFFLState, counterfactual_cos, exclude_rffl_clients, mask_layerwise_topq,
                         reward_position, rffl_round)
from iot_fl.metrics import evaluate
from iot_fl.model import make_mlp
from iot_fl.partition import class_histograms, load_source_ips, make_partition, source_ip
from iot_fl.root import carve_root
from iot_fl.rng import STREAMS, stream, torch_generator
from iot_fl.runlog import RunLogger, write_json
from iot_fl.selfcheck import fedsgd_selfcheck, local_selfcheck

HERE = Path(__file__).resolve().parent
ALGORITHMS = ['fedavg-sgd', 'fltrust', 'fedavg-local', 'rffl', 'rffl-agg', 'fltrust-local',
              'coord-median', 'trimmed-mean', 'multi-krum']
ROBUST_LOCAL = {'coord-median', 'trimmed-mean', 'multi-krum'}
LOCAL = {'fedavg-local', 'rffl', 'rffl-agg', 'fltrust-local'} | ROBUST_LOCAL
CLIPPING_LOCAL = {'fedavg-local', 'rffl', 'rffl-agg'}
RFFL_ALGS = {'rffl', 'rffl-agg'}
FLTRUST_ALGS = {'fltrust', 'fltrust-local'}


def root_epoch_orders(rng, root_pos, E, root_B, mode):
    """Per-epoch index arrays for FLTrust-local server root training on D_0."""
    if mode == 'full':
        return [root_pos.copy() for _ in range(E)]
    n_keep = (len(root_pos) // root_B) * root_B if mode == 'drop-last' else len(root_pos)
    return [root_pos[rng.permutation(len(root_pos))][:n_keep] for _ in range(E)]


def nonneg_int(v):
    v = int(v)
    if v < 0:
        raise argparse.ArgumentTypeError('must be >= 0')
    return v


def clip_value(v):
    if v == 'none':
        return None
    v = float(v)
    if v <= 0:
        raise argparse.ArgumentTypeError('clip must be > 0 or none')
    return v


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=sorted(data_fl.DEFAULT_TASK))
    p.add_argument('--version', default='v1')
    p.add_argument('--task', choices=['multiclass', 'binary'], default=None, help='default: TON multiclass, Edge binary')
    p.add_argument('--algorithm', required=True, choices=ALGORITHMS)
    p.add_argument('--N', type=int, required=True)
    p.add_argument('--partition', choices=['iid', 'dirichlet', 'src-ip'], required=True)
    p.add_argument('--alpha-dir', dest='alpha_dir', type=float, default=None)
    p.add_argument('--ip-min-rows', dest='ip_min_rows', type=int, default=500,
                   help='src-ip partition minimum rows per client (smaller IP groups omitted, never merged)')
    p.add_argument('--ip-min-classes', dest='ip_min_classes', type=int, default=2,
                   help='src-ip partition minimum distinct classes per client')
    p.add_argument('--seed', type=nonneg_int, required=True, help='0 = tuning seed; 1-5 = reporting seeds')
    p.add_argument('--rounds', type=int, required=True)
    p.add_argument('--lr', type=float, required=True)
    p.add_argument('--batch-size', dest='batch_size', type=int, default=32)
    p.add_argument('--E', type=int, default=None, help='local epochs (local protocols only)')
    p.add_argument('--lr-decay', dest='lr_decay', type=float, default=0.977,
                   help='per-epoch learning-rate decay of the local protocols (RFFL: 0.977)')
    p.add_argument('--clip', type=clip_value, default=argparse.SUPPRESS,
                   help='Gamma: clip each local update to this norm (local protocols; mutually exclusive with '
                        '--adaptive-clip). "none" only for the seed-0 tuning run that measures Gamma')
    p.add_argument('--adaptive-clip', dest='adaptive_clip', type=float, default=None,
                   help='adaptive clipping multiplier lambda: C_t = lambda * median_{j in R_set}(||Delta_j||_2); '
                        'mutually exclusive with --clip (local protocols only)')
    p.add_argument('--eval-every', dest='eval_every', type=int, default=25)
    p.add_argument('--root-size', dest='root_size', type=int, default=100)
    p.add_argument('--root-mode', dest='root_mode', choices=['balanced', 'stratified'], default='balanced',
                   help='root-set class sampling: balanced (equal per class, default) or stratified (train prevalence)')
    p.add_argument('--root-batch', dest='root_batch', choices=['drop-last', 'full', 'keep-last'], default=None,
                   help='fltrust-local server root batching per epoch (default drop-last: drops partial final batch)')
    p.add_argument('--class-weights', dest='class_weights', choices=['none', 'inverse'], default='none',
                   help='cross-entropy class weights from the client training pool (applied identically to clients & root)')
    p.add_argument('--alpha-rep', dest='alpha_rep', type=float, default=None, help='RFFL reputation memory (published 0.95)')
    p.add_argument('--weight-cap', dest='weight_cap', type=float, default=None,
                   help='RFFL aggregation-weight cap multiplier c: enforce W_i <= c / N on active clients (rffl only)')
    p.add_argument('--rffl-threshold', dest='rffl_threshold', type=float, default=1.0 / 3.0,
                   help='RFFL removal coefficient: remove if reputation < coef / |R| (from round 10)')
    p.add_argument('--rffl-index', dest='rffl_index', choices=['corrected', 'released'], default='corrected',
                   help='reward indexing (fix A); released only for the diagnostic comparison')
    p.add_argument('--rffl-round0', dest='rffl_round0', choices=['corrected', 'released'], default='corrected',
                   help='round-0 weights (fix B); released only for the diagnostic comparison')
    p.add_argument('--trim-k', dest='trim_k', type=int, default=None,
                   help='trimmed-mean explicit per-tail trim count (integer, 2 * trim_k < N)')
    p.add_argument('--krum-f', dest='krum_f', type=int, default=None,
                   help='multi-krum fixed server Byzantine budget f (uses N - f - 2 neighbors)')
    p.add_argument('--krum-m', dest='krum_m', type=int, default=None,
                   help='multi-krum number of averaged updates m (default: N - f)')
    p.add_argument('--uniform-weights', dest='uniform_weights', action='store_true',
                   help='use exact uniform 1/N aggregation weights instead of n_i/sum(n) (fedavg-local only)')
    p.add_argument('--attack',
                   choices=['none', 'lf-target', 'sign-flip', 'model-replacement', 'mr-subclip', 'anti-agg-blend',
                            'min-max', 'clean-dropout'],
                   default='none')
    p.add_argument('--sf-lambda', dest='sf_lambda', type=float, default=None, help='sign-flip scale (default 1)')
    p.add_argument('--mr-boost', dest='mr_boost', type=float, default=None,
                   help='model-replacement boost gamma (default N)')
    p.add_argument('--adapt-lam', dest='adapt_lam', type=float, default=None,
                   help='target adaptive-clip multiplier lambda for mr-subclip / anti-agg-blend (default: adaptive_clip or 1.5)')
    p.add_argument('--blend-alpha', dest='blend_alpha', type=float, default=None,
                   help='blend weight alpha in [0, 1] on (-u_bar_honest) for anti-agg-blend')
    p.add_argument('--subclip-margin', dest='subclip_margin', type=float, default=0.99,
                   help='norm fraction below C_t for adaptive attacks (default 0.99)')
    p.add_argument('--minmax-dev', dest='minmax_dev', choices=list(MINMAX_DEV_TYPES), default=None,
                   help='perturbation vector for min-max attack (default: unit_vec, authors released-code default)')
    p.add_argument('--minmax-gamma-init', dest='minmax_gamma_init', type=float, default=None,
                   help='initial gamma for min-max Algorithm 1 search (default: 10.0)')
    p.add_argument('--minmax-tol', dest='minmax_tol', type=float, default=None,
                   help='tolerance tau for min-max Algorithm 1 search (default: 1e-5)')
    p.add_argument('--target-class', dest='target_class', default=None,
                   help='multiclass name of the target class (default: approved target of the dataset); also used for '
                        'the target metrics of clean runs')
    p.add_argument('--n-attackers', dest='n_attackers', type=int, default=None, help='number of attackers (default 1)')
    p.add_argument('--switch-frac', dest='switch_frac', type=float, default=None, help='attack start s/T in [0, 1)')
    p.add_argument('--attack-mode', dest='attack_mode', choices=['continuous', 'one-shot'], default=None)
    p.add_argument('--min-client-size', dest='min_client_size', type=int, default=64)
    p.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    p.add_argument('--impl', choices=['vmap', 'loop'], default='vmap')
    p.add_argument('--vmap-chunk', dest='vmap_chunk', type=int, default=None)
    p.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
    p.add_argument('--datasets-root', dest='datasets_root', default=str(HERE.parent / 'datasets'))
    p.add_argument('--out', default=str(HERE / 'IOT_results'))
    p.add_argument('--tag', default=None)
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    if a.partition == 'dirichlet' and (a.alpha_dir is None or a.alpha_dir <= 0):
        p.error('--partition dirichlet needs --alpha-dir > 0')
    if a.partition != 'dirichlet' and a.alpha_dir is not None:
        p.error('--alpha-dir only with --partition dirichlet')
    if a.partition == 'src-ip' and (a.ip_min_rows < a.batch_size or a.ip_min_classes < 1):
        p.error('--ip-min-rows must be >= --batch-size and --ip-min-classes >= 1')
    if a.batch_size > a.min_client_size:
        p.error('--batch-size must not exceed --min-client-size (minibatches are drawn without replacement)')
    if a.algorithm in CLIPPING_LOCAL:
        has_static = hasattr(a, 'clip')
        has_adapt = a.adaptive_clip is not None
        if a.E is None or a.E < 1 or (has_static == has_adapt):
            p.error('{} needs --E >= 1 and exactly one of --clip or --adaptive-clip'.format(a.algorithm))
        if has_adapt:
            if a.adaptive_clip <= 0:
                p.error('--adaptive-clip must be > 0')
            a.clip = None
        elif a.clip is None and a.seed != 0:
            p.error('--clip none is only for the seed-0 tuning run (decision 2026-12-03)')
    elif a.algorithm == 'fltrust-local':
        if a.E is None or a.E < 1:
            p.error('fltrust-local needs --E >= 1')
        if hasattr(a, 'clip') or a.adaptive_clip is not None:
            p.error('--clip and --adaptive-clip do not apply to fltrust-local (FLTrust normalises to ||Delta_0||)')
        a.clip = None
        if a.root_batch is None:
            a.root_batch = 'drop-last'
    elif a.algorithm in ROBUST_LOCAL:
        if a.E is None or a.E < 1:
            p.error('{} needs --E >= 1'.format(a.algorithm))
        if hasattr(a, 'clip') or a.adaptive_clip is not None:
            p.error('--clip and --adaptive-clip do not apply to {}'.format(a.algorithm))
        a.clip = None
    else:
        if a.E is not None or hasattr(a, 'clip') or a.adaptive_clip is not None:
            p.error('--E, --clip and --adaptive-clip apply to local protocols only')
        a.clip = None
    if a.algorithm == 'trimmed-mean':
        if a.trim_k is None or a.trim_k < 0 or 2 * a.trim_k >= a.N:
            p.error('trimmed-mean needs --trim-k >= 0 with 2 * trim_k < N')
    elif a.trim_k is not None:
        p.error('--trim-k applies to trimmed-mean only')
    if a.algorithm == 'multi-krum':
        if a.krum_f is None or a.krum_f < 0 or (a.N - a.krum_f - 2) < 1:
            p.error('multi-krum needs --krum-f >= 0 with N - f - 2 >= 1')
        if a.krum_m is None:
            a.krum_m = a.N - a.krum_f
        if not (1 <= a.krum_m <= a.N):
            p.error('multi-krum needs 1 <= --krum-m <= N')
    elif a.krum_f is not None or a.krum_m is not None:
        p.error('--krum-f and --krum-m apply to multi-krum only')
    if a.algorithm != 'fltrust-local' and a.root_batch is not None:
        p.error('--root-batch applies to fltrust-local only')
    if a.algorithm in RFFL_ALGS:
        if a.alpha_rep is None:
            a.alpha_rep = 0.95
        if not 0 <= a.alpha_rep <= 1:
            p.error('--alpha-rep must be in [0, 1]')
        if a.weight_cap is not None and a.weight_cap <= 0:
            p.error('--weight-cap must be > 0')
        if a.algorithm == 'rffl-agg' and (a.rffl_index != 'corrected' or a.rffl_round0 != 'corrected'):
            p.error('--rffl-index and --rffl-round0 apply to rffl only')
    elif (a.alpha_rep is not None or a.rffl_index != 'corrected' or a.rffl_round0 != 'corrected'
          or a.weight_cap is not None):
        p.error('--alpha-rep, --rffl-index, --rffl-round0 and --weight-cap apply to rffl/rffl-agg only')
    if a.uniform_weights and a.algorithm != 'fedavg-local':
        p.error('--uniform-weights applies to fedavg-local only')
    if a.target_class is None:
        a.target_class = DEFAULT_TARGET.get(a.dataset)
    if a.sf_lambda is not None and a.attack != 'sign-flip':
        p.error('--sf-lambda applies to --attack sign-flip only')
    if a.mr_boost is not None and a.attack != 'model-replacement':
        p.error('--mr-boost applies to --attack model-replacement only')
    if a.attack in ADAPTIVE_ATTACKS:
        if a.algorithm not in LOCAL:
            p.error('--attack {} applies to local protocols only'.format(a.attack))
        if a.adapt_lam is None:
            a.adapt_lam = float(a.adaptive_clip) if a.adaptive_clip is not None else 1.5
        if a.adapt_lam <= 0:
            p.error('--adapt-lam must be > 0')
        if not (0.0 < a.subclip_margin < 1.0):
            p.error('--subclip-margin must be in (0, 1)')
        if a.attack == 'anti-agg-blend':
            if a.blend_alpha is None or not (0.0 <= a.blend_alpha <= 1.0):
                p.error('--attack anti-agg-blend needs --blend-alpha in [0, 1]')
        elif a.blend_alpha is not None:
            p.error('--blend-alpha applies to --attack anti-agg-blend only')
    else:
        if a.adapt_lam is not None or a.blend_alpha is not None or a.subclip_margin != 0.99:
            p.error('--adapt-lam, --blend-alpha and --subclip-margin apply to adaptive attacks only')
    if a.attack == MINMAX_ATTACK:
        if a.algorithm not in LOCAL:
            p.error('--attack min-max applies to local protocols only')
        if a.minmax_dev is None:
            a.minmax_dev = MINMAX_DEFAULT_DEV
        if a.minmax_gamma_init is None:
            a.minmax_gamma_init = MINMAX_GAMMA_INIT
        if a.minmax_tol is None:
            a.minmax_tol = MINMAX_TOL
        if a.minmax_gamma_init <= 0 or a.minmax_tol <= 0:
            p.error('--minmax-gamma-init and --minmax-tol must be > 0')
    else:
        if a.minmax_dev is not None or a.minmax_gamma_init is not None or a.minmax_tol is not None:
            p.error('--minmax-dev, --minmax-gamma-init and --minmax-tol apply to --attack min-max only')
    if a.attack == 'sign-flip':
        a.sf_lambda = 1.0 if a.sf_lambda is None else a.sf_lambda
        if a.sf_lambda <= 0:
            p.error('--sf-lambda must be > 0')
    if a.attack == 'model-replacement':
        a.mr_boost = float(a.N) if a.mr_boost is None else a.mr_boost
        if a.mr_boost <= 0:
            p.error('--mr-boost must be > 0')
    if a.attack == 'none':
        if a.n_attackers is not None or a.switch_frac is not None or a.attack_mode is not None:
            p.error('--n-attackers, --switch-frac and --attack-mode need --attack')
    else:
        if a.target_class is None:      # the attacker rule (and model replacement's flip) needs the target class
            p.error('--attack {} needs --target-class (no default for {})'.format(a.attack, a.dataset))
        if a.switch_frac is None or not 0 <= a.switch_frac < 1 or a.attack_mode is None:
            p.error('--attack {} needs --switch-frac in [0, 1) and --attack-mode'.format(a.attack))
        if a.n_attackers is None:
            a.n_attackers = 1
        if not 1 <= a.n_attackers < a.N:
            p.error('--n-attackers must be in [1, N)')
        if a.attack == CLEAN_DROPOUT_ATTACK:
            if a.algorithm not in {'rffl', 'rffl-agg', 'fedavg-local', 'trimmed-mean'}:
                p.error('--attack clean-dropout applies to rffl, rffl-agg, fedavg-local, and trimmed-mean only')
            if a.algorithm == 'trimmed-mean' and 2 * a.trim_k >= (a.N - a.n_attackers):
                p.error('clean-dropout with trimmed-mean requires 2 * trim_k < N - n_attackers')
    if a.tag is not None and (not a.tag or '/' in a.tag or a.tag.startswith('.')):
        p.error('--tag must be a non-empty folder-name suffix without "/"')
    return a


def run_dir(a, task):
    if a.partition == 'iid':
        part = 'iid'
    elif a.partition == 'src-ip':
        part = 'srcip'
        if (a.ip_min_rows, a.ip_min_classes) != (500, 2):
            part += '_mr{}_mc{}'.format(a.ip_min_rows, a.ip_min_classes)
    else:
        part = 'dir{:g}'.format(a.alpha_dir)
    if a.algorithm == 'fltrust-local':
        hyper = 'lr{:g}_b{}_E{}_T{}_root{}'.format(a.lr, a.batch_size, a.E, a.rounds, a.root_size)
        if a.root_mode != 'balanced':
            hyper += '_rm-{}'.format(a.root_mode)
        if a.root_batch != 'drop-last':
            hyper += '_rb-{}'.format(a.root_batch)
    elif a.algorithm in ROBUST_LOCAL:
        hyper = 'lr{:g}_b{}_E{}_T{}'.format(a.lr, a.batch_size, a.E, a.rounds)
        if a.algorithm == 'trimmed-mean':
            hyper += '_tk{}'.format(a.trim_k)
        elif a.algorithm == 'multi-krum':
            hyper += '_f{}_m{}'.format(a.krum_f, a.krum_m)
    elif a.algorithm in LOCAL:
        clip_tag = 'clip-med{:g}'.format(a.adaptive_clip) if a.adaptive_clip is not None else \
            'clip{}'.format('none' if a.clip is None else '{:g}'.format(a.clip))
        hyper = 'lr{:g}_b{}_E{}_T{}_{}'.format(a.lr, a.batch_size, a.E, a.rounds, clip_tag)
        if a.algorithm == 'fedavg-local' and a.uniform_weights:
            hyper += '_unif'
    else:
        hyper = 'lr{:g}_b{}_T{}'.format(a.lr, a.batch_size, a.rounds)
    if a.algorithm == 'fltrust':
        hyper += '_root{}'.format(a.root_size)
        if a.root_mode != 'balanced':
            hyper += '_rm-{}'.format(a.root_mode)
    if a.algorithm in RFFL_ALGS:
        hyper += '_arep{:g}'.format(a.alpha_rep)
        if a.weight_cap is not None:
            hyper += '_wcap{:g}'.format(a.weight_cap)
        if a.algorithm == 'rffl' and (a.rffl_index, a.rffl_round0) != ('corrected', 'corrected'):
            hyper += '_idx-{}_r0-{}'.format(a.rffl_index, a.rffl_round0)
    if a.class_weights != 'none':
        hyper += '_cw-inv'
    hyper += ('_' + a.tag if a.tag else '')
    if a.attack == 'none':
        threat = 'none'
    else:
        if a.attack == 'sign-flip':
            kind = 'sf-l{:g}'.format(a.sf_lambda)
        elif a.attack == 'model-replacement':
            kind = 'mr-{}_g{:g}'.format(a.target_class, a.mr_boost)
        elif a.attack == 'mr-subclip':
            kind = 'mrsub-{}_l{:g}'.format(a.target_class, a.adapt_lam)
        elif a.attack == 'anti-agg-blend':
            kind = 'aab-a{:g}_l{:g}'.format(a.blend_alpha, a.adapt_lam)
        elif a.attack == MINMAX_ATTACK:
            kind = 'minmax-{}'.format(a.minmax_dev)
        elif a.attack == CLEAN_DROPOUT_ATTACK:
            kind = 'clean-dropout'
        else:
            kind = 'lf-{}'.format(a.target_class)
        threat = '{}_k{}_s{:g}_{}'.format(kind, a.n_attackers, a.switch_frac,
                                          'cont' if a.attack_mode == 'continuous' else 'oneshot')
    return Path(a.out) / a.dataset / a.version / task / a.algorithm / threat / 'N{}_{}'.format(a.N, part) / hyper / \
        'seed{}'.format(a.seed)


def predict(model, X, batch=65536):
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch]).argmax(1) for i in range(0, len(X), batch)]).cpu().numpy()


def main(argv=None):
    a = parse(argv)
    t_start = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    data = data_fl.load(a.dataset, a.version, a.task, a.datasets_root)
    out = run_dir(a, data.task)
    if out.exists():
        if not a.overwrite:
            raise SystemExit('{} exists; pass --overwrite to replace it'.format(out))
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # root carve-out (same for every algorithm), then the client partition of the remaining pool
    root_pos, pool_pos = carve_root(data.y['train'], data.n_classes, a.seed, size=a.root_size, mode=a.root_mode)
    pool_counts = np.bincount(data.y['train'][pool_pos], minlength=data.n_classes)
    class_weight_np, class_weight_t = None, None
    if a.class_weights == 'inverse':
        if (pool_counts == 0).any():
            raise SystemExit('cannot compute inverse class weights: empty class in client pool')
        class_weight_np = len(pool_pos) / (data.n_classes * pool_counts.astype(np.float64))
        class_weight_t = torch.tensor(class_weight_np, dtype=torch.float32, device=device)
    unseen_ip_test, unseen_ip_info = None, None
    if a.partition == 'src-ip':
        ips_train = load_source_ips(a.dataset, a.version, a.datasets_root, split='train')
        ips_test = load_source_ips(a.dataset, a.version, a.datasets_root, split='test')
        parts_local, pinfo, kept_ips = source_ip(ips_train[pool_pos], data.y_mc['train'][pool_pos],
                                                 min_rows=a.ip_min_rows, min_classes=a.ip_min_classes)
        if len(parts_local) != a.N:
            raise SystemExit('src-ip retained {} clients (min_rows={}, min_classes={}), expected --N {}'.format(
                len(parts_local), a.ip_min_rows, a.ip_min_classes, a.N))
        unseen_ip_test = ~np.isin(ips_test, list(kept_ips))
        test_unseen_ips = set(ips_test[unseen_ip_test].tolist())
        assert test_unseen_ips.isdisjoint(kept_ips)
        unseen_ip_info = {
            'rows': int(unseen_ip_test.sum()), 'of': int(len(unseen_ip_test)),
            'n_unseen_ips': len(test_unseen_ips), 'ip_overlap_with_train_clients': 0,
            'class_counts': np.bincount(data.y['test'][unseen_ip_test], minlength=data.n_classes).tolist(),
        }
    else:
        parts_local, pinfo = make_partition(a.partition, data.y_mc['train'][pool_pos], a.N, a.seed, a.alpha_dir,
                                            a.min_client_size)
    client_idx = [pool_pos[p] for p in parts_local]            # indices into the train split
    n_i = torch.tensor([len(c) for c in client_idx], dtype=torch.float32, device=device)

    X = {s: torch.from_numpy(data.X[s]).to(device) for s in data.X}
    y = {s: torch.from_numpy(data.y[s]).to(device) for s in data.y}
    model = make_mlp(X['train'].shape[1], data.n_classes, torch_generator(a.seed)).to(device)
    params = list(model.parameters())
    rng_mb = stream(a.seed, 'minibatch')
    rng_root = stream(a.seed, 'root_mb')
    root_t = torch.from_numpy(root_pos).to(device)
    root_B = len(root_pos) if a.root_batch == 'full' else min(a.batch_size, len(root_pos))
    if a.algorithm in LOCAL:
        if a.impl == 'vmap':
            trainer = VmapLocalTrainer(model, class_weight=class_weight_t)
        else:
            def trainer(start, Xt, yt, orders, B, lr, decay, epoch0):
                return loop_local_train(lambda: copy.deepcopy(model), start, Xt, yt, orders, B, lr, decay, epoch0,
                                        class_weight=class_weight_t)
        sc_root = None
        if a.algorithm == 'fltrust-local':
            n_keep = (len(root_pos) // root_B) * root_B if a.root_batch == 'drop-last' else len(root_pos)
            sc_root = root_pos[:n_keep]
        selfcheck = local_selfcheck(model, trainer, X['train'], y['train'], client_idx, a.batch_size, a.lr, a.lr_decay,
                                    root_idx=sc_root, root_B=root_B if sc_root is not None else None,
                                    class_weight=class_weight_t)
    else:
        grads = VmapClientGrads(model, a.vmap_chunk, class_weight=class_weight_t) if a.impl == 'vmap' else \
            (lambda Xt, yt, mb: loop_client_grads(model, params, Xt, yt, mb, class_weight=class_weight_t))
        mb0 = draw_minibatches(stream(a.seed, 'minibatch', 999), client_idx, a.batch_size).to(device)  # own sub-stream
        selfcheck = fedsgd_selfcheck(model, grads, X['train'], y['train'], mb0,
                                     root_t if a.algorithm == 'fltrust' else None, class_weight=class_weight_t)

    # target class (approved 2026-12-04) and, with --attack, the attackers (approved rule) and the flipped labels
    target_mc = None
    if a.target_class is not None:
        if a.target_class not in data.mc_class_names:
            raise SystemExit('target class {!r} not in {}'.format(a.target_class, data.mc_class_names))
        target_mc = data.mc_class_names.index(a.target_class)
    target_task = None if target_mc is None else (target_mc if data.task == 'multiclass' else 1)
    mal_ids, attack_info, y_attack, window, factor = [], None, None, (0, 0), None
    if a.attack != 'none':
        # same attacker rule and stream for every attack, so a (N, partition, seed) cell has the same attacker in
        # Tier 1 and Tier 2 (paired across attacks)
        counts = [int((data.y_mc['train'][c] == target_mc).sum()) for c in client_idx]
        sel = select_attackers(counts, a.n_attackers, a.seed)
        mal_ids = sel['attackers']
        window = attack_window(a.rounds, a.switch_frac, a.attack_mode, a.algorithm in LOCAL)
        flipped = np.zeros(0, dtype=np.int64)
        if a.attack in POISONED_LABELS:
            y_attack, flipped = poisoned_labels(y['train'], np.concatenate([client_idx[i] for i in mal_ids]),
                                                data.y_mc['train'], target_mc, data.normal_idx)
        factor = update_factor(a.attack, a.sf_lambda, a.mr_boost)
        K = metric_window(a.rounds, a.algorithm in LOCAL)
        attack_info = dict(sel, attack=a.attack, target_class=a.target_class, target_mc_index=target_mc,
                           sf_lambda=a.sf_lambda, mr_boost=a.mr_boost, update_factor=factor,
                           adapt_lam=a.adapt_lam, blend_alpha=a.blend_alpha,
                           subclip_margin=(a.subclip_margin if a.attack in ADAPTIVE_ATTACKS else None),
                           minmax_dev=a.minmax_dev, minmax_gamma_init=a.minmax_gamma_init,
                           minmax_tol=a.minmax_tol,
                           metric_window=K, window_eval_round=window_eval_round(window[0], K, a.eval_every, a.rounds),
                           relabel_to=data.class_names[data.normal_idx], switch_frac=a.switch_frac, mode=a.attack_mode,
                           start=window[0], end=window[1], n_attack_rounds=window[1] - window[0],
                           one_shot_window_rule='1 round (local) / ceil(T/60) rounds (FedSGD)',
                           flipped_rows=int(len(flipped)) if a.attack in POISONED_LABELS else None,
                           attacker_class_histograms={int(i): np.bincount(data.y_mc['train'][client_idx[i]],
                                                                           minlength=len(data.mc_class_names)).tolist()
                                                      for i in mal_ids})
    honest_ids = [c for c in range(a.N) if c not in mal_ids]
    rffl_info = None
    if a.algorithm in RFFL_ALGS:
        released = (a.algorithm == 'rffl') and ((a.rffl_index, a.rffl_round0) != ('corrected', 'corrected'))
        # released modes keep RFFL's adversaries-first list (to reproduce its indexing); corrected mode uses client-id
        # order, which is equivalent and keeps an attacked run identical to the clean one before the attack starts
        order = (mal_ids + honest_ids) if released else list(range(a.N))   # gradient-list position -> client id
        loop_ids = honest_ids + mal_ids                  # reward-loop index -> client id (honest first, as released)
        pos_of = {c: k for k, c in enumerate(order)}
        mal_positions = [pos_of[c] for c in mal_ids]
        Nh, Na = len(honest_ids), len(mal_ids)
        sizes_hf = [float(len(client_idx[c])) for c in loop_ids]
        r0 = [float(len(client_idx[c])) for c in order] if a.rffl_round0 == 'corrected' else sizes_hf
        round0_w = torch.tensor(r0, dtype=torch.float32, device=device)
        round0_w = round0_w / round0_w.sum()
        rffl_info = {'mode': 'full_corrected' if a.algorithm == 'rffl' else 'aggregation_only',
                     'alpha_rep': a.alpha_rep, 'threshold_coef': a.rffl_threshold, 'removal_start': REMOVAL_START,
                     'removal_start_ratio': REMOVAL_START / a.rounds, 'reward_index': a.rffl_index,
                     'round0_weights': a.rffl_round0, 'gradient_order_client_ids': order,
                     'reward_loop_client_ids': loop_ids, 'honest': honest_ids, 'malicious': mal_ids,
                     'weight_cap': a.weight_cap, 'weight_cap_K': a.N if a.weight_cap is not None else None,
                     'adaptive_clip': a.adaptive_clip,
                     'sparsify': ('layer-wise top-q (mask_grad_update_by_order, mode=layer)'
                                  if a.algorithm == 'rffl' else 'none (shared global model)')}
    hists = class_histograms(parts_local, data.y_mc['train'][pool_pos], len(data.mc_class_names))
    with open(out / 'clients.csv', 'w') as f:
        f.write('client,malicious,n_rows,' + ','.join('mc_' + n for n in data.mc_class_names) + '\n')
        for i, h in enumerate(hists):
            f.write('{},{},{},{}\n'.format(i, int(i in mal_ids), len(client_idx[i]), ','.join(map(str, h))))
    pinfo['class_histograms'] = hists.tolist()
    root_counts = np.bincount(data.y['train'][root_pos], minlength=data.n_classes)
    settings = dict(vars(a), task=data.task, run_dir=str(out), class_names=data.class_names,
                    data={'dataset': data.dataset, 'version': data.version, 'folder': data.folder,
                          'data_hash': data.data_hash, 'gate_passed': data.gate['passed']},
                    unseen_test={'rows': int(data.unseen_test.sum()), 'of': int(len(data.unseen_test)),
                                 'class_counts': np.bincount(data.y['test'][data.unseen_test],
                                                             minlength=data.n_classes).tolist()},
                    unseen_ip_test=unseen_ip_info,
                    partition=pinfo, root={'size': int(len(root_pos)), 'mode': a.root_mode,
                                           'class_counts': root_counts.tolist(),
                                           'class_proportions': (root_counts / root_counts.sum()).tolist(),
                                           'carved_on': 'training label'},
                    client_pool_rows=int(len(pool_pos)),
                    client_pool_class_counts=pool_counts.tolist(),
                    client_pool_class_proportions=(pool_counts / pool_counts.sum()).tolist(),
                    class_weight_values=class_weight_np.tolist() if class_weight_np is not None else None,
                    streams=STREAMS, n_params=int(sum(p.numel() for p in params)),
                    selfcheck=selfcheck, provenance=provenance.collect(HERE, a.seed, device),
                    rffl=rffl_info,
                    robust_agg=({'rule': a.algorithm,
                                 **({'trim_k': a.trim_k, 'kept_per_coord': a.N - 2 * a.trim_k}
                                    if a.algorithm == 'trimmed-mean' else {}),
                                 **({'f': a.krum_f, 'm': a.krum_m, 'n_neighbors': a.N - a.krum_f - 2}
                                    if a.algorithm == 'multi-krum' else {})}
                                if a.algorithm in ROBUST_LOCAL else None),
                    attack_info=attack_info, target_class=a.target_class, target_mc_index=target_mc,
                    headline='final round; secondary = best round on validation balanced accuracy (never test)')
    write_json(out / 'settings.json', settings)

    metric_names = list(evaluate(np.zeros(1, int), np.zeros(1, int), data.class_names, data.normal_idx,
                                 target_task, None if target_task is None else np.zeros(1, bool)).keys())
    per_client = (['cos', 'trust'] if a.algorithm in ('fltrust', 'fltrust-local', 'rffl', 'rffl-agg') else []) + \
        (['cos_cf'] if a.algorithm in RFFL_ALGS and mal_ids else []) + ['weight', 'included', 'norm'] + \
        (['kept_coord_frac'] if a.algorithm == 'trimmed-mean' else []) + \
        (['clipped'] if a.algorithm in CLIPPING_LOCAL else []) + (['capped'] if a.weight_cap is not None else []) + \
        (['q', 'q_applied'] if a.algorithm == 'rffl' else []) + ['phase']
    log = RunLogger(out, a.N, per_client,
                    ['update_norm', 'n_included', 'n_clipped', 'all_zero_trust', 'root_norm', 'malicious_weight_share',
                     'wall_s'], metric_names)

    def_file = def_writer = None
    if a.weight_cap is not None or a.adaptive_clip is not None:
        def_file = open(out / 'defense.csv', 'w', newline='')
        def_writer = csv.writer(def_file)
        def_writer.writerow(['round', 'clip_threshold', 'median_active_norm', 'n_honest_clipped',
                             'n_malicious_clipped', 'n_capped', 'cap_infeasible', 'effective_cap'])
    ft_diag_file = ft_diag_writer = None
    if a.algorithm in FLTRUST_ALGS and (a.root_mode != 'balanced' or a.class_weights != 'none' or a.root_size != 100
                                        or a.algorithm == 'fltrust-local'):
        ft_diag_file = open(out / 'fltrust_diag.csv', 'w', newline='')
        ft_diag_writer = csv.writer(ft_diag_file)
        ft_diag_writer.writerow(['round', 'mean_cos', 'median_cos', 'frac_neg_cos', 'frac_zero_trust',
                                 'all_zero_trust', 'root_norm', 'honest_mean_cos', 'honest_median_cos',
                                 'honest_frac_neg_cos', 'honest_frac_zero_trust'])

    part_file = part_writer = None
    if a.algorithm == 'rffl':
        part_file = open(out / 'test_participants.csv', 'w', newline='')
        part_writer = csv.writer(part_file)
        part_writer.writerow(['round', 'split', 'client'] + metric_names)
    splits = (('val', 'val', None), ('test', 'test', None), ('test_unseen', 'test', data.unseen_test))
    if unseen_ip_test is not None and bool(unseen_ip_test.any()):
        splits = splits + (('test_unseen_ip', 'test', unseen_ip_test),)

    def evaluate_all(t):
        """Global model (FedAvg, FLTrust) or every honest RFFL participant's model (mean / min / max logged)."""
        models = [(c, Wc[c]) for c in honest_ids] if a.algorithm == 'rffl' else [(None, w)]
        per = {name: [] for name, _, _ in splits}
        for cid, wv in models:
            with torch.no_grad():
                vector_to_parameters(wv, params)
            preds = {src: predict(model, X[src]) for src in ('val', 'test')}
            for name, src, mask in splits:
                pred, ys = preds[src], data.y[src]
                tmask = None if target_mc is None else (data.y_mc[src] == target_mc)
                if mask is not None:
                    pred, ys, tmask = pred[mask], ys[mask], (None if tmask is None else tmask[mask])
                m = evaluate(pred, ys, data.class_names, data.normal_idx, target_task, tmask)
                per[name].append(m)
                if part_writer is not None:
                    part_writer.writerow([t, name, cid] + [m[k] for k in metric_names])
        res = {}
        for name, _, _ in splits:
            if len(per[name]) == 1:
                res[name] = per[name][0]
            else:
                stack = {k: np.array([m[k] for m in per[name]], dtype=float) for k in metric_names}
                res[name] = {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else float('nan')
                             for k, v in stack.items()}
                for agg, fn in (('min', np.nanmin), ('max', np.nanmax)):
                    extra = {k: float(fn(v)) if not np.all(np.isnan(v)) else float('nan') for k, v in stack.items()}
                    log.log_test(t, name + '_' + agg, extra)
                    res[name + '_' + agg] = extra
            log.log_test(t, name, res[name])
        log.flush()
        if part_file is not None:
            part_file.flush()
        if def_file is not None:
            def_file.flush()
        if ft_diag_file is not None:
            ft_diag_file.flush()
        return res

    best = None
    zeros = np.zeros(a.N)
    all_zero_rounds = 0
    att_trace = {'weight': [], 'included': [], 'q_applied': [], 'trust': [], 'cos': [], 'cos_cf': [],
                 'kept_coord_frac': []}
    minmax_gammas = []
    hon_cos_trace = []
    clip_trace, clip_thresholds = [], []
    cap_trace, n_capped_trace, cap_infeasible_trace = [], [], []
    w = parameters_to_vector(params).detach()
    Wc = w.unsqueeze(0).repeat(a.N, 1) if a.algorithm == 'rffl' else None   # RFFL: one model per client (client id)
    state = RFFLState(a.N, device) if a.algorithm in RFFL_ALGS else None
    layer_sizes = [p.numel() for p in params]
    removal_rounds = {}
    dropout_rounds = {}
    res = res_round = diverged = None
    for t in range(a.rounds):
        w_prev, Wc_prev = w, Wc     # the last finite model(s); every update below rebinds w / Wc to a new tensor
        n_clipped = float('nan')
        attacking = a.attack != 'none' and is_attack_round(t, window)
        y_round = labels_for_round(t, window, y['train'], y_attack)   # only the attackers' target rows differ
        phase = np.zeros(a.N)
        if attacking:
            phase[mal_ids] = 1
        clip_t, med_active_norm, cap_diag = a.clip, float('nan'), None
        if a.algorithm == 'rffl':   # own model per participant; reputation-weighted aggregate; sparsified reward
            orders = epoch_orders(rng_mb, client_idx, a.E)
            W = trainer(Wc, X['train'], y_round, orders, a.batch_size, a.lr, a.lr_decay, t * a.E)
            raw_honest = W - Wc
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                for p_ex in exclude_rffl_clients(state, mal_positions):
                    dropout_rounds[int(order[p_ex])] = t
                if t == 0:
                    round0_w = round0_w.clone()
                    round0_w[mal_positions] = 0.0
                    if float(round0_w.sum().item()) > 0.0:
                        round0_w = round0_w / round0_w.sum()
            active_cids = [order[p] for p in state.R_set]
            if attacking and a.attack == MINMAX_ATTACK:
                raw_sent, mm_diag = minmax_attack(raw_honest, mal_ids, active_cids,
                                                  dev_type=a.minmax_dev, gamma_init=a.minmax_gamma_init,
                                                  tol=a.minmax_tol)
                minmax_gammas.append(mm_diag['gamma'])
            elif attacking and a.attack in ADAPTIVE_ATTACKS:
                raw_sent, _ = apply_adaptive_attack(raw_honest, mal_ids, active_cids, a.attack,
                                                    a.adapt_lam, a.blend_alpha, a.subclip_margin)
            elif attacking and factor is not None:
                raw_sent = manipulate_updates(raw_honest, mal_ids, factor)
            else:
                raw_sent = raw_honest
            if a.adaptive_clip is not None:
                clip_t, med_active_norm = adaptive_clip_threshold(raw_sent, active_cids, a.adaptive_clip)
            delta, pre_norms, clipped = clip_updates(raw_honest, clip_t)
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                clipped = clipped.clone()
                clipped[mal_ids] = False
            sent = delta
            if attacking and (factor is not None or a.attack in ADAPTIVE_ATTACKS or a.attack == MINMAX_ATTACK):
                # Tier 2 / Block 7b / Block 8: the server receives the manipulated update (clipped like every update); the
                # attacker's own model advances by its own clipped update, as an honest participant's would
                sent, pre_norms, clipped = clip_updates(raw_sent, clip_t)
            Wc = Wc + delta                                            # w_i = backup + clipped Delta_i (released)
            sent_ord = sent[order]
            g, d = rffl_round(sent_ord, state, t, a.alpha_rep, a.rffl_threshold, round0_w, weight_cap=a.weight_cap)
            cap_diag = d['cap']
            cos_cf = counterfactual_cos(sent_ord, d['weights'], mal_positions) if mal_ids else None
            q_applied = torch.zeros(a.N, device=device)
            for k, cid in enumerate(loop_ids):
                # corrected: the participant's own position; released: position k of the adversaries-first list
                pos = pos_of[cid] if a.rffl_index == 'corrected' else reward_position(k, Nh, Na, corrected=False)
                q_applied[cid] = d['q'][pos]
                Wc[cid] = Wc[cid] + mask_layerwise_topq(g, layer_sizes, d['q'][pos])
            for p_ in d['removed']:
                removal_rounds[int(order[p_])] = t
            back = [pos_of[c] for c in range(a.N)]                   # client id -> position
            active = set(d['active'])
            diag = {'weight': d['weights'][back], 'norm': pre_norms,
                    'included': torch.tensor([pos_of[c] in active for c in range(a.N)]),
                    'cos': d['phis'][back], 'ts': d['rs'][back], 'q': d['q'][back], 'q_applied': q_applied}
            if cos_cf is not None:
                diag['cos_cf'] = cos_cf[back]
            if cap_diag is not None:
                diag['capped'] = cap_diag['capped_mask'][back]
            n_clipped = int(clipped.sum())
        elif a.algorithm == 'rffl-agg':   # aggregation-only ablation: shared global model, no top-q reward sparsification
            orders = epoch_orders(rng_mb, client_idx, a.E)
            start = w.unsqueeze(0).repeat(a.N, 1)
            W = trainer(start, X['train'], y_round, orders, a.batch_size, a.lr, a.lr_decay, t * a.E)
            raw_honest = W - start
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                for p_ex in exclude_rffl_clients(state, mal_positions):
                    dropout_rounds[int(order[p_ex])] = t
                if t == 0:
                    round0_w = round0_w.clone()
                    round0_w[mal_positions] = 0.0
                    if float(round0_w.sum().item()) > 0.0:
                        round0_w = round0_w / round0_w.sum()
            active_cids = [order[p] for p in state.R_set]
            if attacking and a.attack == MINMAX_ATTACK:
                raw, mm_diag = minmax_attack(raw_honest, mal_ids, active_cids,
                                             dev_type=a.minmax_dev, gamma_init=a.minmax_gamma_init,
                                             tol=a.minmax_tol)
                minmax_gammas.append(mm_diag['gamma'])
            elif attacking and a.attack in ADAPTIVE_ATTACKS:
                raw, _ = apply_adaptive_attack(raw_honest, mal_ids, active_cids, a.attack,
                                               a.adapt_lam, a.blend_alpha, a.subclip_margin)
            elif attacking and factor is not None:
                raw = manipulate_updates(raw_honest, mal_ids, factor)
            else:
                raw = raw_honest
            if a.adaptive_clip is not None:
                clip_t, med_active_norm = adaptive_clip_threshold(raw, active_cids, a.adaptive_clip)
            sent, pre_norms, clipped = clip_updates(raw, clip_t)
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                clipped = clipped.clone()
                clipped[mal_ids] = False
            sent_ord = sent[order]
            g, d = rffl_round(sent_ord, state, t, a.alpha_rep, a.rffl_threshold, round0_w, weight_cap=a.weight_cap)
            cap_diag = d['cap']
            cos_cf = counterfactual_cos(sent_ord, d['weights'], mal_positions) if mal_ids else None
            w = w + g
            for p_ in d['removed']:
                removal_rounds[int(order[p_])] = t
            back = [pos_of[c] for c in range(a.N)]
            active = set(d['active'])
            diag = {'weight': d['weights'][back], 'norm': pre_norms,
                    'included': torch.tensor([pos_of[c] in active for c in range(a.N)]),
                    'cos': d['phis'][back], 'ts': d['rs'][back]}
            if cos_cf is not None:
                diag['cos_cf'] = cos_cf[back]
            if cap_diag is not None:
                diag['capped'] = cap_diag['capped_mask'][back]
            n_clipped = int(clipped.sum())
        elif a.algorithm == 'fltrust-local':   # broadcast w, E local epochs on clients & root D_0, FLTrust aggregate
            orders = epoch_orders(rng_mb, client_idx, a.E)
            start = w.unsqueeze(0).repeat(a.N, 1)
            W = trainer(start, X['train'], y_round, orders, a.batch_size, a.lr, a.lr_decay, t * a.E)
            raw_honest = W - start
            if attacking and a.attack == MINMAX_ATTACK:
                raw, mm_diag = minmax_attack(raw_honest, mal_ids, list(range(a.N)),
                                             dev_type=a.minmax_dev, gamma_init=a.minmax_gamma_init,
                                             tol=a.minmax_tol)
                minmax_gammas.append(mm_diag['gamma'])
            elif attacking and a.attack in ADAPTIVE_ATTACKS:
                raw, _ = apply_adaptive_attack(raw_honest, mal_ids, list(range(a.N)), a.attack,
                                               a.adapt_lam, a.blend_alpha, a.subclip_margin)
            elif attacking:
                raw = manipulate_updates(raw_honest, mal_ids, factor)
            else:
                raw = raw_honest
            r_orders = [root_epoch_orders(rng_root, root_pos, a.E, root_B, a.root_batch)]
            r_start = w.unsqueeze(0)
            W0 = trainer(r_start, X['train'], y['train'], r_orders, root_B, a.lr, a.lr_decay, t * a.E)
            g0 = (W0 - r_start)[0]
            g, diag = fltrust(raw, g0)
            w = w + g
        elif a.algorithm in ROBUST_LOCAL:   # coord-median / trimmed-mean / multi-krum on raw local updates
            orders = epoch_orders(rng_mb, client_idx, a.E)
            start = w.unsqueeze(0).repeat(a.N, 1)
            W = trainer(start, X['train'], y_round, orders, a.batch_size, a.lr, a.lr_decay, t * a.E)
            raw_honest = W - start
            if attacking and a.attack == MINMAX_ATTACK:
                raw, mm_diag = minmax_attack(raw_honest, mal_ids, list(range(a.N)),
                                             dev_type=a.minmax_dev, gamma_init=a.minmax_gamma_init,
                                             tol=a.minmax_tol)
                minmax_gammas.append(mm_diag['gamma'])
            elif attacking and a.attack in ADAPTIVE_ATTACKS:
                raw, _ = apply_adaptive_attack(raw_honest, mal_ids, list(range(a.N)), a.attack,
                                               a.adapt_lam, a.blend_alpha, a.subclip_margin)
            elif attacking:
                raw = manipulate_updates(raw_honest, mal_ids, factor)
            else:
                raw = raw_honest
            if a.algorithm == 'coord-median':
                g, diag = coord_median(raw)
            elif a.algorithm == 'trimmed-mean':
                if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                    for cid in mal_ids:
                        dropout_rounds.setdefault(int(cid), t)
                    g, sub_diag = trimmed_mean(raw_honest[honest_ids], a.trim_k)
                    w_full = torch.zeros(a.N, dtype=raw_honest.dtype, device=device)
                    w_full[honest_ids] = sub_diag['weight']
                    inc_full = torch.zeros(a.N, dtype=torch.bool, device=device)
                    inc_full[honest_ids] = sub_diag['included']
                    kcf_full = torch.zeros(a.N, dtype=raw_honest.dtype, device=device)
                    kcf_full[honest_ids] = sub_diag['kept_coord_frac']
                    scf_full = torch.zeros(a.N, dtype=raw_honest.dtype, device=device)
                    scf_full[honest_ids] = sub_diag['slot_coord_frac']
                    diag = {'weight': w_full, 'included': inc_full, 'norm': torch.linalg.vector_norm(raw_honest, dim=1),
                            'kept_coord_frac': kcf_full, 'slot_coord_frac': scf_full}
                else:
                    g, diag = trimmed_mean(raw, a.trim_k)
            else:
                g, diag = multi_krum(raw, a.krum_f, a.krum_m)
            w = w + g
        elif a.algorithm in CLIPPING_LOCAL:   # fedavg-local: broadcast w, E local epochs, clip, weighted mean
            orders = epoch_orders(rng_mb, client_idx, a.E)
            start = w.unsqueeze(0).repeat(a.N, 1)
            W = trainer(start, X['train'], y_round, orders, a.batch_size, a.lr, a.lr_decay, t * a.E)
            raw_honest = W - start
            if attacking and a.attack == MINMAX_ATTACK:
                raw, mm_diag = minmax_attack(raw_honest, mal_ids, list(range(a.N)),
                                             dev_type=a.minmax_dev, gamma_init=a.minmax_gamma_init,
                                             tol=a.minmax_tol)
                minmax_gammas.append(mm_diag['gamma'])
            elif attacking and a.attack in ADAPTIVE_ATTACKS:
                raw, _ = apply_adaptive_attack(raw_honest, mal_ids, list(range(a.N)), a.attack,
                                               a.adapt_lam, a.blend_alpha, a.subclip_margin)
            elif attacking:
                raw = manipulate_updates(raw_honest, mal_ids, factor)
            else:
                raw = raw_honest
            active_cids = honest_ids if (attacking and a.attack == CLEAN_DROPOUT_ATTACK) else list(range(a.N))
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                for cid in mal_ids:
                    dropout_rounds.setdefault(int(cid), t)
            if a.adaptive_clip is not None:
                clip_t, med_active_norm = adaptive_clip_threshold(raw, active_cids, a.adaptive_clip)
            delta, pre_norms, clipped = clip_updates(raw, clip_t)
            if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                clipped = clipped.clone()
                clipped[mal_ids] = False
            if a.uniform_weights:
                w_vec = torch.zeros(a.N, dtype=torch.float32, device=device)
                w_vec[active_cids] = 1.0
            else:
                w_vec = n_i.clone()
                if attacking and a.attack == CLEAN_DROPOUT_ATTACK:
                    w_vec[mal_ids] = 0.0
            g, diag = fedavg(delta, w_vec)
            diag['included'] = w_vec > 0
            diag['norm'] = pre_norms
            n_clipped = int(clipped.sum())
            w = w + g
        else:                      # FedSGD: one minibatch gradient per client at w
            mb = draw_minibatches(rng_mb, client_idx, a.batch_size).to(device)
            U = grads(X['train'], y_round, mb)
            if attacking:
                U = manipulate_updates(U, mal_ids, factor)               # Tier 2; identity for lf-target
            if a.algorithm == 'fltrust':
                g0 = flat_grad(model, params, X['train'][root_t], y['train'][root_t],
                               class_weight=class_weight_t)   # full root set, mean CE
                g, diag = fltrust(U, g0)
            else:
                g, diag = fedavg(U, n_i)
            w = w - a.lr * g
        if a.algorithm != 'rffl':
            with torch.no_grad():
                vector_to_parameters(w, params)
        n_inc = int(diag['included'].sum())
        all_zero = a.algorithm in FLTRUST_ALGS and n_inc == 0
        all_zero_rounds += int(all_zero)
        vecs = {'weight': diag['weight'].cpu().numpy(), 'included': diag['included'].cpu().numpy(),
                'norm': diag['norm'].detach().cpu().numpy(), 'phase': phase}
        if a.algorithm == 'trimmed-mean' and 'kept_coord_frac' in diag:
            vecs['kept_coord_frac'] = diag['kept_coord_frac'].detach().cpu().numpy()
        if a.algorithm in CLIPPING_LOCAL:
            clipped_np = clipped.cpu().numpy()
            vecs['clipped'] = clipped_np
            clip_trace.append(clipped_np.astype(int).tolist())
            clip_thresholds.append(clip_t)
        if a.algorithm in ('fltrust', 'fltrust-local', 'rffl', 'rffl-agg'):
            vecs.update(cos=diag['cos'].detach().cpu().numpy(), trust=diag['ts'].detach().cpu().numpy())
            if a.algorithm in FLTRUST_ALGS and honest_ids:
                hon_cos_trace.append(vecs['cos'][honest_ids].tolist())
        if a.algorithm in RFFL_ALGS:
            if a.algorithm == 'rffl':
                vecs.update(q=diag['q'].cpu().numpy(), q_applied=diag['q_applied'].cpu().numpy())
            if 'cos_cf' in diag:
                vecs['cos_cf'] = diag['cos_cf'].detach().cpu().numpy()
            if 'capped' in diag:
                capped_np = diag['capped'].cpu().numpy()
                vecs['capped'] = capped_np
                cap_trace.append(capped_np.astype(int).tolist())
                n_capped_trace.append(int(cap_diag['n_capped']))
                cap_infeasible_trace.append(int(cap_diag['infeasible']))
        if def_writer is not None:
            n_hon_clip = int(clipped_np[honest_ids].sum()) if (a.algorithm in LOCAL and honest_ids) else ''
            n_mal_clip = int(clipped_np[mal_ids].sum()) if (a.algorithm in LOCAL and mal_ids) else 0
            def_writer.writerow([
                t, '' if clip_t is None else repr(float(clip_t)),
                '' if np.isnan(med_active_norm) else repr(float(med_active_norm)),
                n_hon_clip, n_mal_clip,
                '' if cap_diag is None else int(cap_diag['n_capped']),
                '' if cap_diag is None else int(cap_diag['infeasible']),
                '' if (cap_diag is None or np.isnan(cap_diag['effective_cap'])) else repr(float(cap_diag['effective_cap'])),
            ])
        if ft_diag_writer is not None:
            c_all = vecs['cos']
            t_all = vecs['trust']
            c_hon = c_all[honest_ids] if honest_ids else c_all
            t_hon = t_all[honest_ids] if honest_ids else t_all
            ft_diag_writer.writerow([
                t, repr(float(np.mean(c_all))), repr(float(np.median(c_all))),
                repr(float(np.mean(c_all < 0))), repr(float(np.mean(t_all <= 0))),
                int(all_zero), repr(float(diag['server_norm'])),
                repr(float(np.mean(c_hon))), repr(float(np.median(c_hon))),
                repr(float(np.mean(c_hon < 0))), repr(float(np.mean(t_hon <= 0))),
            ])
        log.log_round(t, vecs, {'update_norm': float(torch.linalg.vector_norm(g)), 'n_included': n_inc,
                                'n_clipped': n_clipped,
                                'all_zero_trust': int(all_zero) if a.algorithm in FLTRUST_ALGS else float('nan'),
                                'root_norm': float(diag['server_norm']) if a.algorithm in FLTRUST_ALGS else float('nan'),
                                'malicious_weight_share': float(vecs['weight'][mal_ids].sum()) if mal_ids else 0.0,
                                'wall_s': time.time() - t_start})
        if mal_ids:
            att_trace['weight'].append(vecs['weight'][mal_ids].tolist())
            att_trace['included'].append(np.asarray(vecs['included'])[mal_ids].astype(int).tolist())
            if 'trust' in vecs:
                att_trace['trust'].append(vecs['trust'][mal_ids].tolist())
            if 'q_applied' in vecs:
                att_trace['q_applied'].append(vecs['q_applied'][mal_ids].tolist())
            if 'cos' in vecs:
                att_trace['cos'].append(vecs['cos'][mal_ids].tolist())
            if 'cos_cf' in vecs:
                att_trace['cos_cf'].append(vecs['cos_cf'][mal_ids].tolist())
            if 'kept_coord_frac' in vecs:
                att_trace['kept_coord_frac'].append(vecs['kept_coord_frac'][mal_ids].tolist())
        if not torch.isfinite(g).all():
            # Divergence is an outcome, not a failure (decided 2026-12-06: undefended FedSGD under sign-flip with a
            # large-data attacker). Training stops; the final metrics are those of the last scheduled evaluation (all
            # of a finite model), or of the last finite model if none was evaluated yet; the run counts as collapsed.
            diverged = {'round': t, 'rounds_completed': t, 'collapsed': True,
                        'rule': 'non-finite aggregate update; final = last evaluation of a finite model; collapsed'}
            if res is None:
                w, Wc = w_prev, Wc_prev
                if a.algorithm != 'rffl':
                    with torch.no_grad():
                        vector_to_parameters(w, params)
                res, res_round = evaluate_all(t), t
                best = dict(res, round=t)
            diverged['final_from_round'] = res_round
            break
        if (t + 1) % a.eval_every == 0 or t + 1 == a.rounds:
            res, res_round = evaluate_all(t + 1), t + 1
            if best is None or res['val']['balanced_accuracy'] > best['val']['balanced_accuracy']:
                best = dict(res, round=t + 1)
    log.close()
    if part_file is not None:
        part_file.close()
    if def_file is not None:
        def_file.close()
    if ft_diag_file is not None:
        ft_diag_file.close()
    attack_summary = None
    if attack_info is not None:
        s0, s1 = window

        def seg(key, lo, hi):
            v = np.array(att_trace[key][lo:hi], dtype=float)
            if v.size == 0:
                return None
            return [float(np.nanmean(v[:, j])) if not np.all(np.isnan(v[:, j])) else float('nan')
                    for j in range(v.shape[1])]
        attack_summary = {
            'attackers': mal_ids, 'target_class': a.target_class, 'start': s0, 'end': s1,
            'attacker_target_share': attack_info['attacker_target_share'], 'n_eligible': attack_info['n_eligible'],
            'fallback': attack_info['fallback'],
            'mean_weight': {'before': seg('weight', 0, s0), 'during': seg('weight', s0, s1),
                            'after': seg('weight', s1, a.rounds)},
            'mean_included': {'before': seg('included', 0, s0), 'during': seg('included', s0, s1),
                              'after': seg('included', s1, a.rounds)},
            'mean_trust': ({'before': seg('trust', 0, s0), 'during': seg('trust', s0, s1),
                            'after': seg('trust', s1, a.rounds)} if att_trace['trust'] else None),
            'mean_cos': ({'before': seg('cos', 0, s0), 'during': seg('cos', s0, s1),
                          'after': seg('cos', s1, a.rounds)} if att_trace['cos'] else None),
            'mean_cos_cf': ({'before': seg('cos_cf', 0, s0), 'during': seg('cos_cf', s0, s1),
                             'after': seg('cos_cf', s1, a.rounds)} if att_trace['cos_cf'] else None),
            'mean_kept_coord_frac': ({'before': seg('kept_coord_frac', 0, s0), 'during': seg('kept_coord_frac', s0, s1),
                                      'after': seg('kept_coord_frac', s1, a.rounds)}
                                     if att_trace['kept_coord_frac'] else None),
            'minmax_gamma': ({'mean': float(np.mean(minmax_gammas)), 'median': float(np.median(minmax_gammas)),
                              'min': float(np.min(minmax_gammas)), 'max': float(np.max(minmax_gammas))}
                             if minmax_gammas else None),
            'mean_q_received': ({'before': seg('q_applied', 0, s0), 'during': seg('q_applied', s0, s1),
                                 'after': seg('q_applied', s1, a.rounds)} if att_trace['q_applied'] else None),
            'rffl_removal_round': ({int(i): removal_rounds.get(int(i)) for i in mal_ids}
                                   if a.algorithm in RFFL_ALGS else None)}
        # Tier 2 metrics from the attacked run alone (clean counterfactuals and damage: iot_fl.attack_metrics)
        wts = np.array(att_trace['weight'], dtype=float)
        K = attack_info['metric_window']
        attack_summary.update(
            metric_window=K, window_eval_round=attack_info['window_eval_round'],
            time_to_exclusion={int(c): time_to_exclusion(wts[:, j], s0, a.N, removal_rounds.get(int(c)))
                               for j, c in enumerate(mal_ids)},
            time_to_exclusion_smoothed={int(c): time_to_exclusion(wts[:, j], s0, a.N, removal_rounds.get(int(c)), K)
                                        for j, c in enumerate(mal_ids)},
            weight_retained={int(c): weight_retained(wts[:, j], s0, K) for j, c in enumerate(mal_ids)})
    clipping_summary = None
    if a.algorithm in CLIPPING_LOCAL:
        clip_arr = np.array(clip_trace, dtype=float)
        ct_vals = np.array([c for c in clip_thresholds if c is not None and not np.isnan(c)], dtype=float)
        s0, s1 = window if attack_info is not None else (0, 0)
        clipping_summary = {
            'mode': 'adaptive_median' if a.adaptive_clip is not None else ('static' if a.clip is not None else 'none'),
            'lambda': a.adaptive_clip, 'static_gamma': a.clip,
            'per_client_clip_rate': clip_arr.mean(0).tolist() if clip_arr.size else [0.0] * a.N,
            'honest_clip_rate': float(clip_arr[:, honest_ids].mean()) if (clip_arr.size and honest_ids) else float('nan'),
            'malicious_clip_rate': float(clip_arr[:, mal_ids].mean()) if (clip_arr.size and mal_ids) else None,
            'honest_clip_rate_during_attack': (float(clip_arr[s0:s1, honest_ids].mean())
                                               if (attack_info is not None and clip_arr[s0:s1].size and honest_ids) else None),
            'malicious_clip_rate_during_attack': (float(clip_arr[s0:s1, mal_ids].mean())
                                                  if (attack_info is not None and clip_arr[s0:s1].size and mal_ids) else None),
            'mean_clip_threshold': float(ct_vals.mean()) if ct_vals.size else None,
            'median_clip_threshold': float(np.median(ct_vals)) if ct_vals.size else None,
        }
    honest_cos_summary = None
    if a.algorithm in FLTRUST_ALGS and hon_cos_trace:
        hc = np.array(hon_cos_trace, dtype=float)
        q25, med, q75 = np.nanpercentile(hc, [25, 50, 75])
        honest_cos_summary = {
            'mean': float(np.nanmean(hc)), 'median': float(med), 'q25': float(q25), 'q75': float(q75),
            'frac_negative': float(np.nanmean(hc < 0)),
            'zero_trust_rate': float(np.nanmean(hc <= 0)),
            'per_honest_client_mean': {int(c): float(np.nanmean(hc[:, j])) for j, c in enumerate(honest_ids)},
        }
    wcap_summary = None
    if a.weight_cap is not None:
        cap_arr = np.array(cap_trace, dtype=float)
        wcap_summary = {
            'cap_c': a.weight_cap, 'cap_K': a.N, 'nominal_cap': a.weight_cap / a.N,
            'n_infeasible_rounds': int(sum(cap_infeasible_trace)),
            'mean_n_capped': float(np.mean(n_capped_trace)) if n_capped_trace else 0.0,
            'per_client_cap_rate': cap_arr.mean(0).tolist() if cap_arr.size else [0.0] * a.N,
            'honest_cap_rate': float(cap_arr[:, honest_ids].mean()) if (cap_arr.size and honest_ids) else float('nan'),
            'malicious_cap_rate': float(cap_arr[:, mal_ids].mean()) if (cap_arr.size and mal_ids) else None,
        }
    write_json(out / 'summary.json', {'final': dict(res, round=res_round), 'best_on_validation': best,
                                      'attack': attack_summary, 'diverged': diverged,
                                      'clipping': clipping_summary, 'weight_cap': wcap_summary,
                                      'honest_cos': honest_cos_summary,
                                      'rffl_removal_rounds': removal_rounds if a.algorithm in RFFL_ALGS else None,
                                      'clean_dropout_rounds': dropout_rounds if a.attack == CLEAN_DROPOUT_ATTACK else None,
                                      'all_zero_trust_rounds': all_zero_rounds if a.algorithm in FLTRUST_ALGS else None,
                                      'selection_metric': 'val balanced_accuracy', 'wall_s': time.time() - t_start})
    if diverged is not None:
        print('DIVERGED: non-finite update in round {}; final metrics from round {}'.format(t, res_round))
    print('{} | final test bal_acc {:.4f} macro_f1 {:.4f} | unseen bal_acc {:.4f} | {:.1f}s'.format(
        out, res['test']['balanced_accuracy'], res['test']['macro_f1'], res['test_unseen']['balanced_accuracy'],
        time.time() - t_start))
    return out


if __name__ == '__main__':
    main()
