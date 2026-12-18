"""Client partitions of the client pool.

- iid: a random permutation split into N shards whose sizes differ by at most 1.
- dirichlet: for each class, client shares ~ Dir(alpha_dir * 1_N); the class's rows (in random order) are cut at the
  cumulative shares. A draw in which any client has fewer than `min_size` rows is redrawn with the next sub-seed
  (stream 'partition', sub-seed = attempt); the number of redraws is returned and recorded.
- src-ip (secondary naturalistic partition): uses source IP strictly as assignment metadata (never a
  model feature) to map each qualifying IP to one anonymous client ID 0..K-1. Applies the predeclared minimum
  threshold (default: >= 500 records and >= 2 represented classes per client), omitting smaller IP groups rather than
  merging them, and records retained vs. omitted counts and client-ID / label NMI.

Allocation always uses the multiclass label, also when the task is binary.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from .rng import stream
from .specs import SPECS

IP_COL_BY_DATASET = {
    'ton-iot': 'src_ip',
    'edge-ml': 'ip.src_host',
    'edge-dnn': 'ip.src_host',
}

FORBIDDEN_IP_FEATURES = {'src_ip', 'dst_ip', 'ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4'}


def class_histograms(parts, labels, n_classes):
    return np.stack([np.bincount(labels[p], minlength=n_classes) for p in parts])


def assert_ips_excluded_from_features(processed_dir):
    """Verify no IP column leaked into the frozen processed feature set."""
    p = Path(processed_dir)
    fnames = json.loads((p / 'feature_names.json').read_text())
    leaked = [f for f in fnames if f in FORBIDDEN_IP_FEATURES or any(f.startswith(c + '=') for c in FORBIDDEN_IP_FEATURES)]
    if leaked:
        raise AssertionError('IP feature(s) found in processed feature_names.json: {}'.format(leaked))
    return fnames


def load_source_ips(dataset, version='v1', datasets_root=None, split='train', ip_col=None):
    """Load per-row source IP metadata for `split` aligned 1-to-1 with X_<split>.npy.

    Reads ONLY the IP metadata column from the raw CSV using `idx_<split>.npy`, and asserts that no IP column
    appears in `feature_names.json` (IPs are strictly excluded from model features).
    """
    root = Path(datasets_root) if datasets_root else Path(__file__).resolve().parents[2] / 'datasets'
    proc = root / 'processed' / dataset / version
    assert_ips_excluded_from_features(proc)
    if dataset not in SPECS:
        raise ValueError('unknown dataset {!r}'.format(dataset))
    col = ip_col or IP_COL_BY_DATASET.get(dataset)
    if col is None:
        raise ValueError('no source-IP metadata column configured for {!r}'.format(dataset))
    raw_path = root / SPECS[dataset].path
    idx = np.load(proc / f'idx_{split}.npy')
    raw_col = pd.read_csv(raw_path, usecols=[col], low_memory=False)[col].astype(str).to_numpy()
    ips = raw_col[idx]
    X_len = len(np.load(proc / f'y_mc_{split}.npy'))
    if len(ips) != X_len:
        raise AssertionError('source IP length {} != {} length {}'.format(len(ips), split, X_len))
    return ips


def ip_disjoint_splits(ips, train_frac=0.6, val_frac=0.2, seed=0):
    """Split unique IPs into strictly disjoint train / val / test client splits (zero IP overlap across splits).

    Returns (train_idx, val_idx, test_idx, info) where indices address `ips`.
    """
    ips = np.asarray(ips, dtype=str)
    uniq = np.array(sorted(set(ips.tolist())), dtype=str)
    if len(uniq) < 3:
        raise ValueError('need at least 3 distinct IPs for disjoint train/val/test split, got {}'.format(len(uniq)))
    rng = stream(seed, 'partition', 777)
    perm = uniq[rng.permutation(len(uniq))]
    n_tr = max(1, int(round(len(perm) * train_frac)))
    n_va = max(1, int(round(len(perm) * val_frac)))
    if n_tr + n_va >= len(perm):
        n_tr = max(1, len(perm) - 2)
        n_va = 1
    tr_ips = set(perm[:n_tr].tolist())
    va_ips = set(perm[n_tr:n_tr + n_va].tolist())
    te_ips = set(perm[n_tr + n_va:].tolist())
    assert tr_ips.isdisjoint(va_ips) and tr_ips.isdisjoint(te_ips) and va_ips.isdisjoint(te_ips)
    tr_idx = np.flatnonzero(np.isin(ips, list(tr_ips)))
    va_idx = np.flatnonzero(np.isin(ips, list(va_ips)))
    te_idx = np.flatnonzero(np.isin(ips, list(te_ips)))
    assert len(tr_idx) + len(va_idx) + len(te_idx) == len(ips)
    return tr_idx, va_idx, te_idx, {
        'n_ips_train': len(tr_ips), 'n_ips_val': len(va_ips), 'n_ips_test': len(te_ips),
        'n_rows_train': int(len(tr_idx)), 'n_rows_val': int(len(va_idx)), 'n_rows_test': int(len(te_idx)),
        'overlap_train_val': 0, 'overlap_train_test': 0, 'overlap_val_test': 0,
    }


def source_ip(ips, labels, min_rows=500, min_classes=2):
    """Partition records by source IP metadata into anonymous clients 0..K-1.

    Safeguards:
    - Every record of a given IP belongs to at most one client (exact disjoint IP assignment).
    - Keeps only IPs with >= `min_rows` records AND >= `min_classes` distinct labels; smaller/single-class IPs are
      omitted (never merged).
    - Client IDs are anonymous integers 0..K-1 ordered deterministically by (-n_rows, sha256(ip)).
    - Returns (parts, info, kept_ips) where `kept_ips` is the set of retained raw IP strings (metadata only, for
      overlap checks; never saved into model inputs).
    """
    ips = np.asarray(ips, dtype=str)
    labels = np.asarray(labels, dtype=np.int64)
    if len(ips) != len(labels):
        raise ValueError('ips length {} != labels length {}'.format(len(ips), len(labels)))
    by_ip = {}
    for pos, ip in enumerate(ips.tolist()):
        by_ip.setdefault(ip, []).append(pos)
    kept_entries = []
    omitted_entries = []
    for ip, idxs in by_ip.items():
        arr = np.asarray(idxs, dtype=np.int64)
        n_cls = int(len(np.unique(labels[arr])))
        if len(arr) >= min_rows and n_cls >= min_classes:
            kept_entries.append((ip, arr, n_cls))
        else:
            omitted_entries.append((ip, arr, n_cls))
    if not kept_entries:
        raise ValueError('no IP meets threshold min_rows={} and min_classes={}'.format(min_rows, min_classes))
    # Deterministic anonymous ordering: descending size, tie-broken by SHA-256 of IP
    kept_entries.sort(key=lambda e: (-len(e[1]), hashlib.sha256(e[0].encode()).hexdigest()))
    parts = [np.sort(e[1]) for e in kept_entries]
    kept_ips = {e[0] for e in kept_entries}
    omitted_ips = {e[0] for e in omitted_entries}
    assert kept_ips.isdisjoint(omitted_ips)
    # Verify exact disjointness of rows across clients
    all_kept = np.concatenate(parts)
    if len(all_kept) != len(np.unique(all_kept)):
        raise AssertionError('overlapping row indices across source-IP clients')
    # Verify every IP in each client is unique to that client
    seen_ips = set()
    for p in parts:
        c_ips = set(ips[p].tolist())
        if len(c_ips) != 1 or not c_ips.isdisjoint(seen_ips):
            raise AssertionError('source-IP client does not map 1-to-1 to a single disjoint IP')
        seen_ips |= c_ips
    # Compute NMI between anonymous client ID and label on retained records, and across all IPs in pool
    client_ids_ret = np.concatenate([np.full(len(p), cid, dtype=np.int64) for cid, p in enumerate(parts)])
    labels_ret = np.concatenate([labels[p] for p in parts])
    nmi_retained = float(normalized_mutual_info_score(client_ids_ret, labels_ret))
    ip_to_int = {ip: i for i, ip in enumerate(sorted(by_ip))}
    all_ip_ids = np.array([ip_to_int[ip] for ip in ips.tolist()], dtype=np.int64)
    nmi_all_pool = float(normalized_mutual_info_score(all_ip_ids, labels))
    n_omitted_rows = int(sum(len(e[1]) for e in omitted_entries))
    info = {
        'kind': 'src-ip',
        'min_rows': int(min_rows),
        'min_classes': int(min_classes),
        'n_clients': len(parts),
        'n_ips_total': len(by_ip),
        'n_ips_retained': len(kept_entries),
        'n_ips_omitted': len(omitted_entries),
        'n_rows_pool': int(len(labels)),
        'n_rows_retained': int(len(all_kept)),
        'n_rows_omitted': n_omitted_rows,
        'retained_row_fraction': float(len(all_kept) / len(labels)) if len(labels) else 0.0,
        'omitted_policy': 'omit (never merge small or single-class IP groups)',
        'sizes': [int(len(p)) for p in parts],
        'n_classes_per_client': [int(e[2]) for e in kept_entries],
        'anonymous_client_ids': list(range(len(parts))),
        'nmi_retained': nmi_retained,
        'nmi_all_pool': nmi_all_pool,
        'redraws': 0,
        'alpha_dir': None,
        'min_size': int(min_rows),
    }
    return parts, info, kept_ips


def iid(n_pool, N, seed):
    perm = stream(seed, 'partition', 0).permutation(n_pool)
    return [np.sort(s) for s in np.array_split(perm, N)]


def dirichlet_once(labels, N, alpha_dir, rng):
    parts = [[] for _ in range(N)]
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        shares = rng.dirichlet(np.full(N, float(alpha_dir)))
        cuts = (np.cumsum(shares) * len(idx)).astype(np.int64)[:-1]
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].append(chunk)
    return [np.sort(np.concatenate(p)) if p else np.empty(0, dtype=np.int64) for p in parts]


def dirichlet(labels, N, alpha_dir, seed, min_size, max_attempts=10000):
    for attempt in range(max_attempts):
        parts = dirichlet_once(labels, N, alpha_dir, stream(seed, 'partition', attempt))
        if min(len(p) for p in parts) >= min_size:
            return parts, attempt
    raise RuntimeError('no Dirichlet draw with every client >= {} rows in {} attempts (N={}, alpha={})'.format(
        min_size, max_attempts, N, alpha_dir))


def make_partition(kind, labels, N, seed, alpha_dir=None, min_size=64, ips=None, ip_min_rows=500, ip_min_classes=2):
    """Returns (parts, info). parts: per-client sorted index arrays into `labels` (the client pool)."""
    if kind == 'iid':
        parts, redraws = iid(len(labels), N, seed), 0
    elif kind == 'dirichlet':
        if alpha_dir is None or alpha_dir <= 0:
            raise ValueError('dirichlet needs alpha_dir > 0')
        parts, redraws = dirichlet(labels, N, alpha_dir, seed, min_size)
    elif kind == 'src-ip':
        if ips is None:
            raise ValueError('src-ip partition requires source IP metadata array `ips`')
        parts, info, _ = source_ip(ips, labels, min_rows=ip_min_rows, min_classes=ip_min_classes)
        if N is not None and len(parts) != N:
            raise ValueError('src-ip partition retained {} clients (min_rows={}, min_classes={}), expected N={}'.format(
                len(parts), ip_min_rows, ip_min_classes, N))
        return parts, info
    else:
        raise ValueError('unknown partition {}'.format(kind))
    sizes = [len(p) for p in parts]
    if min(sizes) < min_size:
        raise ValueError('a client has {} rows < minimum {}'.format(min(sizes), min_size))
    allp = np.concatenate(parts)
    if len(allp) != len(labels) or len(np.unique(allp)) != len(labels):
        raise AssertionError('partition does not cover the pool exactly once')
    return parts, {'kind': kind, 'alpha_dir': alpha_dir, 'redraws': int(redraws), 'min_size': int(min_size),
                   'sizes': sizes}
