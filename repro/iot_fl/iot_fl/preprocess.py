"""Preprocessing pipeline, the same for every dataset spec.

Steps (row counts at each step go into manifest.json):
 1. load the raw file; verify SHA-256 and row count
 2. exact dedupe over all raw columns (keep first)
 3. drop columns by role, and canonicalise row-wise without fitting anything:
    placeholders -> one value, numeric parsing, indicators, impute-0 + missing indicator.
    No further dedupe (decision 2026-12-02, revised): feature-identical rows are kept, including those with different
    labels, because they are genuine class overlap. They are reported as diagnostics instead:
    conflict rate + implied accuracy ceiling (conflict_diagnostics) and train/test overlap (overlap_diagnostics).
 4. stratified split: test 20%, then validation 10% of train (split_seed fixed, default 0)
 5-7. fit on train (= client pool + root + validation; never test): one-hot vocabularies, constant-column removal,
    signed log1p + standardisation of non-binary columns; then transform every split.

Partitioning and the root carve-out happen per seed in the FL runner (root.py), not here.
"""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MISSING_LEVEL = '__missing__'


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check_coverage(spec, columns):
    """Every raw column must have exactly one role."""
    roles = {}
    for reason, cols in spec.drop.items():
        for c in cols:
            roles.setdefault(c, []).append('drop:' + reason)
    for role in ('numeric', 'numeric_parse', 'indicator', 'categorical', 'numeric_missing'):
        for c in getattr(spec, role):
            roles.setdefault(c, []).append(role)
    for c in (spec.label_col, spec.binary_col):
        roles.setdefault(c, []).append('label')
    multi = {c: r for c, r in roles.items() if len(r) > 1}
    cols = list(columns)
    unassigned = [c for c in cols if c not in roles]
    missing = [c for c in roles if c not in cols]
    present_absent_ok = [c for c in spec.absent_ok if c in cols]
    problems = []
    if multi:
        problems.append('columns with several roles: {}'.format(multi))
    if unassigned:
        problems.append('columns without a role: {}'.format(unassigned))
    if missing:
        problems.append('spec columns not in the file: {}'.format(missing))
    if present_absent_ok:
        problems.append('columns expected to be absent but present (they must be dropped): {}'.format(present_absent_ok))
    if problems:
        raise ValueError('{}: header does not match the spec; '.format(spec.name) + '; '.join(problems))


def load_raw(spec, datasets_root, verify_sha=True):
    path = Path(datasets_root) / spec.path
    if verify_sha:
        got = sha256_file(path)
        if got != spec.sha256:
            raise ValueError('{}: SHA-256 mismatch: {} != {}'.format(path, got, spec.sha256))
    df = pd.read_csv(path, **spec.read_kwargs)
    if len(df) != spec.expected_raw_rows:
        raise ValueError('{}: {} rows, expected {}'.format(path, len(df), spec.expected_raw_rows))
    return df


def _parse_number(v, placeholders):
    if v in placeholders:
        return 0.0
    if v.lower().startswith('0x'):
        return float(int(v, 16))
    return float(v)


def canonicalize(spec, df):
    """Step 3: drop columns, canonicalise row-wise. Returns (F, y_mc, y_bin); F keeps df's index (raw row numbers)."""
    check_coverage(spec, df.columns)
    ph = set(spec.placeholders)
    out = {}
    for c in df.columns:
        s = df[c]
        if c in spec.numeric:
            if not pd.api.types.is_numeric_dtype(s):
                bad = s[pd.to_numeric(s, errors='coerce').isna()].astype(str).unique()[:10]
                raise ValueError('{}: numeric column {} is not numeric; examples {}'.format(spec.name, c, list(bad)))
            out[c] = s.astype('float64')
        elif c in spec.numeric_parse:
            if pd.api.types.is_numeric_dtype(s):
                out[c] = s.astype('float64').fillna(0.0)
            else:
                vals = {}
                for v in s.astype(str).unique():
                    try:
                        vals[v] = _parse_number(v, ph)
                    except ValueError:
                        raise ValueError('{}: cannot parse {}={!r} as a number'.format(spec.name, c, v)) from None
                out[c] = s.astype(str).map(vals).astype('float64')
        elif c in spec.indicator:
            out[c] = (~(s.isna() | s.astype(str).isin(ph))).astype('float64')
        elif c in spec.categorical:
            out[c] = s.map(lambda v: None if pd.isna(v) or str(v) in ph else str(v)).astype(object)
        elif c in spec.numeric_missing:
            if not pd.api.types.is_numeric_dtype(s):
                raise ValueError('{}: numeric_missing column {} is not numeric'.format(spec.name, c))
            out[c] = s.astype('float64').fillna(0.0)
            out[c + '__missing'] = s.isna().astype('float64')
    F = pd.DataFrame(out, index=df.index)
    y_mc = df[spec.label_col].astype(str).to_numpy()
    y_bin = df[spec.binary_col].to_numpy().astype(np.int64)
    derived = (y_mc != spec.normal_label).astype(np.int64)
    if not np.array_equal(derived, y_bin):
        raise ValueError('{}: binary label differs from (type != {}) in {} rows'.format(
            spec.name, spec.normal_label, int((derived != y_bin).sum())))
    return F, y_mc, y_bin


def feature_group_ids(F):
    """One id per distinct canonical feature vector (NaN/None count as equal)."""
    return F.groupby(list(F.columns), dropna=False, sort=False).ngroup().to_numpy()


def conflict_diagnostics(gid, y):
    """Conflict rate and implied accuracy ceiling for labels y over feature-vector ids gid.

    conflict_rate: share of rows whose feature vector also occurs with a different label.
    ceiling: the best accuracy any classifier using only these features can reach on these rows; each distinct vector
    is predicted as its most frequent label (empirically observed upper bound under the leakage-controlled feature
    representation).
    """
    d = pd.DataFrame({'g': gid, 'y': y})
    nlab = d.groupby('g')['y'].nunique()
    conflict = d['g'].map(nlab).to_numpy() > 1
    top = d.groupby(['g', 'y']).size().groupby(level=0).max()
    return {
        'rows': int(len(d)), 'distinct_vectors': int(d['g'].nunique()),
        'conflict_vectors': int((nlab > 1).sum()),
        'conflict_rate': float(conflict.mean()),
        'ceiling_accuracy': float(top.sum() / len(d)),
        'conflict_rate_by_class': {k: float(v) for k, v in pd.Series(conflict).groupby(d['y']).mean().items()},
    }


def overlap_diagnostics(gid, y, train_pos, test_pos):
    """Share of test rows whose feature vector also occurs in train (and with which labels)."""
    g_tr = pd.DataFrame({'g': gid[train_pos], 'y': y[train_pos]})
    in_train = np.isin(gid[test_pos], g_tr['g'].to_numpy())
    pairs = set(zip(g_tr['g'].tolist(), g_tr['y'].tolist()))
    same = np.array([(g, l) in pairs for g, l in zip(gid[test_pos].tolist(), y[test_pos].tolist())])
    return {'test_rows': int(len(test_pos)),
            'test_vector_in_train': float(in_train.mean()),
            'test_vector_in_train_with_same_label': float(same.mean()),
            'test_vector_in_train_only_with_other_labels': float((in_train & ~same).mean())}


def split_indices(y_mc, split_seed=0, test_size=0.2, val_size=0.1):
    """Positions into y_mc: stratified test split, then a stratified validation split of the remaining train."""
    pos = np.arange(len(y_mc))
    trval, test = train_test_split(pos, test_size=test_size, stratify=y_mc, random_state=split_seed)
    train, val = train_test_split(trval, test_size=val_size, stratify=y_mc[trval], random_state=split_seed)
    return np.sort(train), np.sort(val), np.sort(test)


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _raw_columns(spec, F, vocab):
    """(name, source, values) for every candidate column before constant removal."""
    cols = []
    for c in F.columns:
        if c in spec.categorical:
            s = F[c]
            for v in vocab[c]:
                vals = (s.isna() if v == MISSING_LEVEL else (s == v)).to_numpy(dtype='float64')
                cols.append(('{}={}'.format(c, v), c, vals))
        else:
            src = c[:-len('__missing')] if c.endswith('__missing') and c[:-len('__missing')] in spec.numeric_missing else c
            cols.append((c, src, F[c].to_numpy(dtype='float64')))
    return cols


def fit_transform_params(spec, F_fit):
    """Fit on the training rows only (client pool + root + validation)."""
    vocab = {}
    for c in spec.categorical:
        levels = sorted(F_fit[c].dropna().unique().tolist())
        if spec.categorical_missing_level:
            levels.append(MISSING_LEVEL)
        vocab[c] = levels
    columns, dropped_constant = [], []
    for name, src, vals in _raw_columns(spec, F_fit, vocab):
        if np.all(vals == vals[0]):
            dropped_constant.append(name)
            continue
        binary = bool(np.isin(np.unique(vals), [0.0, 1.0]).all())
        entry = {'name': name, 'source': src, 'binary': binary}
        if not binary:
            z = _signed_log1p(vals)
            entry.update(log=True, mean=float(z.mean()), std=float(z.std()))
        columns.append(entry)
    return {'vocab': vocab, 'columns': columns, 'dropped_constant': dropped_constant}


def transform(spec, params, F):
    raw = {name: vals for name, _, vals in _raw_columns(spec, F, params['vocab'])}
    X = np.empty((len(F), len(params['columns'])), dtype=np.float64)
    for j, col in enumerate(params['columns']):
        v = raw[col['name']]
        if not col['binary']:
            v = (_signed_log1p(v) - col['mean']) / col['std']
        X[:, j] = v
    if not np.isfinite(X).all():
        raise ValueError('non-finite values after transform')
    return X


def feature_groups(params):
    groups = {}
    for j, col in enumerate(params['columns']):
        groups.setdefault(col['source'], []).append(j)
    return groups


def class_counts(y):
    return {k: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}


def _git_state(repo):
    try:
        head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(repo), 'status', '--porcelain'], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {'commit': head, 'dirty': dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {'commit': None, 'dirty': None}


DATA_FILES = [f'{a}_{s}.npy' for a in ('X', 'y_mc', 'y_bin', 'idx') for s in ('train', 'val', 'test')] + \
    ['feature_names.json', 'class_names.json']


def environment():
    """Python, platform and package versions (provenance; added 2026-12-03, after v1 was produced)."""
    import sklearn
    import torch
    return {'python': sys.version.split()[0], 'platform': platform.platform(), 'machine': platform.machine(),
            'numpy': np.__version__, 'pandas': pd.__version__, 'scikit-learn': sklearn.__version__,
            'torch': torch.__version__}


def data_hash(out_dir):
    h = hashlib.sha256()
    for name in sorted(DATA_FILES):
        h.update(name.encode())
        h.update(Path(out_dir, name).read_bytes())
    return h.hexdigest()


def run(spec, datasets_root, out_dir, split_seed=0, verify_sha=True, log=print):
    out_dir = Path(out_dir)
    m = {'dataset': spec.name, 'raw_file': spec.path, 'raw_sha256': spec.sha256, 'split_seed': split_seed,
         'code': _git_state(Path(__file__).resolve().parents[1]), 'environment': environment(), 'steps': {}}

    df = load_raw(spec, datasets_root, verify_sha=verify_sha)
    m['steps']['1_raw'] = {'rows': len(df), 'columns': df.shape[1], 'class_counts': class_counts(df[spec.label_col])}
    log('{}: raw {} x {}'.format(spec.name, *df.shape))

    dup = df.duplicated(keep='first')
    if int(dup.sum()) != spec.expected_exact_dupes:
        raise ValueError('{}: {} exact duplicates, expected {}'.format(spec.name, int(dup.sum()),
                                                                      spec.expected_exact_dupes))
    df = df[~dup]
    m['steps']['2_exact_dedupe'] = {'removed': int(dup.sum()), 'rows': len(df),
                                    'class_counts': class_counts(df[spec.label_col])}
    log('{}: exact dedupe -{} -> {}'.format(spec.name, int(dup.sum()), len(df)))

    F, y_mc, y_bin = canonicalize(spec, df)
    m['steps']['3a_drop_canonicalise'] = {
        'dropped_columns': {r: list(c) for r, c in spec.drop.items()},
        'absent_as_expected': list(spec.absent_ok),
        'canonical_columns': list(F.columns)}
    gid = feature_group_ids(F)
    diag = {'multiclass': conflict_diagnostics(gid, y_mc), 'binary': conflict_diagnostics(gid, y_bin)}
    m['diagnostics'] = {'conflict_all_rows': diag}
    log('{}: {} rows, {} distinct feature vectors; conflict rate mc {:.4f} / bin {:.4f}; ceiling mc {:.4f} / bin {:.4f}'.format(
        spec.name, len(F), diag['multiclass']['distinct_vectors'], diag['multiclass']['conflict_rate'],
        diag['binary']['conflict_rate'], diag['multiclass']['ceiling_accuracy'], diag['binary']['ceiling_accuracy']))

    tr, va, te = split_indices(y_mc, split_seed=split_seed)
    fit = np.sort(np.concatenate([tr, va]))
    params = fit_transform_params(spec, F.iloc[fit])
    X = transform(spec, params, F)
    names = [c['name'] for c in params['columns']]

    # guard: no dropped column survives into the features
    dropped = {c for cols in spec.drop.values() for c in cols} | set(spec.absent_ok)
    leaked = sorted({c['source'] for c in params['columns']} & dropped)
    if leaked:
        raise AssertionError('dropped columns in the final features: {}'.format(leaked))
    # overlap of the final model inputs (can exceed the canonical overlap: train-constant columns are dropped)
    xt = pd.DataFrame(X[fit].astype(np.float32)).drop_duplicates()
    xte = pd.DataFrame(X[te].astype(np.float32))
    test_rows_equal_train = float(xte.merge(xt, how='inner').shape[0] / len(te))

    classes = sorted(set(y_mc.tolist()))
    cidx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([cidx[c] for c in y_mc], dtype=np.int64)
    raw_rows = F.index.to_numpy().astype(np.int64)

    out_dir.mkdir(parents=True, exist_ok=False)
    for sname, pos in (('train', tr), ('val', va), ('test', te)):
        np.save(out_dir / f'X_{sname}.npy', X[pos].astype(np.float32))
        np.save(out_dir / f'y_mc_{sname}.npy', y_int[pos])
        np.save(out_dir / f'y_bin_{sname}.npy', y_bin[pos])
        np.save(out_dir / f'idx_{sname}.npy', raw_rows[pos])
    (out_dir / 'feature_names.json').write_text(json.dumps(names, indent=1))
    (out_dir / 'class_names.json').write_text(json.dumps(classes, indent=1))
    (out_dir / 'feature_groups.json').write_text(json.dumps(feature_groups(params), indent=1))
    (out_dir / 'transform_params.json').write_text(json.dumps(params, indent=1))

    m['diagnostics']['conflict_test_rows'] = {'multiclass': conflict_diagnostics(gid[te], y_mc[te]),
                                              'binary': conflict_diagnostics(gid[te], y_bin[te])}
    m['diagnostics']['overlap_test_vs_train_val'] = {'multiclass': overlap_diagnostics(gid, y_mc, fit, te),
                                                     'binary': overlap_diagnostics(gid, y_bin, fit, te)}
    m['steps']['4_split'] = {s: {'rows': int(len(p)), 'class_counts': class_counts(y_mc[p])}
                             for s, p in (('train', tr), ('val', va), ('test', te))}
    m['steps']['4_split']['note'] = ('train = client pool + root (root carved per seed in the FL runner); '
                                     'transforms fitted on train + val')
    m['steps']['5_7_transform'] = {'n_features': len(names), 'dropped_constant_on_train': params['dropped_constant'],
                                   'binary_features': sum(c['binary'] for c in params['columns']),
                                   'test_X_row_in_train_val_fraction': test_rows_equal_train}
    m['classes'] = classes
    m['data_hash'] = data_hash(out_dir)
    (out_dir / 'manifest.json').write_text(json.dumps(m, indent=1))
    log('{}: {} features; train/val/test = {}/{}/{}; data hash {}'.format(
        spec.name, len(names), len(tr), len(va), len(te), m['data_hash'][:12]))
    return m
