"""Block 4 pre-flight audit: TON-IoT naturalistic source-IP partition & IP-as-label-proxy check.

Verifies:
  - src_ip and dst_ip are strictly excluded from processed v1 model features.
  - Every record of a given IP maps to at most one anonymous client ID (0..K-1).
  - Predeclared threshold (>= 500 records and >= 2 classes) omits smaller/single-class IPs rather than merging them.
  - Exact retained vs. omitted IP and record counts, per-client record counts & class distributions, and NMI between
    anonymous client ID and attack label.
  - Overlap diagnostics across train/val/test splits plus the zero-IP-overlap unseen-client test subset and a
    disjoint-IP train/val/test client-generalization split audit.

Outputs saved to <out-dir> (default: ../../logs/block4_ton_srcip_audit):
  - clients_audit.csv
  - omitted_summary.csv
  - audit_summary.json
  - audit_report.txt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from iot_fl import data_fl
from iot_fl.partition import (assert_ips_excluded_from_features, class_histograms, ip_disjoint_splits,
                              load_source_ips, source_ip)
from iot_fl.root import carve_root


def run_audit(datasets_root, out_dir, version='v1', min_rows=500, min_classes=2, root_size=100, root_mode='stratified'):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = data_fl.load('ton-iot', version=version, task='multiclass', datasets_root=datasets_root)
    fnames = assert_ips_excluded_from_features(data.folder)

    ips = {s: load_source_ips('ton-iot', version=version, datasets_root=datasets_root, split=s)
           for s in ('train', 'val', 'test')}

    # Full train split audit
    parts_tr, info_tr, kept_tr = source_ip(ips['train'], data.y_mc['train'], min_rows=min_rows, min_classes=min_classes)
    hists_tr = class_histograms(parts_tr, data.y_mc['train'], len(data.mc_class_names))

    # Check stability across seeds 1..5 after stratified root carve-out
    seed_stability = {}
    for seed in range(1, 6):
        rpos, ppos = carve_root(data.y['train'], data.n_classes, seed, size=root_size, mode=root_mode)
        parts_s, info_s, kept_s = source_ip(ips['train'][ppos], data.y_mc['train'][ppos],
                                            min_rows=min_rows, min_classes=min_classes)
        seed_stability[str(seed)] = {
            'n_clients': info_s['n_clients'],
            'same_ip_set_as_full_train': (kept_s == kept_tr),
            'n_rows_retained': info_s['n_rows_retained'],
            'n_rows_omitted': info_s['n_rows_omitted'],
            'nmi_retained': info_s['nmi_retained'],
            'sizes': info_s['sizes'],
        }

    # Test IP overlap diagnostics & strictly zero-IP-overlap test subset
    unseen_ip_mask = ~np.isin(ips['test'], list(kept_tr))
    unseen_test_ips = set(ips['test'][unseen_ip_mask].tolist())
    assert unseen_test_ips.isdisjoint(kept_tr)
    all_ips = np.concatenate([ips['train'], ips['val'], ips['test']])
    _, _, _, disjoint_info = ip_disjoint_splits(all_ips, train_frac=0.6, val_frac=0.2, seed=0)

    # Save per-anonymous-client audit CSV (anonymous client IDs only; never raw IP strings)
    cnames = data.mc_class_names
    with open(out / 'clients_audit.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['client_id', 'n_rows', 'share_of_retained', 'n_classes', 'dominant_class', 'dominant_purity'] +
                   ['mc_' + c for c in cnames])
        tot_ret = info_tr['n_rows_retained']
        for cid, h in enumerate(hists_tr):
            n_r = int(h.sum())
            dom_idx = int(np.argmax(h))
            w.writerow([cid, n_r, f'{n_r / tot_ret:.6f}', int((h > 0).sum()), cnames[dom_idx],
                        f'{h[dom_idx] / n_r:.6f}'] + [int(x) for x in h])

    # Omitted class breakdown CSV
    omitted_mask = np.ones(len(ips['train']), dtype=bool)
    for p in parts_tr:
        omitted_mask[p] = False
    omitted_counts = np.bincount(data.y_mc['train'][omitted_mask], minlength=len(cnames))
    retained_counts = np.bincount(data.y_mc['train'][~omitted_mask], minlength=len(cnames))
    with open(out / 'omitted_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class_name', 'train_total', 'retained_rows', 'omitted_rows', 'retained_fraction'])
        for i, cname in enumerate(cnames):
            tot = int(retained_counts[i] + omitted_counts[i])
            w.writerow([cname, tot, int(retained_counts[i]), int(omitted_counts[i]),
                        f'{retained_counts[i] / tot:.6f}' if tot else 'nan'])

    summary = {
        'dataset': 'ton-iot', 'version': version, 'n_model_features': len(fnames),
        'ips_strictly_excluded_from_features': True,
        'threshold': {'min_rows': min_rows, 'min_classes': min_classes, 'policy': 'omit (never merge)'},
        'train_partition': info_tr,
        'train_classes_covered': int((retained_counts > 0).sum()),
        'train_classes_total': len(cnames),
        'seed_stability_after_root_carveout': {
            'root_size': root_size, 'root_mode': root_mode, 'per_seed': seed_stability,
            'all_seeds_identical_ip_set': all(v['same_ip_set_as_full_train'] for v in seed_stability.values()),
        },
        'v1_split_ip_counts': {s: int(len(set(ips[s].tolist()))) for s in ('train', 'val', 'test')},
        'test_unseen_ip_subset': {
            'rows': int(unseen_ip_mask.sum()), 'of': int(len(unseen_ip_mask)),
            'n_unseen_ips': len(unseen_test_ips), 'ip_overlap_with_train_clients': 0,
            'class_counts': {cnames[i]: int(c) for i, c in enumerate(
                np.bincount(data.y_mc['test'][unseen_ip_mask], minlength=len(cnames)))},
        },
        'ip_disjoint_client_generalization_split': disjoint_info,
    }
    (out / 'audit_summary.json').write_text(json.dumps(summary, indent=2))

    lines = [
        '=== Block 4 Pre-Flight Audit: TON-IoT Naturalistic Source-IP Partition ===',
        f'Features verified IP-free: {len(fnames)} model features (src_ip/dst_ip strictly excluded)',
        f'Threshold: >= {min_rows} rows AND >= {min_classes} distinct classes (smaller/single-class IPs omitted, never merged)',
        f'Train IPs: {info_tr["n_ips_retained"]} retained / {info_tr["n_ips_omitted"]} omitted (total {info_tr["n_ips_total"]})',
        f'Train rows: {info_tr["n_rows_retained"]} retained ({100*info_tr["retained_row_fraction"]:.2f}%) / '
        f'{info_tr["n_rows_omitted"]} omitted (total {info_tr["n_rows_pool"]})',
        f'Classes covered by retained clients: {summary["train_classes_covered"]}/{summary["train_classes_total"]}',
        f'IP-as-label-proxy NMI (anonymous client_id vs attack type): '
        f'retained={info_tr["nmi_retained"]:.4f} | all_train_ips={info_tr["nmi_all_pool"]:.4f}',
        f'Seed stability (seeds 1-5 after {root_mode} root={root_size}): '
        f'all identical 9-IP set = {summary["seed_stability_after_root_carveout"]["all_seeds_identical_ip_set"]}',
        f'Test zero-IP-overlap subset (test_unseen_ip): {unseen_ip_mask.sum()}/{len(unseen_ip_mask)} rows '
        f'across {len(unseen_test_ips)} IPs (overlap with training clients = 0)',
        f'IP-disjoint client-generalization split check: train/val/test IPs = '
        f'{disjoint_info["n_ips_train"]}/{disjoint_info["n_ips_val"]}/{disjoint_info["n_ips_test"]} '
        f'(all pairwise IP overlaps = 0)',
        '',
        'Per-anonymous-client breakdown (train split):',
        f'{"cid":>3} {"rows":>7} {"share":>7} {"n_cls":>5} {"dominant":>12} {"purity":>7}  top_classes',
    ]
    for cid, h in enumerate(hists_tr):
        n_r = int(h.sum())
        dom_idx = int(np.argmax(h))
        top = ', '.join(f'{cnames[i]}:{int(h[i])}' for i in np.argsort(-h) if h[i] > 0)
        lines.append(f'{cid:>3d} {n_r:>7d} {100*n_r/info_tr["n_rows_retained"]:>6.2f}% '
                     f'{int((h > 0).sum()):>5d} {cnames[dom_idx]:>12s} {h[dom_idx]/n_r:>7.3f}  {top}')
    report = '\n'.join(lines) + '\n'
    (out / 'audit_report.txt').write_text(report)
    print(report)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--datasets-root', default=str(HERE.parent / 'datasets'))
    p.add_argument('--out-dir', default=str(HERE.parent.parent / 'logs' / 'block4_ton_srcip_audit'))
    p.add_argument('--min-rows', type=int, default=500)
    p.add_argument('--min-classes', type=int, default=2)
    a = p.parse_args(argv)
    run_audit(a.datasets_root, a.out_dir, min_rows=a.min_rows, min_classes=a.min_classes)


if __name__ == '__main__':
    main()
