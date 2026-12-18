"""FLTrust FMNIST Table V(c) root-bias sweep, seeds 1-5: read-only analysis (NOTES 2026-12-06). numpy only.

    .venv/bin/python scripts/root_bias_analysis.py ../../logs/fltrust_root_bias

Per run (fltrust_pt/root_bias.py): final error, frozen collapse (final error > 0.3147) and onset, fraction of clients
at zero trust (all / honest / malicious; mean over iterations), rounds in which every client has zero trust, honest and
malicious cosine with g0 (median over iterations of the per-iteration quartiles), root-update norm |g0|, root class
composition. In no-attack runs the first 20 clients carry malicious = 1 in clients.csv but send honest updates: they
are treated as honest here.

Root composition vs honest-client trust:
- root composition is set by p alone (stratified root: identical class counts for every seed, bias class 1), so across
  runs it can only be tested through p;
- within a run, each honest client's alignment with the root = its data share in the root's bias class (and whether
  its home group is that class); Spearman of alignment vs its mean trust score over the run, per run.

Writes runs.csv, cells.csv, clients_alignment.csv, report.txt.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from fltrust_pt.root_bias import COLLAPSE_ERR, collapse, read_matrix, root_composition, trust_rounds  # noqa: E402

BASE = HERE / 'FLTRUST_results' / 'fmnist' / 'fltrust'
PS = ('0.1', '0.2', '0.4', '0.6', '0.8', '1.0')
SEEDS = (1, 2, 3, 4, 5)
HYPER = 'q0.5_n100_m20_p{}_root-stratified_sb-full_srv-1_lr0.006_b32_it2500'


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def quart(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if not len(x):
        return (float('nan'),) * 3
    return tuple(float(np.percentile(x, p)) for p in (50, 25, 75))


def one_run(byz, p, seed):
    d = BASE / byz / HYPER.format(p) / 'seed{}'.format(seed)
    s = json.loads((d / 'summary.json').read_text())
    c = collapse(d)
    with open(d / 'test.csv') as f:
        errs = [float(r['test_err']) for r in csv.DictReader(f)]
    with open(d / 'clients.csv') as f:
        cl = list(csv.DictReader(f))
    mal = np.array([int(r['malicious']) for r in cl], bool) if byz != 'no' else np.zeros(len(cl), bool)
    _, cos, _ = read_matrix(d / 'cos.csv')
    _, ts, _ = read_matrix(d / 'ts.csv')
    t = trust_rounds(d)
    zero = ts == 0
    rc = root_composition(d)
    shares = np.array(rc['shares'])
    bias = int(np.argmax(shares))
    hon = ~mal
    r = dict(byz=byz, p=float(p), seed=seed, status=s.get('status'), final_err=c['final_test_err'],
             best_err=float(min(errs)), collapsed=c['collapsed'], onset_iter=c['onset_iter'],
             never_learns=bool(all(e > COLLAPSE_ERR for e in errs)),
             frac_zero_all=float(zero.mean()), frac_zero_honest=float(zero[:, hon].mean()),
             frac_zero_malicious=float(zero[:, mal].mean()) if mal.any() else float('nan'),
             all_zero_rounds=int(zero.all(1).sum()),
             frac_zero_honest_first100=float(zero[:100, hon].mean()),
             cos_honest_q25=float(np.median(np.quantile(cos[:, hon], 0.25, axis=1))),
             cos_honest_q50=float(np.median(np.quantile(cos[:, hon], 0.50, axis=1))),
             cos_honest_q75=float(np.median(np.quantile(cos[:, hon], 0.75, axis=1))),
             cos_malicious_q50=float(np.median(np.quantile(cos[:, mal], 0.50, axis=1))) if mal.any() else float('nan'),
             cos_malicious_q25=float(np.median(np.quantile(cos[:, mal], 0.25, axis=1))) if mal.any() else float('nan'),
             cos_malicious_q75=float(np.median(np.quantile(cos[:, mal], 0.75, axis=1))) if mal.any() else float('nan'),
             root_norm_med=float(np.median(t['root_norm'])), root_norm_first100=float(np.median(t['root_norm'][:100])),
             root_norm_last500=float(np.median(t['root_norm'][-500:])),
             bias_class=bias, root_bias_share=float(shares[bias]), root_counts=' '.join(map(str, rc['counts'])))
    # per honest client: alignment with the root's bias class vs its trust over the run
    n = np.array([float(x['n_samples']) for x in cl])
    lab = np.array([[float(x['label{}'.format(k)]) for k in range(10)] for x in cl])
    share_bias = lab[:, bias] / n
    hist_cos = (lab / np.linalg.norm(lab, axis=1, keepdims=True)) @ (shares / np.linalg.norm(shares))
    home = np.array([int(x['group']) for x in cl]) == bias
    mean_ts, mean_cos, fz = ts.mean(0), cos.mean(0), zero.mean(0)
    rows = []
    for i in np.where(hon)[0]:
        rows.append(dict(byz=byz, p=float(p), seed=seed, client=int(i), home_is_bias=bool(home[i]),
                         share_bias_class=float(share_bias[i]), hist_cos_root=float(hist_cos[i]),
                         mean_ts=float(mean_ts[i]), mean_cos=float(mean_cos[i]), frac_zero=float(fz[i])))
    r['rho_share_vs_ts'] = spearman(share_bias[hon], mean_ts[hon])
    r['rho_histcos_vs_ts'] = spearman(hist_cos[hon], mean_ts[hon])
    r['rho_share_vs_zero'] = spearman(share_bias[hon], fz[hon])
    a, b = mean_ts[hon & home], mean_ts[hon & ~home]
    r['ts_home_bias'], r['ts_home_other'] = float(a.mean()), float(b.mean())
    r['zero_home_bias'], r['zero_home_other'] = float(fz[hon & home].mean()), float(fz[hon & ~home].mean())
    r['n_honest_home_bias'] = int((hon & home).sum())
    return r, rows


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('{:.6g}'.format(v) if isinstance(v, float) else v) for k, v in r.items()})


def main(outdir):
    out = Path(outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    runs, clients = [], []
    for byz in ('no', 'trim_attack'):
        for p in PS:
            for k in SEEDS:
                r, rows = one_run(byz, p, k)
                runs.append(r)
                clients += rows
    write_csv(out / 'runs.csv', runs)
    write_csv(out / 'clients_alignment.csv', clients)
    lines = []

    def w(s=''):
        lines.append(s)
        print(s)

    def fq(x, nd=3):
        m, a, b = quart(x)
        return '{:.{n}f} [{:.{n}f}, {:.{n}f}]'.format(m, a, b, n=nd)

    cells = []
    w('FLTrust FMNIST Table V(c), seeds 1-5 (60 runs); frozen collapse: final error > {:.4f}'.format(COLLAPSE_ERR))
    w('median [q25, q75] over 5 seeds of per-run values')
    for byz in ('no', 'trim_attack'):
        w('\n=== {} ==='.format(byz))
        for p in PS:
            g = [r for r in runs if r['byz'] == byz and r['p'] == float(p)]
            assert len(g) == 5 and all(r['status'] == 'complete' for r in g), (byz, p)
            col = lambda k: [r[k] for r in g]                        # noqa: E731
            cell = dict(byz=byz, p=float(p), n=5, n_collapsed=sum(col('collapsed')),
                        n_never_learns=sum(col('never_learns')),
                        onsets=' '.join(str(r['onset_iter']) for r in g if r['collapsed']),
                        root_bias_share=g[0]['root_bias_share'], root_counts=g[0]['root_counts'])
            for k in ('final_err', 'best_err', 'frac_zero_all', 'frac_zero_honest', 'frac_zero_malicious',
                      'all_zero_rounds', 'frac_zero_honest_first100', 'cos_honest_q50', 'cos_honest_q25',
                      'cos_honest_q75', 'cos_malicious_q50', 'root_norm_med', 'root_norm_first100',
                      'root_norm_last500', 'rho_share_vs_ts', 'rho_histcos_vs_ts', 'ts_home_bias', 'ts_home_other',
                      'zero_home_bias', 'zero_home_other'):
                cell[k + '_med'], cell[k + '_q25'], cell[k + '_q75'] = quart(col(k))
            cell['n_rho_positive'] = sum(1 for v in col('rho_share_vs_ts') if v > 0)
            cell['n_rho_defined'] = sum(1 for v in col('rho_share_vs_ts') if not np.isnan(v))
            cells.append(cell)
            w('p {} | root bias-class share {:.2f} ({}) | collapsed {}/5 (never learns {}) onset {} | final err {} | '
              'zero trust: all {} honest {} malicious {} | all-zero rounds {} | cos honest q50 {} (q25 {}, q75 {}) | '
              'cos malicious q50 {} | |g0| {} (first 100: {}, last 500: {}) | rho(share in bias class, trust) {} '
              '(>0 in {}/{}) | trust home=bias {} vs other {} | zero-trust home=bias {} vs other {}'.format(
                  p, cell['root_bias_share'], cell['root_counts'], cell['n_collapsed'], cell['n_never_learns'],
                  cell['onsets'] or '-', fq(col('final_err'), 4), fq(col('frac_zero_all')),
                  fq(col('frac_zero_honest')), fq(col('frac_zero_malicious')), fq(col('all_zero_rounds'), 0),
                  fq(col('cos_honest_q50')), '{:.3f}'.format(cell['cos_honest_q25_med']),
                  '{:.3f}'.format(cell['cos_honest_q75_med']), fq(col('cos_malicious_q50')),
                  fq(col('root_norm_med')), '{:.3f}'.format(cell['root_norm_first100_med']),
                  '{:.3f}'.format(cell['root_norm_last500_med']), fq(col('rho_share_vs_ts'), 2),
                  cell['n_rho_positive'], cell['n_rho_defined'], fq(col('ts_home_bias')), fq(col('ts_home_other')),
                  fq(col('zero_home_bias')), fq(col('zero_home_other'))))
    write_csv(out / 'cells.csv', cells)
    # across runs: does the bias level (the only thing that varies root composition) predict honest trust / collapse?
    w('\nAcross runs (30 per attack type): Spearman of root bias-class share vs honest zero-trust fraction, honest '
      'cos q50, collapse')
    for byz in ('no', 'trim_attack'):
        g = [r for r in runs if r['byz'] == byz]
        x = [r['root_bias_share'] for r in g]
        w('  {}: zero-trust honest {:+.2f} | cos honest q50 {:+.2f} | collapsed {:+.2f} | final err {:+.2f}'.format(
            byz, spearman(x, [r['frac_zero_honest'] for r in g]), spearman(x, [r['cos_honest_q50'] for r in g]),
            spearman(x, [float(r['collapsed']) for r in g]), spearman(x, [r['final_err'] for r in g])))
    # within the bimodal cells: what separates collapsed from learning seeds?
    w('\nBimodal cells, per seed (collapsed vs not): early honest zero trust (first 100 iterations), |g0| first 100')
    for byz in ('no', 'trim_attack'):
        for p in PS:
            g = [r for r in runs if r['byz'] == byz and r['p'] == float(p)]
            if 0 < sum(r['collapsed'] for r in g) < 5:
                for r in g:
                    w('  {} p {} seed {}: collapsed {} onset {} final {:.4f} best {:.4f} | zero-trust honest first100 '
                      '{:.3f} all {:.3f} | all-zero rounds {} | |g0| first100 {:.3f} | cos honest q50 {:.3f}'.format(
                          byz, p, r['seed'], r['collapsed'], r['onset_iter'], r['final_err'], r['best_err'],
                          r['frac_zero_honest_first100'], r['frac_zero_honest'], r['all_zero_rounds'],
                          r['root_norm_first100'], r['cos_honest_q50']))
    (out / 'report.txt').write_text('\n'.join(lines) + '\n')
    print('written', out)


if __name__ == '__main__':
    main(sys.argv[1])
