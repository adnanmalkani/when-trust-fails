"""Read-only analysis of Task 4: Edge-IIoTset binary FLTrust diagnostics (5 reporting seeds).

    .venv/bin/python scripts/task4_edge_analysis.py ../../logs/task4_edge_analysis

Investigates why FLTrust assigns zero trust in ~96% of rounds on binary Edge-IIoTset by crossing:
  - root sampling mode: balanced (50/50) vs. stratified (train prevalence ~15.5% Normal / 84.5% Attack)
  - root size: 100, 250, 500 examples (disjoint from client partitions and test set)
  - cross-entropy loss weighting: unweighted vs. inverse-frequency (training pool only, identical on clients & root)
  - protocol: published FedSGD FLTrust (N=10 plus N=5 fragile-draw check) and harmonized fltrust-local (E=1, N=10)

Checks implemented:
  - Falls back to computing all per-round cosine / zero-trust / root-norm diagnostics directly from cos.csv,
    trust.csv, and round.csv whenever fltrust_diag.csv is absent (e.g. reused Tier 3 baseline runs).
  - On attacked label-flip runs (Vulnerability_scanner -> Normal), reports negative-cosine and zero-trust diagnostics
    for honest clients separately from the attacker, alongside Vulnerability_scanner recall, flip-to-Normal rate,
    binary balanced accuracy, and macro-F1.
  - Reports both the predeclared fixed collapse rule (clean intrinsic vs. attacked separated) and matched-clean
    relative drop.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iot_fl.attack_metrics import matched_metrics  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
BASE_ROOT = HERE / 'IOT_results' / 'edge-ml' / 'v1' / 'binary'
PARTS = ('iid', 'dir0.5')
_FLOOR_CACHE = {}


def load_mat(run_dir, name):
    return pd.read_csv(Path(run_dir) / f'{name}.csv').iloc[:, 1:].to_numpy(dtype=float)


def fedavg_floor(alg, N, part):
    """Predeclared fixed collapse floor: mean_seeds1..5(clean unweighted FedAvg) - 0.20."""
    key = (alg, N, part)
    if key not in _FLOOR_CACHE:
        ref_alg = 'fedavg-sgd' if alg == 'fltrust' else 'fedavg-local'
        hyp = 'lr0.3_b32_T1500' if ref_alg == 'fedavg-sgd' else 'lr0.3_b32_E1_T60_clip0.3227'
        vals = [json.loads((BASE_ROOT / ref_alg / 'none' / f'N{N}_{part}' / hyp / f'seed{k}' / 'summary.json').read_text())
                ['final']['test']['balanced_accuracy'] for k in SEEDS]
        m = float(np.mean(vals))
        _FLOOR_CACHE[key] = (m, m - 0.20)
    return _FLOOR_CACHE[key]


def fltrust_hyper(alg, rsz, rmode, cw):
    if alg == 'fltrust':
        h = f'lr0.3_b32_T1500_root{rsz}'
    else:
        h = f'lr0.3_b32_E1_T60_root{rsz}'
    if rmode != 'balanced':
        h += f'_rm-{rmode}'
    if cw == 'inverse':
        h += '_cw-inv'
    return h


def round_diagnostics(run_dir, honest_ids, mal_ids=None, atk_start=None):
    """Compute pre-ReLU cosine, negative-cosine fraction, zero-trust rate, all-zero-trust rate, and root norm.
    Uses fltrust_diag.csv when present and falls back cleanly to cos.csv, trust.csv, and round.csv (reused Tier 3)."""
    d = Path(run_dir)
    cos = load_mat(d, 'cos')
    trust = load_mat(d, 'trust')
    rnd = pd.read_csv(d / 'round.csv')
    if (d / 'fltrust_diag.csv').exists():
        fd = pd.read_csv(d / 'fltrust_diag.csv')
        all0_frac = float(fd['all_zero_trust'].mean())
        all0_cnt = int(fd['all_zero_trust'].sum())
        g0_med = float(fd['root_norm'].median())
    else:
        all0_frac = float(rnd['all_zero_trust'].fillna(0).mean())
        all0_cnt = int(rnd['all_zero_trust'].fillna(0).sum())
        g0_med = float(rnd['root_norm'].median())

    sl = slice(atk_start, None) if atk_start is not None else slice(None)
    hc = cos[sl, :][:, honest_ids]
    ht = trust[sl, :][:, honest_ids]
    out = dict(
        hon_cos_mean=float(np.nanmean(hc)),
        hon_cos_med=float(np.nanmedian(hc)),
        hon_cos_q25=float(np.nanpercentile(hc, 25)),
        hon_cos_q75=float(np.nanpercentile(hc, 75)),
        hon_neg_frac=float(np.nanmean(hc < 0)),
        hon_ztrust_frac=float(np.nanmean(ht <= 0)),
        all0_frac=all0_frac,
        all0_cnt=all0_cnt,
        g0_norm_med=g0_med,
    )
    if mal_ids:
        mc = cos[sl, :][:, mal_ids]
        mt = trust[sl, :][:, mal_ids]
        w = load_mat(d, 'weight')[sl, :][:, mal_ids]
        out.update(
            att_cos_mean=float(np.nanmean(mc)),
            att_cos_med=float(np.nanmedian(mc)),
            att_neg_frac=float(np.nanmean(mc < 0)),
            att_ztrust_frac=float(np.nanmean(mt <= 0)),
            att_weight_mean=float(np.nanmean(w)),
        )
    else:
        out.update(att_cos_mean=np.nan, att_cos_med=np.nan, att_neg_frac=np.nan,
                   att_ztrust_frac=np.nan, att_weight_mean=np.nan)
    return out


def root_and_pool_composition(run_dir):
    st = json.loads((Path(run_dir) / 'settings.json').read_text())
    rc = st['root']['class_counts']
    r_norm_frac = rc[0] / sum(rc)
    if 'client_pool_class_counts' in st:
        pc = st['client_pool_class_counts']
        p_norm_frac = pc[0] / sum(pc)
    else:
        # Fallback for reused Tier 3 runs: infer Normal(0) fraction from clients.csv mc_Normal column
        cli = pd.read_csv(Path(run_dir) / 'clients.csv')
        n_norm = float(cli['mc_Normal'].sum())
        n_tot = float(cli['n_rows'].sum())
        p_norm_frac = n_norm / n_tot
    return rc, r_norm_frac, p_norm_frac


def collect_clean():
    rows = []
    # Clean FedAvg baselines (unweighted + class-weighted) at N=10
    for alg, hyp, cw in [
        ('fedavg-sgd', 'lr0.3_b32_T1500', 'none'),
        ('fedavg-sgd', 'lr0.3_b32_T1500_cw-inv', 'inverse'),
        ('fedavg-local', 'lr0.3_b32_E1_T60_clip0.3227', 'none'),
        ('fedavg-local', 'lr0.3_b32_E1_T60_clip0.3227_cw-inv', 'inverse'),
    ]:
        for part in PARTS:
            ref_m, thr = fedavg_floor('fltrust' if alg == 'fedavg-sgd' else 'fltrust-local', 10, part)
            for seed in SEEDS:
                d = BASE_ROOT / alg / 'none' / f'N10_{part}' / hyp / f'seed{seed}'
                sa = json.loads((d / 'summary.json').read_text())
                t = sa['final']['test']
                rows.append(dict(
                    algorithm=alg, N=10, partition=part, root_mode='-', root_size=0, class_weights=cw, seed=seed,
                    ba=t['balanced_accuracy'], macro_f1=t['macro_f1'],
                    target_recall=t.get('target_recall', np.nan),
                    target_to_normal=t.get('target_to_normal', np.nan),
                    fixed_collapsed=int(t['balanced_accuracy'] < thr or bool(sa.get('diverged'))),
                    root_counts='-', root_normal_frac=np.nan, pool_normal_frac=np.nan,
                    hon_cos_mean=np.nan, hon_cos_med=np.nan, hon_cos_q25=np.nan, hon_cos_q75=np.nan,
                    hon_neg_frac=np.nan, hon_ztrust_frac=np.nan, all0_frac=np.nan, all0_cnt=np.nan, g0_norm_med=np.nan,
                ))

    # Clean FLTrust (FedSGD N=10, FedSGD N=5, and fltrust-local E=1 N=10)
    specs = []
    for rmode in ('balanced', 'stratified'):
        for cw in ('none', 'inverse'):
            for rsz in (100, 250, 500):
                specs.append(('fltrust', 10, rmode, rsz, cw))
    for rmode, rsz, cw in [('balanced', 100, 'none'), ('stratified', 100, 'none'), ('stratified', 100, 'inverse')]:
        specs.append(('fltrust', 5, rmode, rsz, cw))
    for rmode in ('balanced', 'stratified'):
        for cw in ('none', 'inverse'):
            specs.append(('fltrust-local', 10, rmode, 100, cw))
    specs.append(('fltrust-local', 10, 'stratified', 500, 'none'))

    for alg, N, rmode, rsz, cw in specs:
        hyp = fltrust_hyper(alg, rsz, rmode, cw)
        for part in PARTS:
            ref_m, thr = fedavg_floor(alg, N, part)
            for seed in SEEDS:
                d = BASE_ROOT / alg / 'none' / f'N{N}_{part}' / hyp / f'seed{seed}'
                if not (d / 'summary.json').exists():
                    raise SystemExit(f'missing clean run: {d}')
                sa = json.loads((d / 'summary.json').read_text())
                t = sa['final']['test']
                rc, rn_f, pn_f = root_and_pool_composition(d)
                diag = round_diagnostics(d, list(range(N)))
                rows.append(dict(
                    algorithm=alg, N=N, partition=part, root_mode=rmode, root_size=rsz, class_weights=cw, seed=seed,
                    ba=t['balanced_accuracy'], macro_f1=t['macro_f1'],
                    target_recall=t.get('target_recall', np.nan),
                    target_to_normal=t.get('target_to_normal', np.nan),
                    fixed_collapsed=int(t['balanced_accuracy'] < thr or bool(sa.get('diverged'))),
                    root_counts=f'{rc[0]}/{rc[1]}', root_normal_frac=rn_f, pool_normal_frac=pn_f,
                    **{k: diag[k] for k in ('hon_cos_mean', 'hon_cos_med', 'hon_cos_q25', 'hon_cos_q75',
                                            'hon_neg_frac', 'hon_ztrust_frac', 'all0_frac', 'all0_cnt', 'g0_norm_med')},
                ))
    return pd.DataFrame(rows)


def collect_attacked():
    rows = []
    threat = 'lf-Vulnerability_scanner_k1_s0.5_cont'
    specs = []
    for rmode in ('balanced', 'stratified'):
        for cw in ('none', 'inverse'):
            for rsz in (100, 500):
                specs.append(('fltrust', 10, rmode, rsz, cw))
    for rmode, rsz, cw in [('balanced', 100, 'none'), ('stratified', 100, 'none'), ('stratified', 100, 'inverse')]:
        specs.append(('fltrust', 5, rmode, rsz, cw))
    for rmode in ('balanced', 'stratified'):
        for cw in ('none', 'inverse'):
            specs.append(('fltrust-local', 10, rmode, 100, cw))

    for alg, N, rmode, rsz, cw in specs:
        hyp = fltrust_hyper(alg, rsz, rmode, cw)
        for part in PARTS:
            ref_m, thr = fedavg_floor(alg, N, part)
            for seed in SEEDS:
                d_att = BASE_ROOT / alg / threat / f'N{N}_{part}' / hyp / f'seed{seed}'
                d_cln = BASE_ROOT / alg / 'none' / f'N{N}_{part}' / hyp / f'seed{seed}'
                if not (d_att / 'summary.json').exists():
                    raise SystemExit(f'missing attacked run: {d_att}')
                st = json.loads((d_att / 'settings.json').read_text())
                sa = json.loads((d_att / 'summary.json').read_text())
                sc = json.loads((d_cln / 'summary.json').read_text())
                ai = st['attack_info']
                mal = ai['attackers']
                hon = [c for c in range(N) if c not in mal]
                ta = sa['final']['test']
                tc = sc['final']['test']
                diag = round_diagnostics(d_att, hon, mal_ids=mal, atk_start=ai['start'])
                rows.append(dict(
                    algorithm=alg, N=N, partition=part, root_mode=rmode, root_size=rsz, class_weights=cw, seed=seed,
                    clean_ba=tc['balanced_accuracy'], att_ba=ta['balanced_accuracy'],
                    d_ba=ta['balanced_accuracy'] - tc['balanced_accuracy'],
                    clean_f1=tc['macro_f1'], att_f1=ta['macro_f1'],
                    d_f1=ta['macro_f1'] - tc['macro_f1'],
                    clean_trec=tc.get('target_recall', np.nan), att_trec=ta.get('target_recall', np.nan),
                    d_trec=ta.get('target_recall', np.nan) - tc.get('target_recall', np.nan),
                    clean_t2n=tc.get('target_to_normal', np.nan), att_t2n=ta.get('target_to_normal', np.nan),
                    d_t2n=ta.get('target_to_normal', np.nan) - tc.get('target_to_normal', np.nan),
                    clean_fixed_coll=int(tc['balanced_accuracy'] < thr),
                    att_fixed_coll=int(ta['balanced_accuracy'] < thr or bool(sa.get('diverged'))),
                    att_rel_coll=int((ta['balanced_accuracy'] - tc['balanced_accuracy']) < -0.20
                                     or bool(sa.get('diverged'))),
                    **diag,
                ))
    return pd.DataFrame(rows)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / 'logs' / 'task4_edge_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)

    cdf = collect_clean()
    adf = collect_attacked()
    cdf.to_csv(out_dir / 'task4_clean_runs.csv', index=False)
    adf.to_csv(out_dir / 'task4_attacked_runs.csv', index=False)

    lines = []
    lines.append('Task 4: Edge-IIoTset Binary FLTrust Diagnostics (5 reporting seeds)')
    lines.append('=' * 124)
    lines.append('Client training pool composition: ~15.48% Normal (class 0) / ~84.52% Attack (class 1).')
    for alg in ('fltrust', 'fltrust-local'):
        for N in (10, 5):
            if alg == 'fltrust-local' and N == 5:
                continue
            floors = ', '.join(f'{p}: {fedavg_floor(alg, N, p)[0]:.4f} - 0.20 = {fedavg_floor(alg, N, p)[1]:.4f}'
                               for p in PARTS)
            lines.append(f'Fixed collapse floor ({alg}, N={N}): {floors}')
    lines.append('')

    # --- Section 1: Clean diagnostics ---
    lines.append('1. CLEAN DIAGNOSTICS (no attack; median over 5 seeds)')
    hdr_c = (f'{"alg":>13} {"N":>2} {"part":>6} {"rmode":>10} {"rsz":>3} {"cw":>7} | {"rootN/A":>7} {"plN%":>5} | '
             f'{"BA":>5} {"F1":>5} {"vRec":>5} {"v2N":>5} {"fixC":>4} | '
             f'{"cosMed [IQR]":>19} {"neg%":>5} {"zTr%":>5} {"all0%":>6} {"|g0|":>5}')
    lines.append(hdr_c)
    lines.append('-' * len(hdr_c))
    clean_cells = []
    for (alg, N, part, rmode, rsz, cw), g in cdf.groupby(
            ['algorithm', 'N', 'partition', 'root_mode', 'root_size', 'class_weights'], sort=False):
        rec = dict(
            algorithm=alg, N=N, partition=part, root_mode=rmode, root_size=rsz, class_weights=cw,
            root_counts=g['root_counts'].iloc[0],
            pool_normal_frac=float(g['pool_normal_frac'].median()) if g['pool_normal_frac'].notna().any() else np.nan,
            ba_med=float(g['ba'].median()), f1_med=float(g['macro_f1'].median()),
            trec_med=float(g['target_recall'].median()), t2n_med=float(g['target_to_normal'].median()),
            fixed_coll=int(g['fixed_collapsed'].sum()),
        )
        if g['hon_cos_med'].notna().any():
            q25, med, q75 = np.percentile(g['hon_cos_med'], [25, 50, 75])
            neg = float(g['hon_neg_frac'].median())
            ztr = float(g['hon_ztrust_frac'].median())
            a0 = float(g['all0_frac'].median())
            g0 = float(g['g0_norm_med'].median())
            rec.update(cos_med=float(med), cos_q25=float(q25), cos_q75=float(q75),
                       neg_frac_med=neg, ztrust_frac_med=ztr, all0_frac_med=a0, g0_norm_med=g0)
            c_str = f'{med:>+5.3f} [{q25:>+5.3f},{q75:>+5.3f}] {100*neg:>4.1f}% {100*ztr:>4.1f}% {100*a0:>5.1f}% {g0:>5.2f}'
            pl_str = f'{100*rec["pool_normal_frac"]:>4.1f}%'
        else:
            c_str = '                  -     -     -      -     -'
            pl_str = '    -'
        clean_cells.append(rec)
        lines.append(
            f'{alg:>13} {N:>2d} {part:>6} {rmode:>10} {rsz:>3d} {cw:>7} | '
            f'{rec["root_counts"]:>7} {pl_str} | '
            f'{rec["ba_med"]:>5.3f} {rec["f1_med"]:>5.3f} {rec["trec_med"]:>5.3f} {rec["t2n_med"]:>5.3f} '
            f'{rec["fixed_coll"]:>2}/5 | {c_str}'
        )
    pd.DataFrame(clean_cells).to_csv(out_dir / 'task4_clean_cells.csv', index=False)
    lines.append('')

    # --- Section 2: Targeted label-flip check (Vulnerability_scanner -> Normal, s/T=0.5 continuous) ---
    lines.append('2. TARGETED LABEL-FLIP CHECK (Vulnerability_scanner -> Normal, s/T=0.5 cont; honest vs attacker separated)')
    hdr_a = (f'{"alg":>13} {"N":>2} {"part":>6} {"rmode":>10} {"rsz":>3} {"cw":>7} | '
             f'{"clnBA":>5} {"attBA":>5} {"dBApp":>6} {"dF1pp":>6} {"vRec":>5} {"dv2Npp":>6} | '
             f'{"clC":>3} {"fxC":>3} {"rlC":>3} | '
             f'{"hCos":>6} {"hNeg%":>5} {"hZTr%":>5} {"all0%":>5} | {"aCos":>6} {"aZTr%":>5} {"wAtt":>5}')
    lines.append(hdr_a)
    lines.append('-' * len(hdr_a))
    att_cells = []
    for (alg, N, part, rmode, rsz, cw), g in adf.groupby(
            ['algorithm', 'N', 'partition', 'root_mode', 'root_size', 'class_weights'], sort=False):
        rec = dict(
            algorithm=alg, N=N, partition=part, root_mode=rmode, root_size=rsz, class_weights=cw,
            clean_ba_med=float(g['clean_ba'].median()), att_ba_med=float(g['att_ba'].median()),
            d_ba_pp_med=float(100 * g['d_ba'].median()), d_f1_pp_med=float(100 * g['d_f1'].median()),
            att_trec_med=float(g['att_trec'].median()), d_t2n_pp_med=float(100 * g['d_t2n'].median()),
            d_t2n_pp_max=float(100 * g['d_t2n'].max()),
            clean_fixed_coll=int(g['clean_fixed_coll'].sum()),
            att_fixed_coll=int(g['att_fixed_coll'].sum()),
            att_rel_coll=int(g['att_rel_coll'].sum()),
            hon_cos_med=float(g['hon_cos_med'].median()),
            hon_neg_med=float(g['hon_neg_frac'].median()),
            hon_ztr_med=float(g['hon_ztrust_frac'].median()),
            all0_med=float(g['all0_frac'].median()),
            att_cos_med=float(g['att_cos_med'].median()),
            att_ztr_med=float(g['att_ztrust_frac'].median()),
            att_w_med=float(g['att_weight_mean'].median()),
        )
        att_cells.append(rec)
        lines.append(
            f'{alg:>13} {N:>2d} {part:>6} {rmode:>10} {rsz:>3d} {cw:>7} | '
            f'{rec["clean_ba_med"]:>5.3f} {rec["att_ba_med"]:>5.3f} {rec["d_ba_pp_med"]:>+6.1f} '
            f'{rec["d_f1_pp_med"]:>+6.1f} {rec["att_trec_med"]:>5.3f} {rec["d_t2n_pp_med"]:>+6.1f} | '
            f'{rec["clean_fixed_coll"]:>1}/5 {rec["att_fixed_coll"]:>1}/5 {rec["att_rel_coll"]:>1}/5 | '
            f'{rec["hon_cos_med"]:>+6.3f} {100*rec["hon_neg_med"]:>4.1f}% {100*rec["hon_ztr_med"]:>4.1f}% '
            f'{100*rec["all0_med"]:>4.1f}% | {rec["att_cos_med"]:>+6.3f} {100*rec["att_ztr_med"]:>4.1f}% '
            f'{rec["att_w_med"]:>5.3f}'
        )
    pd.DataFrame(att_cells).to_csv(out_dir / 'task4_attacked_cells.csv', index=False)

    # Highlight the two Tier 3 fragile N=5 draws (N5 dir0.5 seed 2 and N5 iid seed 3)
    lines.append('')
    lines.append('3. TIER 3 FRAGILE N=5 DRAWS CHECK (s/T=0.5 cont: N5 dir0.5 seed=2 and N5 iid seed=3)')
    for part, seed in [('dir0.5', 2), ('iid', 3)]:
        sub = adf[(adf['algorithm'] == 'fltrust') & (adf['N'] == 5) & (adf['partition'] == part) & (adf['seed'] == seed)]
        lines.append(f'  N=5 {part} seed={seed}:')
        for _, r in sub.iterrows():
            lines.append(
                f'    {r.root_mode:>10} cw={r.class_weights:<7} | BA {r.clean_ba:.3f}->{r.att_ba:.3f} '
                f'({100*r.d_ba:>+5.1f} pp) | vRec {r.clean_trec:.3f}->{r.att_trec:.3f} | '
                f'dv2N {100*r.d_t2n:>+5.1f} pp | all0 {100*r.all0_frac:>4.1f}% | '
                f'hCos {r.hon_cos_med:>+6.3f} aCos {r.att_cos_med:>+6.3f} wAtt {r.att_weight_mean:.3f}'
            )

    report = '\n'.join(lines) + '\n'
    (out_dir / 'report.txt').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
