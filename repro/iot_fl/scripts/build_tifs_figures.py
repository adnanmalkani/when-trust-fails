"""Generate 6 publication-ready IEEE TIFS figures (vector PDF + 300-DPI PNG) directly from frozen logs and IOT_results.

    MPLCONFIGDIR=/tmp/mpl_tifs repro/rffl/.venv/bin/python repro/iot_fl/scripts/build_tifs_figures.py manuscript/figures
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_tifs')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / 'logs'
RES = ROOT / 'repro' / 'iot_fl' / 'IOT_results' / 'ton-iot' / 'v1' / 'multiclass'

# Okabe-Ito colorblind-safe palette
C_BLUE = '#0072B2'
C_ORANGE = '#E69F00'
C_VERM = '#D55E00'
C_GREEN = '#009E73'
C_PURPLE = '#CC79A7'
C_SKY = '#56B4E9'
C_GREY = '#6B7280'
C_DARK = '#1F2937'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'font.size': 7.8,
    'axes.titlesize': 7.8,
    'axes.titleweight': 'bold',
    'axes.labelsize': 7.8,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 7.0,
    'legend.fontsize': 6.4,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.28,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.10,
})


def save_fig(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.10)
    fig.savefig(out_dir / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=0.10)
    plt.close(fig)


def fig1_self_reinforcement(out_dir):
    """Fig. 1: (a) Ordinary vs counterfactual attacker cosine on N=10 dir0.5 MR s/T=0.5;
    (b) Seed-5 fast-decay (alpha_rep=0.5) runaway takeover vs wcap-1+adap-1.5."""
    traj = pd.read_csv(LOGS / 'task1_cf_analysis' / 'task1_round_trajectory.csv')
    sub = traj[(traj['N'] == 10) & (traj['partition'] == 'dir0.5') &
               (traj['alpha_rep'] == 0.95) & (traj['sfrac'] == 0.5)]
    g = sub.groupby('round').agg(
        att_cos_med=('att_cos', 'median'),
        att_cos_q25=('att_cos', lambda x: np.percentile(x, 25)),
        att_cos_q75=('att_cos', lambda x: np.percentile(x, 75)),
        att_cf_med=('att_cos_cf', 'median'),
        att_cf_q25=('att_cos_cf', lambda x: np.percentile(x, 25)),
        att_cf_q75=('att_cos_cf', lambda x: np.percentile(x, 75)),
        hon_cos_med=('hon_cos', 'median'),
    ).reset_index()

    d_base = RES / 'rffl' / 'mr-ddos_g10_k1_s0.5_cont' / 'N10_dir0.5' / 'lr0.5_b32_E1_T60_clip3.0675_arep0.5' / 'seed5'
    d_comb = RES / 'rffl' / 'mr-ddos_g10_k1_s0.5_cont' / 'N10_dir0.5' / 'lr0.5_b32_E1_T60_clip-med1.5_arep0.5_wcap1' / 'seed5'
    sm_b = json.loads((d_base / 'summary.json').read_text())
    mal_id = int(sm_b['attack']['attackers'][0])
    hon_ids = [c for c in range(10) if c != mal_id]

    wb = pd.read_csv(d_base / 'weight.csv')
    ib = pd.read_csv(d_base / 'included.csv')
    wc = pd.read_csv(d_comb / 'weight.csv')
    ic = pd.read_csv(d_comb / 'included.csv')
    rds = wb['round'].to_numpy()
    att_w_b = wb[f'c{mal_id}'].to_numpy()
    hon_cnt_b = ib[[f'c{h}' for h in hon_ids]].sum(axis=1).to_numpy()
    att_w_c = wc[f'c{mal_id}'].to_numpy()
    hon_cnt_c = ic[[f'c{h}' for h in hon_ids]].sum(axis=1).to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.30, 2.75))

    r = g['round'].to_numpy()
    ax1.axvline(30, color=C_DARK, linestyle=':', linewidth=1.0, label='Attack onset ($t=30$)')
    ax1.plot(r, g['att_cos_med'], color=C_VERM, linewidth=1.8, label=r'Attacker $\cos(\Delta_a, u_t)$')
    ax1.fill_between(r, g['att_cos_q25'], g['att_cos_q75'], color=C_VERM, alpha=0.16)
    ax1.plot(r, g['att_cf_med'], color=C_BLUE, linewidth=1.6, linestyle='--', label=r'Counterfactual $\cos(\Delta_a, u_{-a,t})$')
    ax1.fill_between(r, g['att_cf_q25'], g['att_cf_q75'], color=C_BLUE, alpha=0.14)
    ax1.plot(r, g['hon_cos_med'], color=C_GREEN, linewidth=1.3, linestyle='-.', label=r'Honest mean $\cos(\Delta_h, u_t)$')
    mask = r >= 30
    ax1.fill_between(r[mask], g['att_cf_med'][mask], g['att_cos_med'][mask], color=C_ORANGE, alpha=0.18, label='Self-reinforcement lift')
    ax1.set_title(r'(a) Cosine Lift ($N{=}10$, Dir(0.5), $\alpha_{\mathrm{rep}}{=}0.95$)', pad=8)
    ax1.set_xlabel('Communication Round $t$')
    ax1.set_ylabel('Cosine Similarity')
    ax1.set_xlim(0, 59)
    ax1.set_ylim(-0.05, 1.02)
    ax1.legend(loc='lower left', frameon=True, framealpha=0.92, ncol=1)

    ax2.axvline(30, color=C_DARK, linestyle=':', linewidth=1.0)
    l1, = ax2.plot(rds, att_w_b, color=C_VERM, linewidth=1.8, label=r'RFFL: Attacker $W_a$')
    l2, = ax2.plot(rds, att_w_c, color=C_GREEN, linewidth=1.7, label=r'RFFL+WC(1)+AC(1.5): $W_a$')
    ax2.set_xlabel('Communication Round $t$')
    ax2.set_ylabel('Attacker Weight $W_a(t)$', color=C_DARK)
    ax2.set_xlim(0, 59)
    ax2.set_ylim(-0.03, 1.06)

    ax2r = ax2.twinx()
    ax2r.spines['top'].set_visible(False)
    ax2r.grid(False)
    l3, = ax2r.plot(rds, hon_cnt_b, color=C_BLUE, linewidth=1.6, linestyle='--', label='RFFL: Honest ($/9$)')
    l4, = ax2r.plot(rds, hon_cnt_c, color=C_SKY, linewidth=1.4, linestyle=':', label='RFFL+WC+AC: Honest ($/9$)')
    ax2r.set_ylabel(r'Active Honest ($|R_t \setminus \{a\}|$)', color=C_BLUE)
    ax2r.set_ylim(-0.4, 9.6)
    ax2r.set_yticks([0, 3, 6, 9])
    ax2.set_title(r'(b) Illustrative Runaway (Seed 5, $\alpha_{\mathrm{rep}}{=}0.5$)', pad=8)
    ax2.annotate('Seed 5: 9/9 evicted by r53\n(5-seed mean: 2.80 vs 0.00 rem.)', xy=(53, 0.99), xytext=(19.5, 0.72),
                 fontsize=5.8, color=C_VERM, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='none', alpha=0.86),
                 arrowprops=dict(arrowstyle='->', color=C_VERM, lw=0.9))
    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [l.get_label() for l in lines], loc='center left', frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir, 'fig1_self_reinforcement')


def fig2_protocol_harmonization(out_dir):
    """Fig. 2: (a) FLTrust protocol harmonization clean BA (IID & Dir0.5, 5-seed means);
    (b) Late-round root overfitting sign-flipper weight inversion on IID at T=60, E=1 vs E=3 vs E=5."""
    c = pd.read_csv(LOGS / 'task3_fltrust_analysis' / 'task3_clean_runs.csv')

    bars_spec = [
        ('FedSGD\nT=4250', 'published', 'fltrust-sgd'),
        ('FLTrust\nE1/T60', 'equal-round', 'fltrust-local-E1'),
        ('FLTrust\nE3/T60', 'equal-round', 'fltrust-local-E3'),
        ('FLTrust\nE5/T60', 'equal-round', 'fltrust-local-E5'),
        ('FLTrust\nE3/T20', 'equal-step', 'fltrust-local-E3'),
        ('FLTrust\nE5/T12', 'equal-step', 'fltrust-local-E5'),
        ('FedAvg\nE1/T60', 'equal-round', 'fedavg-local-E1'),
    ]
    labels = [b[0] for b in bars_spec]
    iid_vals, dir_vals = [], []
    for _, sl, meth in bars_spec:
        iid_vals.append(c[(c['slice'] == sl) & (c['partition'] == 'iid') & (c['method'] == meth)]['ba'].mean())
        dir_vals.append(c[(c['slice'] == sl) & (c['partition'] == 'dir0.5') & (c['method'] == meth)]['ba'].mean())

    # Panel (b): N10_iid SF s/T=0.5 where late-round root overfitting yields 34.5% (E=3) & 45.6% (E=5) SF weight!
    sf_curves = {}
    for E in (1, 3, 5):
        mat = []
        for s in range(1, 6):
            d = RES / 'fltrust-local' / 'sf-l1_k1_s0.5_cont' / 'N10_iid' / f'lr0.5_b32_E{E}_T60_root100' / f'seed{s}'
            sm = json.loads((d / 'summary.json').read_text())
            mal = int(sm['attack']['attackers'][0])
            wdf = pd.read_csv(d / 'weight.csv')
            mat.append(wdf[f'c{mal}'].to_numpy(dtype=float))
        sf_curves[E] = np.mean(mat, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.80), gridspec_kw={'width_ratios': [1.14, 1.08]})

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, iid_vals, width=w, color=C_BLUE, label='IID ($N{=}10$)', edgecolor='white', linewidth=0.4)
    ax1.bar(x + w / 2, dir_vals, width=w, color=C_ORANGE, label='Dir(0.5) ($N{=}10$)', edgecolor='white', linewidth=0.4)
    ax1.axhline(0.7534, color=C_BLUE, linestyle=':', linewidth=0.8, alpha=0.7)
    ax1.axhline(0.7267, color=C_ORANGE, linestyle=':', linewidth=0.8, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.3)
    ax1.set_ylabel('Clean Balanced Accuracy')
    ax1.set_ylim(0.65, 1.00)
    ax1.set_title('(a) FLTrust Harmonization (Clean BA, 5-Seed Mean)', pad=8, fontsize=7.6)
    ax1.legend(loc='lower right', frameon=True, framealpha=0.92, ncol=2)

    rds = np.arange(60)
    ax2.axvline(30, color=C_DARK, linestyle=':', linewidth=1.0, label='Sign-flip onset ($t=30$)')
    ax2.plot(rds, 100 * sf_curves[1], color=C_GREEN, linewidth=1.7,
             label=f'$E=1$ (during mean {100*sf_curves[1][30:].mean():.1f}%)')
    ax2.plot(rds, 100 * sf_curves[3], color=C_ORANGE, linewidth=1.7,
             label=f'$E=3$ (during mean {100*sf_curves[3][30:].mean():.1f}%)')
    ax2.plot(rds, 100 * sf_curves[5], color=C_VERM, linewidth=1.8,
             label=f'$E=5$ (during mean {100*sf_curves[5][30:].mean():.1f}%)')
    ax2.set_title('(b) Late-Round Root Overfitting: SF Weight (IID)', pad=8, fontsize=7.5)
    ax2.set_xlabel('Communication Round $t$ ($T{=}60$)')
    ax2.set_ylabel('Sign-Flipper Weight Share (%)')
    ax2.set_xlim(0, 59)
    ax2.set_ylim(-2, 106)
    ax2.legend(loc='upper left', frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, out_dir, 'fig2_protocol_harmonization')


def fig3_heterogeneity_srcip(out_dir):
    """Fig. 3: (a) Clean BA across heterogeneity regimes (iid -> dir0.5 -> dir0.1 -> src-ip) incl. rffl-agg;
    (b) Naturalistic N=9 src-ip absolute BA across Clean + 4 attacks + Unseen-IP BA."""
    cl6 = pd.read_csv(LOGS / 'block6_robust_comparison' / 'clean_table.csv')
    cl2 = pd.read_csv(LOGS / 'block2_rffl_agg_analysis' / 'clean_comparison.csv')
    cl4 = pd.read_csv(LOGS / 'block4_srcip_analysis' / 'clean_table.csv')
    ak6 = pd.read_csv(LOGS / 'block6_robust_comparison' / 'attack_table.csv')

    parts = ['N10_iid', 'N10_dir0.5', 'N10_dir0.1', 'N9_srcip']
    plabs = ['IID\n($N{=}10$)', 'Dir(0.5)\n($N{=}10$)', 'Dir(0.1)\n($N{=}10$)', 'Source-IP\n($N{=}9$)']

    def get_c(part, meth):
        sub = cl6[(cl6['part'] == part) & (cl6['method'] == meth) & (cl6['budget_k'] == 1)]
        if len(sub) == 0:
            sub = cl6[(cl6['part'] == part) & (cl6['method'] == meth)]
        return float(sub.iloc[0]['clean_ba'])

    rffl_agg_vals = [
        float(cl2[(cl2['N'] == 10) & (cl2['part'] == 'iid') & (cl2['arep'] == 0.95) & (cl2['defense'] == 'base') & (cl2['algorithm'] == 'rffl-agg')]['clean_ba'].iloc[0]),
        float(cl2[(cl2['N'] == 10) & (cl2['part'] == 'dir0.5') & (cl2['arep'] == 0.95) & (cl2['defense'] == 'base') & (cl2['algorithm'] == 'rffl-agg')]['clean_ba'].iloc[0]),
        float(cl2[(cl2['N'] == 10) & (cl2['part'] == 'dir0.1') & (cl2['arep'] == 0.95) & (cl2['defense'] == 'base') & (cl2['algorithm'] == 'rffl-agg')]['clean_ba'].iloc[0]),
        float(cl4[cl4['method'] == 'rffl-agg']['clean_ba'].iloc[0]),
    ]

    series = [
        ('FedAvg', [get_c(p, 'fedavg-local') for p in parts], C_DARK, '-o'),
        ('Multi-Krum', [get_c(p, 'multi-krum') for p in parts], C_BLUE, '-s'),
        ('Trim-Mean', [get_c(p, 'trimmed-mean') for p in parts], C_SKY, '--^'),
        ('FLTrust-Loc ($E{=}1$)', [get_c(p, 'fltrust-loc-E1') for p in parts], C_GREEN, '-D'),
        ('RFFL-Shared (shared model)', rffl_agg_vals, C_ORANGE, '-.v'),
        ('RFFL (full)', [get_c(p, 'rffl') for p in parts], C_VERM, ':x'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.30, 2.85), gridspec_kw={'width_ratios': [1.0, 1.25]})
    x = np.arange(len(parts))
    for lab, vals, col, fmt in series:
        ax1.plot(x, vals, fmt, color=col, linewidth=1.6, markersize=4.5, label=lab)
    floors = [get_c(p, 'fedavg-local') - 0.20 for p in parts]
    ax1.fill_between(x, 0.0, floors, color=C_VERM, alpha=0.07, label='Fixed collapse zone')
    ax1.set_xticks(x)
    ax1.set_xticklabels(plabs)
    ax1.set_ylabel('Clean Balanced Accuracy')
    ax1.set_ylim(0.12, 1.01)
    ax1.set_title('(a) Clean BA Across Heterogeneity Regimes', pad=8)
    ax1.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=6.0, ncol=1)

    conds = ['Clean', 'MR\n$s{=}0$', 'MR\n$s{=}0.5$', 'SF\n$s{=}0.5$', 'LF\n$s{=}0.5$', 'Unseen-IP\n(Clean)']
    m_specs = [
        ('FedAvg', 'fedavg-local', C_DARK),
        ('Multi-Krum', 'multi-krum', C_BLUE),
        ('Trim-Mean', 'trimmed-mean', C_SKY),
        ('FLTrust-Loc', 'fltrust-loc-E1', C_GREEN),
        ('RFFL+WC+AC', 'rffl+combo', C_VERM),
    ]
    xb = np.arange(len(conds))
    bw = 0.155
    for i, (mlab, mkey, col) in enumerate(m_specs):
        vals = [
            get_c('N9_srcip', mkey),
            float(ak6[(ak6['part'] == 'N9_srcip') & (ak6['attack'] == 'MR') & (ak6['s_frac'] == 0.0) & (ak6['method'] == mkey)]['att_ba'].iloc[0]),
            float(ak6[(ak6['part'] == 'N9_srcip') & (ak6['attack'] == 'MR') & (ak6['s_frac'] == 0.5) & (ak6['method'] == mkey)]['att_ba'].iloc[0]),
            float(ak6[(ak6['part'] == 'N9_srcip') & (ak6['attack'] == 'SF') & (ak6['s_frac'] == 0.5) & (ak6['method'] == mkey)]['att_ba'].iloc[0]),
            float(ak6[(ak6['part'] == 'N9_srcip') & (ak6['attack'] == 'LF') & (ak6['s_frac'] == 0.5) & (ak6['method'] == mkey)]['att_ba'].iloc[0]),
            float(cl6[(cl6['part'] == 'N9_srcip') & (cl6['method'] == mkey)]['unseen_ip_ba'].iloc[0]),
        ]
        ax2.bar(xb + (i - 2) * bw, vals, width=bw, color=col, label=mlab, edgecolor='white', linewidth=0.35)
    ax2.axhline(0.7455 - 0.20, color=C_VERM, linestyle='--', linewidth=0.9, alpha=0.75, label='Collapse floor (0.546)')
    ax2.set_xticks(xb)
    ax2.set_xticklabels(conds, fontsize=6.4)
    ax2.set_ylabel('Balanced Accuracy')
    ax2.set_ylim(0.0, 0.96)
    ax2.set_title('(b) Naturalistic Source-IP ($N{=}9$, $\\mathrm{NMI}{=}0.620$)', pad=8)
    ax2.legend(loc='upper right', frameon=True, framealpha=0.94, fontsize=5.8, ncol=3)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, out_dir, 'fig3_heterogeneity_srcip')


def fig4_edge_root_mismatch(out_dir):
    """Fig. 4: (a) Edge-IIoTset N=10 IID FedSGD all-zero-trust & pre-ReLU cosine across root modes/sizes;
    (b) FedSGD vs fltrust-local E=1 remediation on N=10 IID & Dir(0.5) (Clean BA & All-Zero-Trust)."""
    c = pd.read_csv(LOGS / 'task4_edge_analysis' / 'task4_clean_runs.csv')

    configs = [
        ('Bal.\n100', 'balanced', 100, 'none'),
        ('Bal.\n250', 'balanced', 250, 'none'),
        ('Bal.\n500', 'balanced', 500, 'none'),
        ('Strat.\n100', 'stratified', 100, 'none'),
        ('Strat.\n250', 'stratified', 250, 'none'),
        ('Strat.\n500', 'stratified', 500, 'none'),
        ('St+CW\n100', 'stratified', 100, 'inverse'),
        ('St+CW\n500', 'stratified', 500, 'inverse'),
    ]
    all0_vals, cos_vals = [], []
    for _, rm, rs, cw in configs:
        sub = c[(c['algorithm'] == 'fltrust') & (c['N'] == 10) & (c['partition'] == 'iid') &
                (c['root_mode'] == rm) & (c['root_size'] == rs) & (c['class_weights'] == cw)]
        all0_vals.append(100.0 * sub['all0_frac'].mean())
        cos_vals.append(sub['hon_cos_med'].mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.90), gridspec_kw={'width_ratios': [1.08, 1.14]})

    x = np.arange(len(configs))
    cols = [C_VERM]*3 + [C_SKY]*3 + [C_GREEN]*2
    ax1.bar(x, all0_vals, width=0.58, color=cols, alpha=0.88, edgecolor='white', linewidth=0.4, label='All-Zero-Trust (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels([cfg[0] for cfg in configs], fontsize=6.1)
    ax1.set_ylabel('All-Zero-Trust Rounds (%)')
    ax1.set_ylim(0, 114)
    ax1.set_title('(a) Binary Edge-IIoTset ($N{=}10$ IID FedSGD)', pad=8, fontsize=7.6)

    ax1r = ax1.twinx()
    ax1r.spines['top'].set_visible(False)
    ax1r.grid(False)
    ax1r.axhline(0.0, color=C_DARK, linestyle=':', linewidth=0.8)
    ax1r.plot(x, cos_vals, '-o', color=C_DARK, linewidth=1.6, markersize=4.5, label='Pre-ReLU Median cos')
    ax1r.set_ylabel('Pre-ReLU Median Cosine')
    ax1r.set_ylim(-0.95, 0.72)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (b): FedSGD vs fltrust-local E=1 on N=10 IID (|D_0|=100) showing Clean BA & All-Zero-Trust
    p2_specs = [
        ('FedSGD\nBal.', 'fltrust', 'balanced', 'none'),
        ('FedSGD\nStrat.', 'fltrust', 'stratified', 'none'),
        ('FedSGD\nSt+CW', 'fltrust', 'stratified', 'inverse'),
        ('Local $E{=}1$\nBal.', 'fltrust-local', 'balanced', 'none'),
        ('Local $E{=}1$\nStrat.', 'fltrust-local', 'stratified', 'none'),
        ('Local $E{=}1$\nSt+CW', 'fltrust-local', 'stratified', 'inverse'),
    ]
    ba2, all0_2 = [], []
    for _, alg, rm, cw in p2_specs:
        sub = c[(c['algorithm'] == alg) & (c['N'] == 10) & (c['partition'] == 'iid') &
                (c['root_mode'] == rm) & (c['root_size'] == 100) & (c['class_weights'] == cw)]
        ba2.append(sub['ba'].mean())
        all0_2.append(100.0 * sub['all0_frac'].mean())

    x2 = np.arange(len(p2_specs))
    bcols = [C_VERM, C_SKY, C_GREEN, C_VERM, C_SKY, C_GREEN]
    ax2.bar(x2, ba2, width=0.58, color=bcols, alpha=0.88, edgecolor='white', linewidth=0.4)
    ax2.axhline(0.8166, color=C_DARK, linestyle='--', linewidth=0.95, alpha=0.85, label='BA-opt test lookup oracle (0.817)')
    ax2.axhline(0.7079, color=C_GREY, linestyle=':', linewidth=0.95, alpha=0.90, label='Acc-opt test lookup BA (0.708)')

    # Place BA cleanly clear of both oracle lines, and stagger (XX% 0-tr) inside bar bodies so zero collisions occur.
    ba_y_pos = [0.734, 0.652, 0.770, 0.660, 0.651, 0.768]
    ba_colors = [C_VERM, C_DARK, C_DARK, 'white', C_DARK, 'white']
    ztr_y_pos = [0.578, 0.506, 0.578, 0.506, 0.578, 0.506]
    for i, (bv, a0) in enumerate(zip(ba2, all0_2)):
        ax2.text(x2[i], ba_y_pos[i], f'{bv:.3f}', ha='center', va='bottom' if i < 3 else 'center',
                 fontsize=5.9, color=ba_colors[i], fontweight='bold' if i in (2, 5) else 'semibold')
        ax2.text(x2[i], ztr_y_pos[i], f'({a0:.0f}% 0-tr)', ha='center', va='center', fontsize=5.2,
                 color=C_VERM if a0 > 20 else C_DARK, fontweight='bold' if a0 > 20 else 'normal',
                 bbox=dict(boxstyle='round,pad=0.16', facecolor='white', edgecolor='none', alpha=0.92))

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in p2_specs], fontsize=6.0)
    ax2.set_ylabel('Clean Balanced Accuracy')
    ax2.set_ylim(0.45, 0.99)
    ax2.set_title('(b) Binary Edge-IIoTset: FedSGD vs. Local $E{=}1$', pad=8, fontsize=7.5)
    ax2.legend(loc='upper center', frameon=True, framealpha=0.95, fontsize=5.6, ncol=1)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir, 'fig4_edge_root_mismatch')


def fig5_disentanglement_adaptive(out_dir):
    """Fig. 5: (a) Block 7a weight-cap differentiation vs stateless fedavg-unif+adap1.5 on N=10 dir0.5;
    (b) Block 7b white-box adaptive attackers (mr-subclip & aab-a0.25, 0.0% clip rate) across all defenses."""
    c7 = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'clean_table.csv')
    a7 = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'attack_table.csv')
    b7 = pd.read_csv(LOGS / 'block7b_adaptive_analysis' / 'summary_table.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 3.60), gridspec_kw={'width_ratios': [1.02, 1.24]})

    arms7a = [
        ('RFFL+WC(1)+AC(1.5)', 'a:rffl+wcap1+adap1.5', C_BLUE),
        ('RFFL+WC(1.5)+AC(1.5)', 'b:rffl+wcap1.5+adap1.5', C_SKY),
        ('RFFL+WC(2)+AC(1.5)', 'c:rffl+wcap2+adap1.5', C_PURPLE),
        ('RFFL-Shared+WC(1)+AC(1.5)', 'e:rffl-agg+wc1+adap1.5', C_ORANGE),
        ('UA+AC ($\\lambda{=}1.5$)', 'd:fedavg-unif+adap1.5', C_GREEN),
    ]
    conds7a = ['Clean', 'MR $s{=}0.5$', 'SF $s{=}0.5$', 'MR $k{=}2$']
    x1 = np.arange(len(conds7a))
    bw1 = 0.155
    for i, (al, akey, col) in enumerate(arms7a):
        vals = [
            float(c7[(c7['part'] == 'N10_dir0.5') & (c7['arep'].isin(['0.95', '-'])) & (c7['arm'] == akey)]['ba'].iloc[0]),
            float(a7[(a7['part'] == 'N10_dir0.5') & (a7['cond'] == 'MR_s0.5') & (a7['arm'] == akey)]['ba'].iloc[0]),
            float(a7[(a7['part'] == 'N10_dir0.5') & (a7['cond'] == 'SF_s0.5') & (a7['arm'] == akey)]['ba'].iloc[0]),
            float(a7[(a7['part'] == 'N10_dir0.5') & (a7['cond'] == 'MR_k2_s0.5') & (a7['arm'] == akey)]['ba'].iloc[0]),
        ]
        ax1.bar(x1 + (i - 2) * bw1, vals, width=bw1, color=col, label=al, edgecolor='white', linewidth=0.35)
    ax1.axhline(0.7267, color=C_VERM, linestyle='--', linewidth=0.9, alpha=0.75)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(conds7a, fontsize=6.6)
    ax1.set_ylabel('Balanced Accuracy')
    ax1.set_ylim(0.70, 1.09)
    ax1.set_title('(a) Weight Cap, Shared Model & Uniform (Dir(0.5))', pad=10, fontsize=7.4)
    ax1.legend(loc='upper center', frameon=True, framealpha=0.95, fontsize=5.1, ncol=2)

    b7_arms = [
        ('RFFL\nBase', 'rffl-nodef', 'rffl-nodef'),
        ('RFFL\nAC(1.5)', 'rffl+adap1.5', 'rffl+adap1.5'),
        ('RFFL\nWC(1)', 'rffl+wcap1+adap1.5', 'rffl+wcap1+adap1.5'),
        ('RFFL\nWC(1.5)', 'rffl+wcap1.5+adap1.5', 'rffl+wcap1.5+adap1.5'),
        ('UA+AC', 'fedavg-unif+adap1.5', 'fedavg-unif+adap1.5'),
        ('FLTrust\nLoc E1', 'fltrust-local-E1', 'fltrust-local-E1'),
        ('Trim\nMean', 'trimmed-mean-tk1', 'trimmed-mean-tk2'),
        ('Multi\nKrum', 'multi-krum-f1', 'multi-krum-f2'),
    ]
    x2 = np.arange(len(b7_arms))
    bw2 = 0.19
    series_b7 = [
        ('ST-MR ($k{=}1$)', 'mr-subclip', 'ar0.95_k1', 1, C_BLUE),
        ('ST-MR ($k{=}2$)', 'mr-subclip', 'ar0.95_k2', 2, C_SKY),
        ('CPB 0.25 ($k{=}1$)', 'aab-a0.25', 'ar0.95_k1', 1, C_ORANGE),
        ('CPB 0.25 ($k{=}2$)', 'aab-a0.25', 'ar0.95_k2', 2, C_VERM),
    ]
    for j, (slab, atk, scen, k_idx, col) in enumerate(series_b7):
        vals = []
        for _, a1, a2 in b7_arms:
            ak = a1 if k_idx == 1 else a2
            vals.append(float(b7[(b7['attacker'] == atk) & (b7['scenario'] == scen) & (b7['arm'] == ak)]['ba'].iloc[0]))
        ax2.bar(x2 + (j - 1.5) * bw2, vals, width=bw2, color=col, label=slab, edgecolor='white', linewidth=0.35)
    ax2.axhline(0.7267, color=C_VERM, linestyle='--', linewidth=0.9, alpha=0.75)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([x[0] for x in b7_arms], fontsize=5.9)
    ax2.set_ylabel('Balanced Accuracy')
    ax2.set_ylim(0.70, 1.09)
    ax2.set_title('(b) White-Box Sub-Threshold Attacks (0.0% Clip)', pad=10, fontsize=7.4)
    ax2.legend(loc='upper center', frameon=True, framealpha=0.95, fontsize=5.8, ncol=2)

    fig.tight_layout(w_pad=1.9, rect=[0, 0, 1, 0.94])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'fig5_disentanglement_adaptive.pdf', bbox_inches='tight', pad_inches=0.22)
    fig.savefig(out_dir / 'fig5_disentanglement_adaptive.png', dpi=300, bbox_inches='tight', pad_inches=0.22)
    plt.close(fig)


def fig6_robust_misspecification(out_dir):
    """Fig. 6: (a) Budget misspecification (k_true=2 vs server f=1 / trim_k=1) vs budget-free methods;
    (b) Cluster-aware vs legacy i.i.d. 95% bootstrap CIs across 10 OOS MR configs."""
    ak6 = pd.read_csv(LOGS / 'block6_robust_comparison' / 'attack_table.csv')
    ms = pd.read_csv(LOGS / 'block6_robust_comparison' / 'misspec_table.csv')
    a7 = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'attack_table.csv')
    pl = pd.read_csv(LOGS / 'paired_defense_pooled_ci.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.85), gridspec_kw={'width_ratios': [1.12, 1.10]})

    tm_or = float(ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'trimmed-mean') & (ms['budget'].str.startswith('oracle'))]['att_ba'].iloc[0])
    tm_ms = float(ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'trimmed-mean') & (ms['budget'].str.startswith('misspec'))]['att_ba'].iloc[0])
    mk_or = float(ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'multi-krum') & (ms['budget'].str.startswith('oracle'))]['att_ba'].iloc[0])
    mk_ms = float(ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'multi-krum') & (ms['budget'].str.startswith('misspec'))]['att_ba'].iloc[0])
    fa_unif = float(a7[(a7['part'] == 'N10_dir0.5') & (a7['cond'] == 'MR_k2_s0.5') & (a7['arm'] == 'd:fedavg-unif+adap1.5')]['ba'].iloc[0])
    ft_e1 = float(ak6[(ak6['part'] == 'N10_dir0.5') & (ak6['attack'] == 'MR-k2') & (ak6['method'] == 'fltrust-loc-E1')]['att_ba'].iloc[0])
    rf_cb = float(ak6[(ak6['part'] == 'N10_dir0.5') & (ak6['attack'] == 'MR-k2') & (ak6['method'] == 'rffl+combo')]['att_ba'].iloc[0])
    rf_bs = float(ak6[(ak6['part'] == 'N10_dir0.5') & (ak6['attack'] == 'MR-k2') & (ak6['method'] == 'rffl')]['att_ba'].iloc[0])

    names = ['MK\n$f{=}2$', 'MK\n$f{=}1^*$', 'TM\n$k_t{=}2$', 'TM\n$k_t{=}1^*$',
             'UA+AC', 'FLTrust\nLoc E1', 'RFFL+\nWC+AC', 'RFFL\nBase']
    vals = [mk_or, mk_ms, tm_or, tm_ms, fa_unif, ft_e1, rf_cb, rf_bs]
    cols = [C_BLUE, C_VERM, C_SKY, C_ORANGE, C_GREEN, C_GREEN, C_PURPLE, C_GREY]
    x = np.arange(len(names))
    ax1.bar(x, vals, width=0.62, color=cols, edgecolor='white', linewidth=0.4)
    ax1.axhline(0.7267, color=C_VERM, linestyle='--', linewidth=1.0, label='Collapse floor (0.727)')
    ax1.text(1, mk_ms + 0.015, '5/5 col\n(-24.5%)', ha='center', va='bottom', fontsize=5.8, color=C_VERM, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88))
    ax1.text(7, rf_bs + 0.015, '4/5 col', ha='center', va='bottom', fontsize=5.8, color=C_VERM, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.88))
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.0)
    ax1.set_ylabel('Balanced Accuracy')
    ax1.set_ylim(0.55, 1.02)
    ax1.set_title('(a) $k{=}2/10$ MR: Oracle vs. Misspecified ($^*$)', pad=8, fontsize=7.6)
    ax1.legend(loc='lower right', frameon=True, framealpha=0.92, fontsize=6.1)

    sub = pl[pl['subset_id'] == 'non_collapsed_mr_oos'].copy()
    comps = ['combo_vs_baseline', 'combo_vs_wcap-1', 'combo_vs_adap-1.5']
    clabs = ['WC(1)+AC(1.5)\nvs. RFFL', 'WC(1)+AC(1.5)\nvs. WC(1)', 'WC(1)+AC(1.5)\nvs. AC(1.5)']
    y = np.arange(len(comps))
    ax2.axvline(0.0, color=C_DARK, linestyle=':', linewidth=1.0)
    for i, cmp in enumerate(comps):
        r = sub[sub['comparison'] == cmp].iloc[0]
        m = 100 * r['ba_mean']
        ax2.errorbar(m, i + 0.14, xerr=[[m - 100*r['ba_iid_ci_lo']], [100*r['ba_iid_ci_hi'] - m]],
                     fmt='s', color=C_GREY, markersize=4.5, elinewidth=1.4, capsize=3,
                     label='Legacy flat i.i.d. 95% CI' if i == 0 else None)
        ax2.errorbar(m, i - 0.14, xerr=[[m - 100*r['ba_cluster_ci_lo']], [100*r['ba_cluster_ci_hi'] - m]],
                     fmt='o', color=C_BLUE, markersize=5.0, elinewidth=1.8, capsize=3.5,
                     label='Cluster-aware 95% CI' if i == 0 else None)
    ax2.set_yticks(y)
    ax2.set_yticklabels(clabs, fontsize=6.3)
    ax2.invert_yaxis()
    ax2.set_xlabel(r'Pooled $\Delta$BA Across 10 OOS MR Configs (pp)')
    ax2.set_xlim(-1.2, 10.2)
    ax2.set_title('(b) Grouped Bootstrap CIs (10 OOS MR Configs)', pad=8, fontsize=7.4)
    ax2.legend(loc='lower right', frameon=True, framealpha=0.92, fontsize=6.1)

    fig.tight_layout(w_pad=2.1)
    save_fig(fig, out_dir, 'fig6_robust_misspecification')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(ROOT / 'manuscript' / 'figures'))
    args = ap.parse_args()
    out = Path(args.out_dir)
    fig1_self_reinforcement(out)
    fig2_protocol_harmonization(out)
    fig3_heterogeneity_srcip(out)
    fig4_edge_root_mismatch(out)
    fig5_disentanglement_adaptive(out)
    fig6_robust_misspecification(out)
    pdfs = sorted(out.glob('*.pdf'))
    print(f'Generated {len(pdfs)} polished IEEE TIFS figures (PDF + 300-DPI PNG) in {out}:')
    for p in pdfs:
        print(f'  {p.name:38s} ({p.stat().st_size / 1024:.1f} KB)')


if __name__ == '__main__':
    main()
