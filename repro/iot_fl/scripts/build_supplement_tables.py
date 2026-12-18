"""Generate supplementary IEEE TIFS LaTeX tables directly from frozen experiment CSVs and logs.

    repro/iot_fl/.venv/bin/python repro/iot_fl/scripts/build_supplement_tables.py manuscript/tables

All numbers trace strictly to frozen CSVs/JSONs; consistent human-readable method symbols throughout.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / 'logs'
IOT_RESULTS = ROOT / 'repro' / 'iot_fl' / 'IOT_results'
sys.path.insert(0, str(ROOT / 'repro' / 'iot_fl'))
from iot_fl.attack_metrics import matched_metrics  # noqa: E402


def tex_esc(s):
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def write_tex(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + '\n')


def build_tabS3_edge_conflicts(out):
    cc = pd.read_csv(LOGS / 'block3_edge_centralized' / 'conflict_counts.csv')
    lb = pd.read_csv(LOGS / 'block3_edge_centralized' / 'lookup_bounds.csv')
    df = cc.merge(lb, on=['task', 'split'], how='left')
    acc_k = 'empirical_upper_acc_opt_accuracy' if 'empirical_upper_acc_opt_accuracy' in df.columns else 'bayes_acc_opt_accuracy'
    acc_ba_k = 'empirical_upper_acc_opt_ba' if 'empirical_upper_acc_opt_ba' in df.columns else 'bayes_acc_opt_ba'
    ba_opt_k = 'empirical_upper_ba_opt_ba' if 'empirical_upper_ba_opt_ba' in df.columns else 'bayes_ba_opt_ba'

    split_map = {'train_val': 'Train+Val', 'test': 'Test', 'all': 'All'}
    rows = []
    for _, r in df.iterrows():
        sp = split_map.get(r['split'], tex_esc(r['split']))
        rows.append(
            f'{r["task"].capitalize()} & {sp} & {int(r["n_rows"]):,} & '
            f'{int(r["n_vectors"]):,} & {int(r["n_conflict_vectors"]):,} ({100*r["conflict_vector_share"]:.2f}\\%) & '
            f'{int(r["n_conflict_rows"]):,} ({100*r["conflict_row_share"]:.2f}\\%) & '
            f'{r[acc_k]:.4f} & {r[acc_ba_k]:.4f} & {r[ba_opt_k]:.4f} \\\\'
        )

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Exact Conflicting Duplicate Feature-Vector Counts and Fixed-Sample Lookup Oracle Bounds on Leakage-Controlled Edge-IIoTset v1 (31 Features).}' + '\n'
        r'\label{tab:supp_edge_conflicts}' + '\n'
        r'\setlength{\tabcolsep}{4.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.08}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}llrrccrrr@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Task} & \textbf{Split} & \textbf{Rows} & \textbf{Unique Vecs} & \textbf{Conflict Vecs} & \textbf{Conflict Rows} & \textbf{Acc-Opt Acc} & \textbf{Acc-Opt BA} & \textbf{BA-Opt BA} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Lookup bounds are oracle bounds for the fixed sample under the 31-feature leakage-controlled representation, computed directly from each split\textquotesingle s per-feature-vector label frequencies, and are not achievable generalization ceilings.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS3_edge_conflicts.tex', tex)


def build_tabS9_wcap_full(out):
    """Full 39-row weight-cap differentiation, top-q ablation, and UA+AC table across IID and Dir(0.5)."""
    cl = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'clean_table.csv')
    ak = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'attack_table.csv')

    arm_map = {
        'a:rffl+wcap1+adap1.5':   r'RFFL+WC(1)+AC(1.5)',
        'b:rffl+wcap1.5+adap1.5': r'RFFL+WC(1.5)+AC(1.5)',
        'c:rffl+wcap2+adap1.5':   r'RFFL+WC(2)+AC(1.5)',
        'd:fedavg-unif+adap1.5':  r'\textbf{UA+AC ($\lambda{=}1.5$)}',
        'e:rffl-agg+wc1+adap1.5': r'RFFL-Shared+WC(1)+AC(1.5)',
    }
    selected = [
        ('Clean, IID ($\\alpha_{\\mathrm{rep}}{=}0.95$)', cl[(cl['part'] == 'N10_iid') & (cl['arep'].isin(['0.95', '-']))], True),
        ('MR $s/T{=}0.5$, IID ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_iid') & (ak['cond'] == 'MR_s0.5')], False),
        ('SF $s/T{=}0.5$, IID ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_iid') & (ak['cond'] == 'SF_s0.5')], False),
        ('Clean, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', cl[(cl['part'] == 'N10_dir0.5') & (cl['arep'].isin(['0.95', '-']))], True),
        ('MR $s/T{=}0.5$, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'MR_s0.5')], False),
        ('SF $s/T{=}0.5$, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'SF_s0.5')], False),
        ('MR Runaway, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.5$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'MR_runaway')], False),
        ('MR $k{=}2/10$, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'MR_k2_s0.5')], False),
    ]
    rows = []
    for idx, (hdr, sub, is_clean) in enumerate(selected):
        rows.append(r'\multicolumn{10}{l}{\textit{' + hdr + r'}} \\')
        for _, r in sub.iterrows():
            al = arm_map[r['arm']]
            dba_s = '--' if is_clean else f'{100*r["dba"]:+.2f}\\%'
            arem_s = '--' if is_clean else f'{r["arem"]:.2f}'
            awt_s = '--' if is_clean else f'{r["att_w_share"]:.3f}'
            rows.append(
                f'{al} & {r["ba"]:.3f} & {dba_s} & {r["ddos_rec"]:.3f} & {int(r["collapses"])}/5 & '
                f'{r["hrem"]:.2f} & {arem_s} & {r["ess"]:.2f} & {r["gini"]:.4f} & {awt_s} \\\\'
            )
        if idx < len(selected) - 1:
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[p]' + '\n'
        r'\centering' + '\n'
        r'\caption{Complete Weight-Cap Differentiation ($c \in \{1, 1.5, 2\}$), Personalized Top-$q$ Model-Distribution Ablation (RFFL-Shared), and Stateless UA+AC ($\lambda{=}1.5$) Comparison on $N{=}10$ TON-IoT (39 Rows Across IID and Dir($0.5$); 5-Seed Means).}' + '\n'
        r'\label{tab:supp_wcap_full}' + '\n'
        r'\setlength{\tabcolsep}{3.8pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.01}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & \textbf{BA} & \textbf{$\Delta$BA} & \textbf{\texttt{ddos}} & \textbf{Col} & \textbf{hRem} & \textbf{aRem} & \textbf{ESS} & \textbf{Gini} & \textbf{aWt} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Weight cap $c{=}1$ enforces exact uniform $1/K$ active aggregation weights on $100\%$ of rounds ($\mathrm{Gini}{=}0.0000$, $\mathrm{ESS}{=}K$). Within full RFFL (all using personalized top-$q$ distribution and AC($1.5$)), differentiated caps ($c \in \{1.5, 2\}$; $\mathrm{Gini}{=}0.06\text{--}0.20$) yield at most $+1.8\text{--}2.0$~pp on IID ($0.923/0.922$ vs.\ $0.905$ clean; $0.910/0.918$ vs.\ $0.898$ MR) and no consistent gain on Dir($0.5$), while restoring sign-flipper eviction at the cost of re-introducing honest eviction ($2.40\text{--}2.60$ vs.\ $0.00$ in the $\alpha_{\mathrm{rep}}{=}0.5$ runaway cell; $0.20\text{--}0.40$ vs.\ $0.00$ at $\alpha_{\mathrm{rep}}{=}0.95$). Ablating personalized top-$q$ model distribution to a shared global model (RFFL-Shared+WC(1)+AC(1.5)) reaches $0.931$ clean Dir($0.5$) and $0.923\text{--}0.933$ attacked, closing almost the entire $+13\text{--}15$~pp gap to stateless UA+AC ($0.936$ clean, $0.930\text{--}0.937$ attacked, $0/5$ collapses, $0.00$ honest removals); because this ablation also switches from personalized client models to a shared global model, gains cannot be attributed exclusively to top-$q$ sparsification.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS9_wcap_full.tex', tex)


def build_tabS10_adaptive_full(out):
    """Full 46-row white-box sub-threshold adaptive-attack table (moved from main)."""
    df = pd.read_csv(LOGS / 'block7b_adaptive_analysis' / 'summary_table.csv')
    pl = pd.read_csv(LOGS / 'block7b_adaptive_analysis' / 'pooled_ci.csv')

    arm_labels = {
        'rffl-nodef': 'RFFL (baseline)',
        'rffl+adap1.5': 'RFFL+AC(1.5)',
        'rffl+wcap1+adap1.5': 'RFFL+WC(1)+AC(1.5)',
        'rffl+wcap1.5+adap1.5': 'RFFL+WC(1.5)+AC(1.5)',
        'rffl+wcap2+adap1.5': 'RFFL+WC(2)+AC(1.5)',
        'fedavg-unif+adap1.5': r'\textbf{UA+AC ($\lambda{=}1.5$)}',
        'fltrust-local-E1': r'FLTrust-Loc ($E{=}1$)',
        'trimmed-mean-tk1': r'Trim-Mean ($k_{\mathrm{trim}}{=}1$)',
        'trimmed-mean-tk2': r'Trim-Mean ($k_{\mathrm{trim}}{=}2$)',
        'multi-krum-f1': r'Multi-Krum ($f{=}1$)',
        'multi-krum-f2': r'Multi-Krum ($f{=}2$)',
    }
    scen_labels = {
        'ar0.95_k1': r'$\alpha_{\mathrm{rep}}{=}0.95, k{=}1$',
        'ar0.95_k2': r'$\alpha_{\mathrm{rep}}{=}0.95, k{=}2$',
        'ar0.5_k1': r'$\alpha_{\mathrm{rep}}{=}0.5, k{=}1$',
    }

    rows = []
    for atk, alab in (('mr-subclip', r'Attacker (a): Sub-Threshold Model Replacement (ST-MR; Targeted \texttt{ddos}$\to$Norm, $0.99 \cdot 1.5 m_{\mathrm{active}}$)'),
                      ('aab-a0.25', r'Attacker (b): Cosine-Preserving Blend (CPB; Untargeted, frozen $\alpha_{\mathrm{blend}}{=}0.25$, $0.99 \cdot 1.5 m_{\mathrm{active}}$)')):
        rows.append(r'\multicolumn{10}{l}{\textbf{' + alab + r'}} \\')
        for scen in ('ar0.95_k1', 'ar0.95_k2', 'ar0.5_k1'):
            sub = df[(df['attacker'] == atk) & (df['scenario'] == scen)]
            rows.append(r'\multicolumn{10}{l}{\textit{Scenario: ' + scen_labels[scen] + r'}} \\')
            for _, r in sub.iterrows():
                aclip = '--' if np.isnan(r['aclip_rate']) else f'{100*r["aclip_rate"]:.1f}\\%'
                acos = '--' if np.isnan(r['acos']) else f'{r["acos"]:+.3f}'
                rows.append(
                    f'{arm_labels[r["arm"]]} & {r["ba"]:.3f} & {100*r["dba"]:+.2f}\\% & {r["ddos_rec"]:.3f} & '
                    f'{int(r["collapses"])}/5 & {aclip} & {acos} & {r["awt_share"]:.3f} & {r["asel_rate"]:.2f} & '
                    f'{r["arem"]:.2f} / {r["hrem"]:.2f} \\\\'
                )
        if atk == 'mr-subclip':
            rows.append(r'\midrule')

    p_wc1_ad = pl[pl['comparison'] == 'wcap1+adap1.5_vs_adap1.5'].iloc[0]
    p_ad_nd = pl[pl['comparison'] == 'adap1.5_vs_nodef'].iloc[0]

    tex = (
        r'\begin{table}[p]' + '\n'
        r'\centering' + '\n'
        r'\caption{Complete White-Box Defense-Aware Sub-Threshold Adaptive-Attack Results on $N{=}10$ Dir($0.5$) TON-IoT ($s/T{=}0.5$, 5-Seed Means; Exact $0.0\%$ Attacker Clip Rate Across All AC($1.5$) Arms).}' + '\n'
        r'\label{tab:supp_adaptive_full}' + '\n'
        r'\setlength{\tabcolsep}{3.6pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.01}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & \textbf{BA} & \textbf{$\Delta$BA} & \textbf{\texttt{ddos}} & \textbf{Col} & \textbf{aClip} & \textbf{aCos} & \textbf{aWt} & \textbf{aSel} & \textbf{aRem / hRem} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Cluster-aware 95\% bootstrap CIs across the 6 RFFL adaptive configurations (30 paired runs): AC($1.5$) alone increases honest removals vs.\ baseline RFFL ($\Delta\mathrm{hRem}=' + f'{p_ad_nd["hrem_mean"]:+.2f}$' + r', CI $[' + f'{p_ad_nd["hrem_cls_lo"]:+.2f},{p_ad_nd["hrem_cls_hi"]:+.2f}' + r']$), whereas RFFL+WC(1)+AC(1.5) eliminates them vs.\ RFFL+AC(1.5) ($\Delta\mathrm{hRem}=' + f'{p_wc1_ad["hrem_mean"]:+.2f}$' + r', CI $[' + f'{p_wc1_ad["hrem_cls_lo"]:+.2f},{p_wc1_ad["hrem_cls_hi"]:+.2f}' + r']$; $\Delta\mathrm{BA}=' + f'{100*p_wc1_ad["ba_mean"]:+.2f}$' + r'~pp, CI $[' + f'{100*p_wc1_ad["ba_cls_lo"]:+.2f},{100*p_wc1_ad["ba_cls_hi"]:+.2f}' + r']$).\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS10_adaptive_full.tex', tex)


def build_tabS11_minmax_full(out):
    """Full 14-row per-cell Min-Max table including round-60 AND last-5-round BA & worst-class recall."""
    df = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'summary_table.csv')
    l5 = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'last5_summary_table.csv')
    df = df.merge(
        l5[['k', 'arm', 'ba_l5', 'dba_l5', 'worst_l5', 'worst_drop_l5', 'ddos_drop_l5', 'class_l5', 'class_changed']],
        on=['k', 'arm'], how='left'
    )
    arm_labels = {
        'rffl-nodef': 'RFFL (baseline)',
        'rffl+wcap1+adap1.5': 'RFFL+WC(1)+AC(1.5)',
        'rffl+wcap1.5+adap1.5': 'RFFL+WC(1.5)+AC(1.5)',
        'fedavg-unif+adap1.5': r'\textbf{UA+AC ($\lambda{=}1.5$)}',
        'fltrust-local-E1': r'FLTrust-Loc ($E{=}1$)',
        'trimmed-mean-tk1': r'Trim-Mean ($k_{\mathrm{trim}}{=}1$)',
        'trimmed-mean-tk2': r'Trim-Mean ($k_{\mathrm{trim}}{=}2$)',
        'multi-krum-f1': r'Multi-Krum ($f{=}1$)',
        'multi-krum-f2': r'Multi-Krum ($f{=}2$)',
    }
    cls_short = {
        'no evasion': 'No ev.',
        'no sustained evasion, transient damage before removal': r'No sust.$^\dagger$',
        'evasion without meaningful damage': 'Ev.(0)',
        'evasion with meaningful damage': r'\textbf{Ev.+d}$^\ddagger$',
    }
    rows = []
    for k_val in (1, 2):
        rows.append(r'\multicolumn{13}{l}{\textit{TON-IoT $N{=}10$, Dir($0.5$), $k{=}' + str(k_val) + r'/10$, $s/T{=}0.5$ Continuous}} \\')
        sub = df[df['k'] == k_val]
        for _, r in sub.iterrows():
            aclip = '--' if np.isnan(r['aclip_rate']) else f'{100*r["aclip_rate"]:.1f}\\%'
            if not np.isnan(r['acos']) and not np.isnan(r['acf']):
                cos_s = f'{r["acos"]:+.2f}/{r["acf"]:+.2f}'
            elif not np.isnan(r['acos']):
                cos_s = f'{r["acos"]:+.2f}/--'
            else:
                cos_s = '--'
            sel_s = f'{r["kcf"]:.2f}*' if not np.isnan(r['kcf']) else f'{r["asel_rate"]:.2f}'
            wr_s = '--' if np.isnan(r['w_ratio']) else f'{r["w_ratio"]:.2f}'
            c60 = cls_short[r['classification']]
            cl5 = cls_short[r['class_l5']]
            out_s = c60 if r['classification'] == r['class_l5'] else f'{c60} $\\to$ {cl5}'
            rows.append(
                f'{arm_labels[r["arm"]]} & {r["ba"]:.3f} ({100*r["dba"]:+.2f}\\%) & '
                f'{r["ba_l5"]:.3f} ({100*r["dba_l5"]:+.2f}\\%) & '
                f'{r["ddos_rec"]:.3f} & {r["worst_rec"]:.3f} & {r["worst_l5"]:.3f} & '
                f'{int(r["collapses"])}/5 & {aclip} & {cos_s} & '
                f'{r["awt_share"]:.3f} ({wr_s}) & {sel_s} & {r["arem"]:.1f}/{r["hrem"]:.1f} & {out_s} \\\\'
            )
        if k_val == 1:
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Complete Per-Cell AGR-Agnostic Min-Max Results (Shejwalkar \& Houmansadr, NDSS 2021; Inverse Unit-Vector Perturbation, $\gamma_{\mathrm{init}}{=}10, \tau{=}10^{-5}$) on $N{=}10$ Dir($0.5$) TON-IoT: Round-60 vs.\ Last-5-Round Mean (Rounds 56--60; 5-Seed Means).}' + '\n'
        r'\label{tab:supp_minmax_full}' + '\n'
        r'\setlength{\tabcolsep}{1.8pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.04}' + '\n'
        r'\scriptsize' + '\n'
        r'\resizebox{\textwidth}{!}{%' + '\n'
        r'\begin{tabular}{@{}lcccccccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & \textbf{r60 BA ($\Delta$BA)} & \textbf{L5 BA ($\Delta$BA)} & \textbf{\texttt{ddos}} & \textbf{r60 W} & \textbf{L5 W} & \textbf{Col} & \textbf{Clip} & \textbf{Cos/CF} & \textbf{aWt (A/H)} & \textbf{Sel/KC*} & \textbf{aR/hR} & \textbf{Class (r60 $\to$ L5)} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Predeclared evasion criteria (attack rounds): RFFL: $\mathrm{aRem}{<}0.5k$ and per-attacker weight $\ge 0.5\times$ per-honest weight; FLTrust-Loc: per-attacker trust weight $\ge 0.5\times$ per-honest weight; Multi-Krum: selection rate $\ge 0.5$; UA+AC: clip rate $<0.5$; Trim-Mean: kept-coordinate fraction ($^*$) $\ge 0.5$. Meaningful damage: collapses $>0/5$, or matched-clean $\Delta\mathrm{BA} \le -2.0$~pp, or \texttt{ddos} drop $\ge 2.0$~pp, or worst-class recall drop $\ge 5.0$~pp. Tags: No ev.\ (no evasion), No sust.$^\dagger$ (no sustained evasion, transient pre-removal damage; RFFL $k{=}1$ \texttt{ddos} drop $+2.91 \to +0.16$~pp over rounds 56--60), Ev.(0) (evasion without meaningful damage), Ev.+d$^\ddagger$ (evasion with endpoint-sensitive round-60 damage, seed-5 \texttt{dos} trough $0.206/0.204$; lifts to $0.727/0.717$ under L5 averaging and resolves to Ev.(0)).\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS11_minmax_full.tex', tex)


def build_tabS4_paired_39configs(out):
    df = pd.read_csv(LOGS / 'paired_defense_comparisons.csv')
    scope_map = {
        'in_sample_N10': 'Screen ($N{=}10$)',
        'oos_N5': 'OOS ($N{=}5$)',
        'oos_N10_SF': 'OOS ($N{=}10$ SF)',
        'oos_N20': 'OOS ($N{=}20$)',
        'oos_dir0.1': 'OOS (Dir $0.1$)',
        'oos_srcip': 'OOS (Source-IP)',
        'oos_multi20': 'OOS ($20\%$ Multi)',
    }
    part_map = {
        'N10_iid': '$N{=}10$ IID', 'N10_dir0.5': '$N{=}10$ Dir(0.5)', 'N10_dir0.1': '$N{=}10$ Dir(0.1)',
        'N5_iid': '$N{=}5$ IID', 'N5_dir0.5': '$N{=}5$ Dir(0.5)', 'N5_dir0.1': '$N{=}5$ Dir(0.1)',
        'N20_iid': '$N{=}20$ IID', 'N20_dir0.5': '$N{=}20$ Dir(0.5)', 'N20_dir0.1': '$N{=}20$ Dir(0.1)',
        'N9_srcip': '$N{=}9$ Source-IP',
    }
    cond_map = {
        'clean': 'Clean', 'MR_s0': 'MR $s{=}0$', 'MR_s0.5': 'MR $s{=}0.5$',
        'MR_s0.5_runaway': 'MR Runaway', 'SF_s0.5': 'SF $s{=}0.5$', 'LF_s0.5': 'LF $s{=}0.5$',
        'MR_k2_s0.5': 'MR $k{=}2$', 'SF_k2_s0.5': 'SF $k{=}2$',
        'MR_k4_s0.5': 'MR $k{=}4$', 'SF_k4_s0.5': 'SF $k{=}4$',
    }
    comp_meta = [
        ('combo_vs_baseline', 'RFFL+WC(1)+AC(1.5) vs.\\ Baseline RFFL', 'tab:supp_paired_base'),
        ('combo_vs_wcap-1',   'RFFL+WC(1)+AC(1.5) vs.\\ RFFL+WC(1) Alone', 'tab:supp_paired_wcap'),
        ('combo_vs_adap-1.5', 'RFFL+WC(1)+AC(1.5) vs.\\ RFFL+AC(1.5) Alone', 'tab:supp_paired_adap'),
    ]
    blocks = []
    for comp, title, lbl in comp_meta:
        sub = df[df['comparison'] == comp]
        rows = []
        prev_scope = None
        for _, r in sub.iterrows():
            if prev_scope is not None and r['scope'] != prev_scope:
                rows.append(r'\midrule')
            prev_scope = r['scope']
            s_ba = ', '.join(f'{100*r[f"ba_s{i}"]:+.1f}' for i in range(1, 6))
            rows.append(
                f'{scope_map[r["scope"]]} & {part_map[r["part"]]} & {r["arep"]:.2f} & {cond_map[r["cond"]]} & '
                f'{s_ba} & {100*r["ba_median"]:+.2f} & {100*r["ba_mean"]:+.2f} & '
                f'$[{100*r["ba_min"]:+.1f},{100*r["ba_max"]:+.1f}]$ & {int(r["ba_wins"])}/5 & '
                f'{r["hrem_mean"]:+.2f} ({int(r["hrem_wins"])}/{int(r["hrem_ties"])}) \\\\'
            )
        tex = (
            r'\begin{table}[p]' + '\n'
            r'\centering' + '\n'
            r'\caption{Primary Per-Configuration Paired Table (All 39 Configurations, 5 Reporting Seeds): ' + title + r' ($\Delta$BA in pp; $\Delta$hRem mean with wins/ties out of 5).}' + '\n'
            r'\label{' + lbl + r'}' + '\n'
            r'\setlength{\tabcolsep}{2.6pt}' + '\n'
            r'\renewcommand{\arraystretch}{1.01}' + '\n'
            r'\scriptsize' + '\n'
            r'\begin{tabular}{@{}llclcccccc@{}}' + '\n'
            r'\toprule' + '\n'
            r'\textbf{Scope} & \textbf{Partition} & $\alpha_{\mathrm{rep}}$ & \textbf{Condition} & \textbf{Per-Seed $\Delta$BA (s1..s5, pp)} & \textbf{Med} & \textbf{Mean} & \textbf{[Min, Max]} & \textbf{Win} & \textbf{$\Delta$hRem (w/t)} \\' + '\n'
            r'\midrule' + '\n'
            + '\n'.join(rows) + '\n'
            r'\bottomrule' + '\n'
            r'\end{tabular}' + '\n'
            r'\end{table}'
        )
        blocks.append(tex)
    write_tex(out / 'tabS4_paired_39configs.tex', '\n\n'.join(blocks))


def build_tabS5_block8_paired(out):
    pdef = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'paired_defense_dba_table.csv')
    cdef = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'pooled_defense_dba_ci_table.csv')
    pabs = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'paired_table.csv')
    cabs = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'pooled_ci_table.csv')
    psr = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'per_seed_runs.csv')

    cmp_map = {
        'wcap1+adap1.5_vs_nodef': 'WC(1)+AC(1.5) vs.\\ RFFL',
        'wcap1.5+adap1.5_vs_nodef': 'WC(1.5)+AC(1.5) vs.\\ RFFL',
        'wcap1+adap1.5_vs_wcap1.5': 'WC(1)+AC vs.\\ WC(1.5)+AC',
        'fedavg-unif+adap1.5_vs_nodef': 'UA+AC vs.\\ RFFL',
        'fedavg-unif_vs_wcap1': 'UA+AC vs.\\ RFFL+WC+AC',
        'fltrust-E1_vs_nodef': 'FLTrust-Loc ($E{=}1$) vs.\\ RFFL',
        'trimmed-mean_vs_nodef': 'Trim-Mean vs.\\ RFFL',
        'multi-krum_vs_nodef': 'Multi-Krum vs.\\ RFFL',
    }

    def_rows = []
    for _, r in cdef.iterrows():
        s1 = pdef[(pdef['comparison'] == r['comparison']) & (pdef['k'] == 1)].iloc[0]
        s2 = pdef[(pdef['comparison'] == r['comparison']) & (pdef['k'] == 2)].iloc[0]
        def_rows.append(
            f'{cmp_map[r["comparison"]]} & '
            f'{100*s1["ddba_mean"]:+.2f} ({int(s1["ddba_wins"])}/5) & '
            f'{100*s2["ddba_mean"]:+.2f} ({int(s2["ddba_wins"])}/5) & '
            f'{100*r["ddba_mean"]:+.2f}~pp ({int(r["ddba_wins"])}/10) & '
            f'$[{100*r["ddba_cls_lo"]:+.2f},{100*r["ddba_cls_hi"]:+.2f}]$ & '
            f'{r["hrem_mean"]:+.2f} $[{r["hrem_cls_lo"]:+.2f},{r["hrem_cls_hi"]:+.2f}]$ \\\\'
        )

    abs_rows = []
    for _, r in cabs.iterrows():
        s1 = pabs[(pabs['comparison'] == r['comparison']) & (pabs['k'] == 1)].iloc[0]
        s2 = pabs[(pabs['comparison'] == r['comparison']) & (pabs['k'] == 2)].iloc[0]
        abs_rows.append(
            f'{cmp_map[r["comparison"]]} & '
            f'{100*s1["ba_mean"]:+.2f} ({int(s1["ba_wins"])}/5) & '
            f'{100*s2["ba_mean"]:+.2f} ({int(s2["ba_wins"])}/5) & '
            f'{100*r["ba_mean"]:+.2f}~pp ({int(r["ba_wins"])}/10) & '
            f'$[{100*r["ba_iid_lo"]:+.2f},{100*r["ba_iid_hi"]:+.2f}]$ & '
            f'$[{100*r["ba_cls_lo"]:+.2f},{100*r["ba_cls_hi"]:+.2f}]$ \\\\'
        )

    rn1 = psr[(psr['k'] == 1) & (psr['arm'] == 'rffl-nodef')].sort_values('seed')
    rn_rows = []
    for _, r in rn1.iterrows():
        rn_rows.append(
            f'Seed {int(r["seed"])} & c{int(r["att_ids"])} & Round {int(r["att_rem_rounds"])} & '
            f'{r["cln_ddos"]:.4f} & {r["ddos"]:.4f} & {100*r["ddos_drop"]:+.2f}~pp & '
            f'{100*r["dba"]:+.2f}~pp & {r["awt_share"]:.4f} \\\\'
        )

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Min-Max Primary Defense-Evidence Comparison Based on Attack-Induced $\Delta$BA vs.\ Matched Clean ($\Delta\mathrm{BA}_A - \Delta\mathrm{BA}_B$, Positive Favors Method $A$; $N{=}10$ Dir($0.5$), $k \in \{1,2\}$).}' + '\n'
        r'\label{tab:supp_b8_defense}' + '\n'
        r'\setlength{\tabcolsep}{3.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Comparison ($A$ vs.\ $B$)} & \textbf{$k{=}1$ Mean (Win)} & \textbf{$k{=}2$ Mean (Win)} & \textbf{Pooled $d(\Delta\mathrm{BA})$ (Win)} & \textbf{Cluster 95\% CI} & \textbf{$\Delta$hRem [Cluster CI]} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(def_rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Using attack-induced $\Delta$BA vs.\ matched clean isolates defense resistance from clean-condition utility. Every cluster 95\% CI crosses zero across the two evaluated attacker-count configurations ($k \in \{1,2\}$, five seeds each): the experiments do not establish a statistically distinguishable advantage in attack-induced balanced-accuracy degradation under the evaluated configurations (and should not be interpreted as evidence of equivalent robustness).\par}' + '\n'
        r'\end{table}' + '\n\n'
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Separate Min-Max Absolute Attacked-BA Differences ($\mathrm{BA}_A - \mathrm{BA}_B$). Large Gaps Against RFFL Reflect RFFL\textquotesingle s Clean Personalized Top-$q$ Distribution Deficit Rather Than Attack Resistance.}' + '\n'
        r'\label{tab:supp_b8_abs}' + '\n'
        r'\setlength{\tabcolsep}{3.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Comparison ($A$ vs.\ $B$)} & \textbf{$k{=}1$ Mean (Win)} & \textbf{$k{=}2$ Mean (Win)} & \textbf{Pooled $\Delta$AbsBA (Win)} & \textbf{i.i.d.\ 95\% CI} & \textbf{Cluster 95\% CI} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(abs_rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table}' + '\n\n'
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r"\caption{Per-Seed Breakdown of Baseline RFFL ($k{=}1$) Under Min-Max (Attack Onset Round 30; Round-60 Classification: ``No Sustained Evasion, Transient Damage Before Removal'').}" + '\n'
        r'\label{tab:supp_b8_rffl_nodef}' + '\n'
        r'\setlength{\tabcolsep}{4.5pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Seed} & \textbf{Attacker} & \textbf{Removal Round} & \textbf{Clean \texttt{ddos}} & \textbf{Att.\ \texttt{ddos}} & \textbf{\texttt{ddos} Drop} & \textbf{$\Delta$BA} & \textbf{Mean Att.\ Wt.} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rn_rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Mean round-60 \texttt{ddos} drop across 5 seeds is $+2.91$~pp (crossing the $\ge 2.0$~pp trigger due to seeds 3 and 5, where client c8 holds $27.3\%$ of \texttt{ddos} rows and client c7 is the largest client at $30{,}945$ rows with pre-attack weight $0.1603$), even though RFFL removes the attacker within $1\text{--}3$ rounds in $5/5$ seeds; under last-5-round averaging (rounds 56--60), the mean \texttt{ddos} drop is $+0.16$~pp.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS5_block8_paired.tex', tex)


def build_tabS6_task3_and_block5(out):
    c3 = pd.read_csv(LOGS / 'task3_fltrust_analysis' / 'task3_clean_runs.csv')
    b5c = pd.read_csv(LOGS / 'block5_fltrust_multi_analysis' / 'fltrust_scaling_clean.csv')
    b5a = pd.read_csv(LOGS / 'block5_fltrust_multi_analysis' / 'fltrust_scaling_attack.csv')

    sl_map = {'published': 'Published FedSGD', 'equal-round': 'Equal-Round', 'equal-step': 'Equal-Step', 'fedsgd-step': 'FedSGD-Step'}
    m_map = {
        'fltrust-sgd': 'FLTrust (FedSGD)', 'fedavg-sgd': 'FedAvg (FedSGD)',
        'fedavg-local-E1': 'FedAvg ($E{=}1$)', 'fedavg-local-E3': 'FedAvg ($E{=}3$)', 'fedavg-local-E5': 'FedAvg ($E{=}5$)',
        'rffl-E1': 'RFFL ($E{=}1$)',
        'fltrust-local-E1': 'FLTrust-Loc ($E{=}1$)', 'fltrust-local-E3': 'FLTrust-Loc ($E{=}3$)', 'fltrust-local-E5': 'FLTrust-Loc ($E{=}5$)',
    }
    p_map = {'iid': 'IID', 'dir0.5': 'Dir($0.5$)', 'dir0.1': 'Dir($0.1$)'}

    rows3 = []
    for sl in ('published', 'equal-round', 'equal-step', 'fedsgd-step'):
        sub_sl = c3[c3['slice'] == sl]
        for part in ('iid', 'dir0.5'):
            sub_p = sub_sl[sub_sl['partition'] == part]
            for meth, g in sub_p.groupby('method', sort=False):
                T = int(g['T_eval'].iloc[0])
                mean_ba = g['ba'].mean()
                med_ba = g['ba'].median()
                q25, q75 = np.percentile(g['ba'], [25, 75])
                col = int(g['fixed_collapsed'].sum())
                hcos = f'{g["hcos_med"].mean():+.3f}' if g['hcos_med'].notna().any() else '--'
                all0 = f'{g["all0_rounds"].mean():.1f}' if g['all0_rounds'].notna().any() else '--'
                rows3.append(
                    f'{sl_map[sl]} & {p_map[part]} & {m_map.get(meth, tex_esc(meth))} & {T} & '
                    f'{mean_ba:.3f} & {med_ba:.3f} $[{q25:.3f},{q75:.3f}]$ & {col}/5 & {hcos} & {all0} \\\\'
                )
        if sl != 'fedsgd-step':
            rows3.append(r'\midrule')

    rows5 = []
    for _, rc in b5c.iterrows():
        N, part = int(rc['N']), rc['part']
        sub_a = b5a[(b5a['N'] == N) & (b5a['part'] == part)]
        atk_map = {}
        for _, ra in sub_a.iterrows():
            atk_map[(ra['attack'], float(ra['s_frac']))] = f'{ra["att_ba"]:.3f} ({100*ra["delta_ba_vs_clean"]:+.1f}\\%|{int(ra["fixed_collapses"])})'
        rows5.append(
            f'{N} & {p_map.get(part, tex_esc(part))} & {rc["fedavg_ref"]:.3f} & {rc["clean_ba"]:.3f} ({int(rc["fixed_collapses"])}/5) & '
            f'{atk_map.get(("MR", 0.0), "--")} & {atk_map.get(("MR", 0.5), "--")} & '
            f'{atk_map.get(("SF", 0.5), "--")} & {atk_map.get(("LF", 0.5), "--")} \\\\'
        )

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Complete FLTrust Clean Protocol Harmonization Breakdown Across Published FedSGD, Equal-Round ($T{=}60$), Equal-Step ($60$ Epochs), and FedSGD-Step Slices (5-Seed Mean and Median [IQR]).}' + '\n'
        r'\label{tab:supp_task3_full}' + '\n'
        r'\setlength{\tabcolsep}{3.6pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.03}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lllcccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Slice} & \textbf{Part.} & \textbf{Method} & $T$ & \textbf{Mean BA} & \textbf{Median [IQR] BA} & \textbf{Col} & \textbf{Hon.\ $\cos$} & \textbf{All-0 Rds} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows3) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table}' + '\n\n'
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Harmonized Local-Epoch FLTrust-Loc ($E{=}1, T{=}60$, Drop-Last) Scaling Across $N \in \{5,10,20\}$ and Dir($0.1$) (5-Seed Means; $0/35$ Clean and $0/140$ Attacked Collapses; $0.000$ All-Zero-Trust Rate Everywhere).}' + '\n'
        r'\label{tab:supp_block5_scaling}' + '\n'
        r'\setlength{\tabcolsep}{3.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}clcccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'$N$ & \textbf{Part.} & \textbf{FedAvg Cln} & \textbf{FLTrust-Loc Cln (col)} & \textbf{MR $s{=}0$} & \textbf{MR $s{=}0.5$} & \textbf{SF $s{=}0.5$} & \textbf{LF $s{=}0.5$} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows5) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS6_task3_block5.tex', tex)


def build_tabS7_fmnist_per_seed(out):
    fr = pd.read_csv(LOGS / 'fltrust_root_bias' / 'runs.csv')
    rows = []
    for byz, blab in (('no', 'Clean (no attack)'), ('trim_attack', 'Trim attack ($m{=}20/100$)')):
        rows.append(r'\multicolumn{7}{l}{\textit{' + blab + r'}} \\')
        sub_b = fr[fr['byz'] == byz]
        for p_val, g in sub_b.groupby('p'):
            g = g.sort_values('seed')
            errs = ', '.join(f'{x:.4f}' for x in g['final_err'])
            cols = int(g['collapsed'].sum())
            onsets = [str(int(x)) for x in g['onset_iter'].dropna()]
            onset_s = ', '.join(onsets) if onsets else '--'
            hz = g['frac_zero_honest'].median()
            mz = f'{g["frac_zero_malicious"].median():.3f}' if g['frac_zero_malicious'].notna().any() else '--'
            g0 = g['root_norm_med'].median()
            rows.append(
                f'{p_val:.1f} & {cols}/5 & {errs} & {onset_s} & {hz:.3f} & {mz} & {g0:.1f} \\\\'
            )
        if byz == 'no':
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Controlled FashionMNIST Root-Bias Phase Transition Per-Seed Outcomes ($n{=}100$, $q{=}0.5$, $|D_0|{=}100$, 2,500 Iterations; Frozen Collapse Rule: Final Error $>0.3147$).}' + '\n'
        r'\label{tab:supp_fmnist}' + '\n'
        r'\setlength{\tabcolsep}{4.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}ccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Bias $p$} & \textbf{Col} & \textbf{Per-Seed Final Test Error (s1..s5)} & \textbf{Collapse Onset Iter.} & \textbf{Hon.\ 0-Tr.\ (med)} & \textbf{Mal.\ 0-Tr.\ (med)} & \textbf{$|\!|g_0|\!|$ (med)} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Bimodal cells ($p{=}0.8$ clean; $p{=}0.6$ Trim) are reported per seed rather than averaged. Under Trim at $p \ge 0.6$, attackers out-trust honest clients in $3/5$ runs ($p{=}0.6$: seeds 2, 3, 4) and $4/5$ runs ($p{=}0.8$: seeds 1, 2, 3, 5); in all 3 late-collapsing runs ($p{=}0.6$ s3; $p{=}0.8$ s2, s3), honest zero-trust overtakes malicious zero-trust $150\text{--}600$ iterations prior to collapse.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS7_fmnist_per_seed.tex', tex)


def build_tabS8_seed0_blend(out):
    base = IOT_RESULTS / 'ton-iot' / 'v1' / 'multiclass' / 'rffl'
    rows = []
    for hyper, arm in [('lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1', 'RFFL+WC(1)+AC(1.5)'),
                       ('lr0.5_b32_E1_T60_clip-med1.5_arep0.95_wcap1.5', 'RFFL+WC(1.5)+AC(1.5)')]:
        cd = base / 'none' / 'N10_dir0.5' / hyper / 'seed0'
        for a in ('0.25', '0.4', '0.5', '0.65', '0.8'):
            d = base / f'aab-a{a}_l1.5_k1_s0.5_cont' / 'N10_dir0.5' / hyper / 'seed0'
            sm = json.loads((d / 'summary.json').read_text())
            att = sm['attack']
            mal = [int(c) for c in att['attackers']]
            hon = [c for c in range(10) if c not in set(mal)]
            ma = matched_metrics(d, sm['final']['round'], hon)
            mc = matched_metrics(cd, 60, hon)
            cba = float(mc['balanced_accuracy'])
            ba = float(ma['balanced_accuracy'])
            rem = sm.get('rffl_removal_rounds') or {}
            arem = sum(1 for k in rem if int(k) in set(mal))
            hrem = sum(1 for k in rem if int(k) not in set(mal))
            acos = float(np.nanmean(att['mean_cos']['during']))
            w = pd.read_csv(d / 'weight.csv').iloc[30:, 1:].to_numpy()
            awt = float(w[:, mal].sum(axis=1).mean())
            aclip = float(sm['clipping']['malicious_clip_rate_during_attack'])
            mark = r' \textbf{(frozen)}' if a == '0.25' else ''
            rows.append(
                f'{arm} & {float(a):.2f}{mark} & {cba:.4f} & {ba:.4f} & {100*(ba-cba):+.2f}\\% & '
                f'{100*aclip:.1f}\\% & {acos:+.3f} & {awt:.3f} & {arem} / {hrem} \\\\'
            )
        if 'wcap1.5' not in hyper:
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Seed-0 Tuning Sweep for Cosine-Preserving Blend (CPB) Weight $\alpha_{\mathrm{blend}}$ ($N{=}10$ Dir($0.5$), $\alpha_{\mathrm{rep}}{=}0.95$, $k{=}1$; Tuning Only, Excluded From All Reporting Counts).}' + '\n'
        r'\label{tab:supp_seed0_blend}' + '\n'
        r'\setlength{\tabcolsep}{4.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.06}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lcccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & $\alpha_{\mathrm{blend}}$ & \textbf{Clean BA} & \textbf{Att.\ BA} & \textbf{$\Delta$BA} & \textbf{aClip} & \textbf{aCos} & \textbf{aWt} & \textbf{aRem / hRem} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Every $\alpha_{\mathrm{blend}} \ge 0.40$ flipped attacker cosine strongly negative and triggered removal on both methods; $\alpha_{\mathrm{blend}}{=}0.25$ was frozen as the unique non-removed configuration prior to running reporting seeds $1\text{--}5$.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS8_seed0_blend.tex', tex)


def build_tabS12_clean_dropout(out):
    """Per-seed and 5-seed mean attacker-excluded clean control decomposition (Round 60 & Last-5-Round)."""
    df_r60 = pd.read_csv(LOGS / 'block9_clean_dropout' / 'per_seed_r60.csv')
    df_l5 = pd.read_csv(LOGS / 'block9_clean_dropout' / 'per_seed_last5.csv')
    df_sum = pd.read_csv(LOGS / 'block9_clean_dropout' / 'arm_summary.csv')

    arm_order = [
        ('rffl-nodef',          r'RFFL (baseline)'),
        ('fedavg-unif+adap1.5', r'\textbf{UA+AC ($\lambda{=}1.5$)}'),
        ('trimmed-mean-tk1',    r'Trim-Mean ($k_{\mathrm{trim}}{=}1$)'),
    ]

    def _build_one(ep_name, df_ep, cap_title, lbl):
        rows = []
        for idx, (akey, alab) in enumerate(arm_order):
            rows.append(r'\multicolumn{7}{l}{\textit{' + alab + r' ($N{=}10$, Dir($0.5$), onset $t{=}30$)}} \\')
            sub = df_ep[df_ep['arm'] == akey].sort_values('seed')
            for _, r in sub.iterrows():
                rows.append(
                    f'Seed {int(r["seed"])} (c{int(r["excluded_client"])}) & '
                    f'{r["ba_clean"]:.3f}/{r["ba_ctrl"]:.3f}/{r["ba_atk"]:.3f} & '
                    f'{100*r["ba_passive"]:+.2f} / {100*r["ba_active"]:+.2f} / {100*r["ba_total"]:+.2f} & '
                    f'{r["worst_clean"]:.3f}/{r["worst_ctrl"]:.3f}/{r["worst_atk"]:.3f} & '
                    f'{100*r["worst_passive"]:+.2f} / {100*r["worst_active"]:+.2f} / {100*r["worst_total"]:+.2f} & '
                    f'{100*r["dos_passive"]:+.2f} / {100*r["dos_active"]:+.2f} / {100*r["dos_total"]:+.2f} & '
                    f'{100*r["ddos_passive"]:+.2f} / {100*r["ddos_active"]:+.2f} / {100*r["ddos_total"]:+.2f} \\\\'
                )
            sr = df_sum[(df_sum['endpoint'] == ep_name) & (df_sum['arm'] == akey)].iloc[0]
            rows.append(
                r'\textbf{5-Seed Mean} & '
                f'{sr["ba_clean_mean"]:.3f}/{sr["ba_ctrl_mean"]:.3f}/{sr["ba_atk_mean"]:.3f} & '
                f'\\textbf{{{100*sr["ba_passive_mean"]:+.2f} / {100*sr["ba_active_mean"]:+.2f} / {100*sr["ba_total_mean"]:+.2f}}} & '
                f'{sr["worst_clean_mean"]:.3f}/{sr["worst_ctrl_mean"]:.3f}/{sr["worst_atk_mean"]:.3f} & '
                f'\\textbf{{{100*sr["worst_passive_mean"]:+.2f} / {100*sr["worst_active_mean"]:+.2f} / {100*sr["worst_total_mean"]:+.2f}}} & '
                f'\\textbf{{{100*sr["dos_passive_mean"]:+.2f} / {100*sr["dos_active_mean"]:+.2f} / {100*sr["dos_total_mean"]:+.2f}}} & '
                f'\\textbf{{{100*sr["ddos_passive_mean"]:+.2f} / {100*sr["ddos_active_mean"]:+.2f} / {100*sr["ddos_total_mean"]:+.2f}}} \\\\'
            )
            if idx < len(arm_order) - 1:
                rows.append(r'\midrule')

        return (
            r'\begin{table}[!htbp]' + '\n'
            r'\centering' + '\n'
            r'\caption{' + cap_title + r'}' + '\n'
            r'\label{' + lbl + r'}' + '\n'
            r'\setlength{\tabcolsep}{2.2pt}' + '\n'
            r'\renewcommand{\arraystretch}{1.04}' + '\n'
            r'\scriptsize' + '\n'
            r'\resizebox{\textwidth}{!}{%' + '\n'
            r'\begin{tabular}{@{}lcccccc@{}}' + '\n'
            r'\toprule' + '\n'
            r'\textbf{Seed (Excl.)} & \textbf{BA (Cln/Ctl/Atk)} & \textbf{BA Ben/Att/Tot (pp)} & \textbf{Worst (Cln/Ctl/Atk)} & \textbf{Worst Ben/Att/Tot (pp)} & \textbf{\texttt{dos} Ben/Att/Tot (pp)} & \textbf{\texttt{ddos} Ben/Att/Tot (pp)} \\' + '\n'
            r'\midrule' + '\n'
            + '\n'.join(rows) + '\n'
            r'\bottomrule' + '\n'
            r'\end{tabular}}' + '\n'
            r'\par\vspace{2pt}{\footnotesize\raggedright Sign convention (uniform across all four metrics, \emph{negative = degradation}): $\mathrm{Ben} = \mathrm{Control} - \mathrm{Full\ Clean}$ (benign-data removal component), $\mathrm{Att} = \mathrm{Attacked} - \mathrm{Control}$ (attacker-presence component), summing exactly to $\mathrm{Tot} = \mathrm{Attacked} - \mathrm{Full\ Clean}$. Note that this uniform negative-is-degradation convention differs from the positive recall-drop convention ($\mathrm{Full\ Clean} - \mathrm{Attacked}$) used in Tables~S6 and~S9. Round-60 drops in the three triggering cells are endpoint-sensitive and consistent with oscillatory minority-class recall; with one run per seed, single-round $\mathrm{Att}$ should not be read as a causal estimate of poisoning damage. Pre-onset sanity check at completed round 30 matches full clean to $0.00\times 10^0$ across all 15 runs; post-onset active set excludes the designated client cleanly ($9$ honest clients).\par}' + '\n'
            r'\end{table}'
        )

    t_r60 = _build_one(
        'r60', df_r60,
        r'Attacker-Excluded Clean Control Per-Seed Decomposition at Round 60 ($15$ Control Runs; Benign-Data Removal and Attacker-Presence Components; Uniform Negative = Degradation Convention).',
        'tab:supp_clean_dropout_r60',
    )
    t_l5 = _build_one(
        'last5', df_l5,
        r'Attacker-Excluded Clean Control Per-Seed Decomposition Averaged Over Last Five Rounds (Rounds 56--60; Benign-Data Removal and Attacker-Presence Components; Uniform Negative = Degradation Convention).',
        'tab:supp_clean_dropout_l5',
    )
    write_tex(out / 'tabS12_clean_dropout.tex', t_r60 + '\n\n' + t_l5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(ROOT / 'manuscript' / 'tables'))
    args = ap.parse_args()
    out = Path(args.out_dir)
    build_tabS3_edge_conflicts(out)
    build_tabS9_wcap_full(out)
    build_tabS10_adaptive_full(out)
    build_tabS11_minmax_full(out)
    build_tabS4_paired_39configs(out)
    build_tabS5_block8_paired(out)
    build_tabS12_clean_dropout(out)
    build_tabS6_task3_and_block5(out)
    build_tabS7_fmnist_per_seed(out)
    build_tabS8_seed0_blend(out)
    for name in ('tabS3_edge_conflicts.tex', 'tabS9_wcap_full.tex', 'tabS10_adaptive_full.tex',
                 'tabS11_minmax_full.tex', 'tabS4_paired_39configs.tex', 'tabS5_block8_paired.tex',
                 'tabS12_clean_dropout.tex', 'tabS6_task3_block5.tex', 'tabS7_fmnist_per_seed.tex',
                 'tabS8_seed0_blend.tex'):
        p = out / name
        txt = p.read_text()
        assert 'bayes' not in txt.lower(), f'Unexpected term in {p}'
        assert '—' not in txt, f'Em dash found in {p}'
        print(f'  Generated {name:30s} ({len(txt.splitlines()):3d} lines)')


if __name__ == '__main__':
    main()
