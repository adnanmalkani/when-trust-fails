"""Generate publication-ready IEEE TIFS LaTeX tables directly from frozen experiment logs.

    repro/iot_fl/.venv/bin/python repro/iot_fl/scripts/build_tifs_tables.py manuscript/tables

All per-cell numbers are 5-seed means (reporting seeds 1-5), strictly separating intrinsic clean failure from
attack-induced failure and using consistent human-readable method symbols throughout.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / 'logs'


def tex_esc(s):
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def write_tex(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + '\n')


def build_tab1(out):
    tex = r"""\begin{table*}[t]
\centering
\caption{Experimental Scope, Datasets, Leakage Controls, and Evaluation Protocols Across 11,520 Main Five-Seed Reporting Runs Plus 15 Attacker-Excluded Control Runs.}
\label{tab:setup}
\setlength{\tabcolsep}{2.0pt}
\renewcommand{\arraystretch}{0.94}
\scriptsize
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.10\textwidth}>{\raggedright\arraybackslash}p{0.132\textwidth}>{\raggedright\arraybackslash}p{0.148\textwidth}>{\raggedright\arraybackslash}p{0.182\textwidth}>{\raggedright\arraybackslash}p{0.212\textwidth}>{\raggedright\arraybackslash}p{0.168\textwidth}@{}}
\toprule
\textbf{Dataset (Task)} & \textbf{Features / Classes} & \textbf{Partitions ($N$)} & \textbf{Protocol ($E, T, B, \eta$)} & \textbf{Attacks ($s/T$, Mode)} & \textbf{Seeds \& Safeguards} \\
\midrule
TON-IoT (Multiclass) & 113 leak-free / 10 classes (IPs, ports, timestamps excluded) & IID, Dir($0.5, 0.1$) ($N \in \{5,10,20\}$); Source-IP ($N{=}9$, $\mathrm{NMI}{=}0.620$) & Local: $E{=}1, T{=}60$, $B{=}32, \eta{=}0.5$, decay $0.977$; FLTrust-Loc: $E \in \{1,3,5\}$; FedSGD: $T{=}4250, \eta{=}0.1$ & LF (\texttt{ddos}$\to$Norm), SF ($\lambda{=}1$), MR ($\gamma{=}N$), ST-MR, CPB ($\alpha{=}0.25$), NDSS'21 Min-Max + clean dropout control; $k/N$: $5\%$ to $20\%$ & Seeds $1\text{--}5$ ($9{,}510$ main + $15$ control; seed~0 excl.); float64 check; matched sets; disjoint $D_0$ \\
\midrule
Edge-IIoTset (Binary \& 15-Class) & Leakage-ctrl v1 / 31 feat., 2 / 15 cl.\ ($60.1\% / 70.6\%$ conflict rows) & IID, Dir($0.5$) ($N \in \{5,10\}$) & FedSGD: $T{=}1500, \eta{=}0.3$; Local: $E{=}1, T{=}60$, $\eta{=}0.3, B{=}32$ & LF (Vuln.\ Scan.\ $\to$Norm), $k{=}1, s/T{=}0.5$, cont.; centralized duplicate audit (5 models $\times$ 3 regimes, Suppl.) & Seeds $1\text{--}5$ ($1{,}950$ runs); bal.\ vs.\ strat.\ $D_0 \in \{100,250,500\}$; none vs.\ inverse CE wts (train pool) \\
\midrule
FashionMNIST (Precursor) & $28{\times}28$ grayscale / 10 classes & Client bias $q{=}0.5$ ($n{=}100$ clients) & FedSGD: $T{=}2500, B{=}32, \eta{=}0.006$ & Clean \& Trim ($m{=}20/100$), stratified root bias $p \in [0.1,1.0]$ & Seeds $1\text{--}5$ ($60$ runs); frozen collapse error $>0.3147$ \\
\bottomrule
\multicolumn{6}{@{}p{0.96\textwidth}@{}}{\footnotesize Reporting total: $11{,}520$ main five-seed runs ($9{,}510$ TON-IoT, $1{,}950$ Edge-IIoTset, $60$ FashionMNIST) plus $15$ attacker-excluded clean control runs on TON-IoT; seed-0 tuning, diagnostic, and centralized reference runs are itemized in Supplement Section~S4.} \\
\end{tabular}
\end{table*}"""
    write_tex(out / 'tab1_experimental_setup.tex', tex)


def build_tab2(out):
    c = pd.read_csv(LOGS / 'task3_fltrust_analysis' / 'task3_clean_runs.csv')
    a = pd.read_csv(LOGS / 'task3_fltrust_analysis' / 'task3_attacked_runs.csv')

    def fmt_clean(sl, part, method):
        sub = c[(c['slice'] == sl) & (c['partition'] == part) & (c['method'] == method)]
        if len(sub) == 0:
            return None
        ba = sub['ba'].mean()
        col = int(sub['fixed_collapsed'].sum())
        hcos = sub['hcos_med'].mean() if sub['hcos_med'].notna().any() else float('nan')
        zt = 100.0 * sub['hztrust'].mean() if sub['hztrust'].notna().any() else float('nan')
        return ba, col, hcos, zt

    def fmt_atk(sl, part, method, atk):
        sub = a[(a['slice'] == sl) & (a['partition'] == part) & (a['method'] == method) & (a['attack'] == atk)]
        if len(sub) == 0:
            return r'--', r'--'
        dba = 100.0 * sub['d_ba'].mean()
        col = int(sub['att_fixed_coll'].sum())
        awt = 100.0 * sub['att_weight_atk'].mean()
        return f'{dba:+.1f}\\% ({col}/5)', f'{awt:.1f}\\%'

    specs = [
        ('published', 'fltrust-sgd', r'FLTrust (FedSGD, $T{=}4250$)'),
        ('equal-round', 'fedavg-local-E1', r'FedAvg ($E{=}1, T{=}60$)'),
        ('equal-round', 'rffl-E1', r'RFFL ($E{=}1, \alpha_{\mathrm{rep}}{=}0.95$)'),
        ('equal-round', 'fltrust-local-E1', r'FLTrust-Loc ($E{=}1, T{=}60$)$^\dagger$'),
        ('equal-round', 'fltrust-local-E3', r'FLTrust-Loc ($E{=}3, T{=}60$)'),
        ('equal-round', 'fltrust-local-E5', r'FLTrust-Loc ($E{=}5, T{=}60$)'),
        ('equal-step', 'fltrust-local-E3', r'FLTrust-Loc ($E{=}3, T{=}20$)'),
        ('equal-step', 'fltrust-local-E5', r'FLTrust-Loc ($E{=}5, T{=}12$)'),
    ]

    rows = []
    for part, plab in (('iid', 'IID'), ('dir0.5', r'Dir($0.5$)')):
        rows.append(r'\multicolumn{7}{l}{\textit{TON-IoT $N=10$, ' + plab + r'}} \\')
        for sl, meth, mlab in specs:
            cl = fmt_clean(sl, part, meth)
            if cl is None:
                continue
            ba, col, hcos, zt = cl
            hcos_s = f'{hcos:+.3f}' if not np.isnan(hcos) else '--'
            zt_s = f'{zt:.1f}\\%' if not np.isnan(zt) else '--'
            atk_sl = 'equal-round' if sl == 'published' else sl
            mr_s, _ = fmt_atk(atk_sl, part, meth, 'mr-s0.5')
            sf_s, sf_w = fmt_atk(atk_sl, part, meth, 'sf-s0.5')
            rows.append(
                f'{mlab} & {ba:.3f} ({col}/5) & {hcos_s} & {zt_s} & {mr_s} & {sf_s} & {sf_w} \\\\'
            )
        if part == 'iid':
            rows.append(r'\midrule')

    tex = (
        r'\begin{table*}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Protocol Harmonization: FedSGD FLTrust vs.\ Local-Epoch FLTrust-Loc on $N{=}10$ TON-IoT (5-Seed Means; Balanced Root $|D_0|{=}100$, Drop-Last Batching; $s/T{=}0.5$ Continuous Attacks).}' + '\n'
        r'\label{tab:task3_harmonization}' + '\n'
        r'\setlength{\tabcolsep}{5.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lcccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Protocol / Method} & \textbf{Clean BA (col)} & \textbf{Hon.\ $\cos$} & \textbf{Hon.\ 0-Tr.} & \textbf{MR $\Delta$BA (col)} & \textbf{SF $\Delta$BA (col)} & \textbf{SF Att.\ Wt.} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\multicolumn{7}{@{}p{0.92\textwidth}@{}}{\footnotesize $^\dagger$Bimodal at $E{=}1$: 5-seed medians are $0.914$ (IID) and $0.817$ (Dir($0.5$)); full mean/median breakdown in Supplement Table~S15. Collapse floor: clean FedAvg $E{=}1$ minus $0.20$ ($0.753$ IID, $0.727$ Dir($0.5$)). Equal-step LF results are summarized in Section~\ref{sec:fm_inertia}.} \\' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table*}'
    )
    write_tex(out / 'tab2_fltrust_harmonization.tex', tex)


def build_tab3_compact(out):
    """Compact main-text table for weight-cap differentiation, top-q ablation, and UA+AC on Dir(0.5)."""
    cl = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'clean_table.csv')
    ak = pd.read_csv(LOGS / 'block7a_wcap_unif_analysis' / 'attack_table.csv')

    arm_map = {
        'a:rffl+wcap1+adap1.5':   r'RFFL+WC(1)+AC(1.5)',
        'b:rffl+wcap1.5+adap1.5': r'RFFL+WC(1.5)+AC(1.5)',
        'c:rffl+wcap2+adap1.5':   r'RFFL+WC(2)+AC(1.5)',
        'd:fedavg-unif+adap1.5':  r'\textbf{UA+AC ($\lambda{=}1.5$)}',
        'e:rffl-agg+wc1+adap1.5': r'RFFL-Shared+WC(1)+AC(1.5)',
    }

    rows = []
    selected = [
        ('Clean, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', cl[(cl['part'] == 'N10_dir0.5') & (cl['arep'].isin(['0.95', '-']))], True),
        ('MR $s/T{=}0.5$, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'MR_s0.5')], False),
        ('SF $s/T{=}0.5$, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.95$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'SF_s0.5')], False),
        ('MR Runaway, Dir($0.5$) ($\\alpha_{\\mathrm{rep}}{=}0.5$)', ak[(ak['part'] == 'N10_dir0.5') & (ak['cond'] == 'MR_runaway')], False),
    ]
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
        r'\begin{table*}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Controlled Within-RFFL Weight-Cap Differentiation ($c \in \{1, 1.5, 2\}$), Personalized Top-$q$ Distribution Ablation (RFFL-Shared), and Stateless Uniform Averaging With Adaptive Clipping (UA+AC, $\lambda{=}1.5$) on $N{=}10$ Dir($0.5$) TON-IoT (5-Seed Means).}' + '\n'
        r'\label{tab:block7a_wcap_unif}' + '\n'
        r'\setlength{\tabcolsep}{4.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & \textbf{BA} & \textbf{$\Delta$BA} & \textbf{\texttt{ddos}} & \textbf{Col} & \textbf{hRem} & \textbf{aRem} & \textbf{ESS} & \textbf{Gini} & \textbf{aWt} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\multicolumn{10}{@{}p{0.94\textwidth}@{}}{\footnotesize Complete IID and $k{=}2/10$ rows appear in Supplement Table~S4. Weight cap $c{=}1$ enforces exact $1/K$ active weights ($\mathrm{Gini}{=}0.0000$, $\mathrm{ESS}{=}K$); relaxing to $c \in \{1.5, 2\}$ restores reputation dispersion and sign-flipper eviction at the cost of re-introducing honest eviction ($2.40\text{--}2.60$ at $\alpha_{\mathrm{rep}}{=}0.5$). Ablating the personalized top-$q$ model-distribution mechanism to a shared global model (RFFL-Shared) closes almost the entire $+13\text{--}15$~pp Dir($0.5$) gap to stateless UA+AC (preventing attribution exclusively to sparsification).} \\' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table*}'
    )
    write_tex(out / 'tab3_block7a_wcap_unif.tex', tex)


def build_tab4(out):
    c = pd.read_csv(LOGS / 'task4_edge_analysis' / 'task4_clean_runs.csv')
    a = pd.read_csv(LOGS / 'task4_edge_analysis' / 'task4_attacked_runs.csv')

    rows = []
    specs = [
        ('fltrust', 10, 'iid', 'balanced', 100, 'none'),
        ('fltrust', 10, 'iid', 'balanced', 250, 'none'),
        ('fltrust', 10, 'iid', 'balanced', 500, 'none'),
        ('fltrust', 10, 'iid', 'stratified', 100, 'none'),
        ('fltrust', 10, 'iid', 'stratified', 250, 'none'),
        ('fltrust', 10, 'iid', 'stratified', 500, 'none'),
        ('fltrust', 10, 'iid', 'stratified', 100, 'inverse'),
        ('fltrust', 10, 'iid', 'stratified', 500, 'inverse'),
        ('fltrust', 10, 'dir0.5', 'balanced', 100, 'none'),
        ('fltrust', 10, 'dir0.5', 'stratified', 100, 'none'),
        ('fltrust', 10, 'dir0.5', 'stratified', 100, 'inverse'),
        ('fltrust-local', 10, 'iid', 'balanced', 100, 'none'),
        ('fltrust-local', 10, 'iid', 'stratified', 100, 'none'),
        ('fltrust-local', 10, 'iid', 'stratified', 100, 'inverse'),
        ('fltrust', 5, 'iid', 'balanced', 100, 'none'),
        ('fltrust', 5, 'iid', 'stratified', 100, 'inverse'),
        ('fltrust', 5, 'dir0.5', 'balanced', 100, 'none'),
        ('fltrust', 5, 'dir0.5', 'stratified', 100, 'inverse'),
    ]
    for alg, N, part, rmode, rsz, cw in specs:
        sc = c[(c['algorithm'] == alg) & (c['N'] == N) & (c['partition'] == part) &
               (c['root_mode'] == rmode) & (c['root_size'] == rsz) & (c['class_weights'] == cw)]
        if len(sc) == 0:
            continue
        sa = a[(a['algorithm'] == alg) & (a['N'] == N) & (a['partition'] == part) &
               (a['root_mode'] == rmode) & (a['root_size'] == rsz) & (a['class_weights'] == cw)]
        ba = sc['ba'].mean()
        col = int(sc['fixed_collapsed'].sum())
        cos = sc['hon_cos_med'].mean()
        neg = 100.0 * sc['hon_neg_frac'].mean()
        all0 = 100.0 * sc['all0_frac'].mean()
        if len(sa) > 0:
            lf_dba = 100.0 * sa['d_ba'].mean()
            lf_col = int(sa['att_fixed_coll'].sum())
            lf_s = f'{lf_dba:+.1f}\\% ({lf_col}/5)'
        else:
            lf_s = '--'
        plab = 'IID' if part == 'iid' else r'Dir($0.5$)'
        alab = 'FLTrust' if alg == 'fltrust' else 'FLTrust-Loc'
        rows.append(
            f'{alab} & {N} & {plab} & {rmode} & {rsz} & {cw} & {ba:.3f} ({col}/5) & {cos:+.3f} & {neg:.1f}\\% & {all0:.1f}\\% & {lf_s} \\\\'
        )

    tex = (
        r'\begin{table*}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Root-Data Class-Prior Mismatch and Class-Weighted Remediation on Binary Edge-IIoTset (Client Pool: $15.5\%$ Normal / $84.5\%$ Attack; 5-Seed Means).}' + '\n'
        r'\label{tab:task4_edge}' + '\n'
        r'\setlength{\tabcolsep}{4.0pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lcllrlccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & $N$ & \textbf{Part.} & \textbf{Root} & $|D_0|$ & \textbf{CE Wt.} & \textbf{Clean BA (col)} & \textbf{Pre-ReLU $\cos$} & \textbf{Neg.\ $\cos$} & \textbf{All-0 Tr.} & \textbf{LF $\Delta$BA (col)} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\multicolumn{11}{@{}p{0.94\textwidth}@{}}{\footnotesize Balanced ($50/50$) roots oppose the $15.5/84.5$ pool, causing $94.1\%\text{--}97.0\%$ all-zero-trust on IID FedSGD ($66.3\%$ on FLTrust-Loc $E{=}1$). Prevalence-matched stratified roots with identical training-pool inverse class weights reduce all-zero-trust to $0.0\%\text{--}2.8\%$, lift BA to $0.759\text{--}0.799$ (below the $0.8166$ fixed-sample BA-optimal oracle; Section~\ref{sec:edge_validity}), and eliminate $N{=}5$ LF collapses.} \\' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table*}'
    )
    write_tex(out / 'tab4_edge_root_mismatch.tex', tex)


def build_tab5(out):
    cl = pd.read_csv(LOGS / 'block6_robust_comparison' / 'clean_table.csv')
    ak = pd.read_csv(LOGS / 'block6_robust_comparison' / 'attack_table.csv')
    ms = pd.read_csv(LOGS / 'block6_robust_comparison' / 'misspec_table.csv')

    methods = ['fedavg-local', 'coord-median', 'trimmed-mean', 'multi-krum', 'rffl', 'rffl+combo', 'fltrust-loc-E1']

    def get_clean(part, m, bk=1):
        sub = cl[(cl['part'] == part) & (cl['method'] == m) & (cl['budget_k'] == bk)]
        if len(sub) == 0:
            sub = cl[(cl['part'] == part) & (cl['method'] == m)]
        r = sub.iloc[0]
        return f'{r["clean_ba"]:.3f} ({int(r["fixed_collapses"])}/5)'

    def get_atk(part, atk, sfrac, m, bk=1):
        sub = ak[(ak['part'] == part) & (ak['attack'] == atk) & (ak['s_frac'] == sfrac) &
                 (ak['method'] == m) & (ak['budget_k'] == bk)]
        if len(sub) == 0:
            sub = ak[(ak['part'] == part) & (ak['attack'] == atk) & (ak['s_frac'] == sfrac) & (ak['method'] == m)]
        r = sub.iloc[0]
        return f'{r["att_ba"]:.3f} ({100*r["delta_ba_vs_clean"]:+.1f}\\%|{int(r["fixed_collapses"])})'

    rows = []
    for part, plab in (('N10_iid', r'\textbf{Clean} IID ($N{=}10$)'),
                       ('N10_dir0.5', r'\textbf{Clean} Dir($0.5$)'),
                       ('N10_dir0.1', r'\textbf{Clean} Dir($0.1$)'),
                       ('N9_srcip', r'\textbf{Clean} Source-IP ($N{=}9$)')):
        vals = [get_clean(part, m, 1) for m in methods]
        rows.append(f'{plab} & ' + ' & '.join(vals) + r' \\')
    rows.append(r'\midrule')
    for part, atk, sf, bk, lab in [
        ('N10_dir0.5', 'MR', 0.5, 1, r'Dir($0.5$) MR $s{=}0.5$'),
        ('N10_dir0.5', 'MR-k2', 0.5, 2, r'Dir($0.5$) $k{=}2$ MR (oracle)'),
    ]:
        vals = [get_atk(part, atk, sf, m, bk) for m in methods]
        rows.append(f'{lab} & ' + ' & '.join(vals) + r' \\')
    tm_ms = ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'trimmed-mean') & (ms['budget'].str.startswith('misspec'))].iloc[0]
    mk_ms = ms[(ms['attack'] == 'MR-k2 s=0.5') & (ms['method'] == 'multi-krum') & (ms['budget'].str.startswith('misspec'))].iloc[0]
    ms_vals = [
        get_atk('N10_dir0.5', 'MR-k2', 0.5, 'fedavg-local', 2),
        get_atk('N10_dir0.5', 'MR-k2', 0.5, 'coord-median', 2),
        f'{tm_ms["att_ba"]:.3f} ({100*tm_ms["delta_ba_vs_clean"]:+.1f}\\%|{int(tm_ms["fixed_collapses"])})',
        r'\textbf{' + f'{mk_ms["att_ba"]:.3f} ({100*mk_ms["delta_ba_vs_clean"]:+.1f}\\%|{int(mk_ms["fixed_collapses"])})' + '}',
        get_atk('N10_dir0.5', 'MR-k2', 0.5, 'rffl', 2),
        get_atk('N10_dir0.5', 'MR-k2', 0.5, 'rffl+combo', 2),
        get_atk('N10_dir0.5', 'MR-k2', 0.5, 'fltrust-loc-E1', 2),
    ]
    rows.append(r'Dir($0.5$) $k{=}2$ MR ($f{=}1$) & ' + ' & '.join(ms_vals) + r' \\')

    for part, atk, sf, bk, lab in [
        ('N10_dir0.1', 'MR', 0.5, 1, r'Dir($0.1$) MR $s{=}0.5$'),
        ('N10_dir0.1', 'SF', 0.5, 1, r'Dir($0.1$) SF $s{=}0.5$'),
        ('N9_srcip', 'MR', 0.0, 1, r'Source-IP MR $s{=}0$'),
        ('N9_srcip', 'MR', 0.5, 1, r'Source-IP MR $s{=}0.5$'),
        ('N9_srcip', 'SF', 0.5, 1, r'Source-IP SF $s{=}0.5$'),
        ('N9_srcip', 'LF', 0.5, 1, r'Source-IP LF $s{=}0.5$'),
    ]:
        vals = [get_atk(part, atk, sf, m, bk) for m in methods]
        rows.append(f'{lab} & ' + ' & '.join(vals) + r' \\')

    tex = (
        r'\begin{table*}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Cross-Paradigm Comparison Under Local-Epoch Parity ($E{=}1, T{=}60, B{=}32, \eta{=}0.5$, 5-Seed Means): Clean BA (Collapses/5) and Attacked BA ($\Delta$BA $|$ Collapses/5).}' + '\n'
        r'\label{tab:cross_paradigm}' + '\n'
        r'\setlength{\tabcolsep}{1.8pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Condition} & \textbf{FedAvg} & \textbf{Median} & \textbf{Trim-Mean} & \textbf{Multi-Krum} & \textbf{RFFL} & \textbf{RFFL+WC+AC} & \textbf{FLTrust-Loc} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\multicolumn{8}{@{}p{0.96\textwidth}@{}}{\footnotesize RFFL+WC+AC denotes RFFL+WC(1)+AC(1.5); FLTrust-Loc uses $E{=}1$. Under underestimated budget ($k{=}2$ vs.\ $f{=}1, m{=}9$), Multi-Krum collapses $5/5$ ($-24.5\%$). On Source-IP, Multi-Krum has the highest absolute BA under MR ($0.722/0.711$), FedAvg under SF/LF ($0.720/0.724$), and FLTrust-Loc achieves the tightest relative drops and highest unseen-IP BA ($0.274\text{--}0.325$).} \\' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table*}'
    )
    write_tex(out / 'tab5_cross_paradigm.tex', tex)


def build_tab6_compact(out):
    """Compact main-text summary for White-Box Sub-Threshold Attacks + Min-Max (Round 60 vs. Last-5-Round)."""
    b7 = pd.read_csv(LOGS / 'block7b_adaptive_analysis' / 'summary_table.csv')
    b8 = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'summary_table.csv')
    l5 = pd.read_csv(LOGS / 'block8_minmax_analysis' / 'last5_summary_table.csv')

    # Panel (a): White-box sub-threshold summary across 8 arms (k=1 / k=2 at alpha_rep=0.95; full 46 rows in Suppl. Table S5)
    wb_specs = [
        ('RFFL', 'rffl-nodef', 'rffl-nodef'),
        ('RFFL+AC(1.5)', 'rffl+adap1.5', 'rffl+adap1.5'),
        ('RFFL+WC(1)+AC(1.5)', 'rffl+wcap1+adap1.5', 'rffl+wcap1+adap1.5'),
        ('RFFL+WC(1.5)+AC(1.5)', 'rffl+wcap1.5+adap1.5', 'rffl+wcap1.5+adap1.5'),
        (r'\textbf{UA+AC ($\lambda{=}1.5$)}', 'fedavg-unif+adap1.5', 'fedavg-unif+adap1.5'),
        ('FLTrust-Loc ($E{=}1$)', 'fltrust-local-E1', 'fltrust-local-E1'),
        ('Trim-Mean ($k_{\\mathrm{trim}}{=}k$)', 'trimmed-mean-tk1', 'trimmed-mean-tk2'),
        ('Multi-Krum ($f{=}k$)', 'multi-krum-f1', 'multi-krum-f2'),
    ]
    rows_a = []
    for lab, a1, a2 in wb_specs:
        m1 = b7[(b7['attacker'] == 'mr-subclip') & (b7['scenario'] == 'ar0.95_k1') & (b7['arm'] == a1)].iloc[0]
        m2 = b7[(b7['attacker'] == 'mr-subclip') & (b7['scenario'] == 'ar0.95_k2') & (b7['arm'] == a2)].iloc[0]
        ab1 = b7[(b7['attacker'] == 'aab-a0.25') & (b7['scenario'] == 'ar0.95_k1') & (b7['arm'] == a1)].iloc[0]
        ab2 = b7[(b7['attacker'] == 'aab-a0.25') & (b7['scenario'] == 'ar0.95_k2') & (b7['arm'] == a2)].iloc[0]
        aclip = '--' if np.isnan(m1['aclip_rate']) else f'{100*m1["aclip_rate"]:.1f}\\%'
        tot_col = int(m1['collapses'] + m2['collapses'] + ab1['collapses'] + ab2['collapses'])
        rows_a.append(
            f'{lab} & {m1["ba"]:.3f} / {m2["ba"]:.3f} & {100*m1["dba"]:+.1f}\\% / {100*m2["dba"]:+.1f}\\% & '
            f'{ab1["ba"]:.3f} / {ab2["ba"]:.3f} & {100*ab1["dba"]:+.1f}\\% / {100*ab2["dba"]:+.1f}\\% & '
            f'{aclip} & {tot_col}/20 & {ab1["arem"]:.1f},{ab2["arem"]:.1f} / {ab1["hrem"]:.1f},{ab2["hrem"]:.1f} \\\\'
        )

    # Panel (b): Min-Max Round-60 vs Last-5-Round (rounds 56-60) summary across 7 arms (k=1 / k=2; full 14 rows in Suppl. Table S6)
    mm_specs = [
        ('RFFL', 'rffl-nodef', 'rffl-nodef'),
        ('RFFL+WC(1)+AC(1.5)', 'rffl+wcap1+adap1.5', 'rffl+wcap1+adap1.5'),
        ('RFFL+WC(1.5)+AC(1.5)', 'rffl+wcap1.5+adap1.5', 'rffl+wcap1.5+adap1.5'),
        (r'\textbf{UA+AC ($\lambda{=}1.5$)}', 'fedavg-unif+adap1.5', 'fedavg-unif+adap1.5'),
        ('FLTrust-Loc ($E{=}1$)', 'fltrust-local-E1', 'fltrust-local-E1'),
        ('Trim-Mean ($k_{\\mathrm{trim}}{=}k$)', 'trimmed-mean-tk1', 'trimmed-mean-tk2'),
        ('Multi-Krum ($f{=}k$)', 'multi-krum-f1', 'multi-krum-f2'),
    ]
    cls_tag = {
        'no evasion': 'No ev.',
        'no sustained evasion, transient damage before removal': r'No sust.$^\dagger$',
        'evasion without meaningful damage': 'Ev.(0)',
        'evasion with meaningful damage': r'\textbf{Ev.+d}$^\ddagger$',
    }
    rows_b = []
    for lab, a1, a2 in mm_specs:
        r1 = l5[(l5['k'] == 1) & (l5['arm'] == a1)].iloc[0]
        r2 = l5[(l5['k'] == 2) & (l5['arm'] == a2)].iloc[0]
        s1 = b8[(b8['k'] == 1) & (b8['arm'] == a1)].iloc[0]
        s2 = b8[(b8['k'] == 2) & (b8['arm'] == a2)].iloc[0]
        c60 = f'{cls_tag[r1["class_r60"]]} / {cls_tag[r2["class_r60"]]}'
        cl5 = f'{cls_tag[r1["class_l5"]]} / {cls_tag[r2["class_l5"]]}'
        ev_s = f'{int(s1["evaded_seeds"])}/5,{int(s2["evaded_seeds"])}/5'
        rows_b.append(
            f'{lab} & {r1["ba_r60"]:.3f}/{r2["ba_r60"]:.3f} & {r1["ba_l5"]:.3f}/{r2["ba_l5"]:.3f} & '
            f'{r1["worst_r60"]:.3f}/{r2["worst_r60"]:.3f} & {r1["worst_l5"]:.3f}/{r2["worst_l5"]:.3f} & '
            f'{ev_s} & {c60} & {cl5} \\\\'
        )

    tex = (
        r'\begin{table*}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Compact Summary of Defense-Aware Attacks on $N{=}10$ Dir($0.5$) TON-IoT ($s/T{=}0.5$, $k{=}1 / k{=}2$, 5-Seed Means; $0/5$ Collapses Across All Shown Cells). Full 46-Row White-Box and 14-Row Per-Cell Min-Max Tables Appear in Supplement Tables~S5 and~S6.}' + '\n'
        r'\label{tab:adaptive_minmax_summary}' + '\n'
        r'\setlength{\tabcolsep}{1.9pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\multicolumn{8}{@{}l}{\textit{(a) White-Box Sub-Threshold Attacks ($\alpha_{\mathrm{rep}}{=}0.95$; $0.0\%$ Clip Rate on All AC(1.5) Arms)}} \\' + '\n'
        r'\textbf{Method} & \textbf{ST-MR BA} & \textbf{ST-MR $\Delta$BA} & \textbf{CPB BA} & \textbf{CPB $\Delta$BA} & \textbf{Clip} & \textbf{Col} & \textbf{CPB aR/hR} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows_a) + '\n'
        r'\midrule' + '\n'
        r'\multicolumn{8}{@{}l}{\textit{(b) AGR-Agnostic Min-Max (Inverse Unit-Vector): Round-60 vs.\ Last-5-Round Mean (Rounds 56--60)}} \\' + '\n'
        r'\textbf{Method} & \textbf{r60 BA} & \textbf{L5 BA} & \textbf{r60 Wrst} & \textbf{L5 Wrst} & \textbf{Ev.} & \textbf{r60 Class ($k{=}1/2$)} & \textbf{L5 Class ($k{=}1/2$)} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows_b) + '\n'
        r'\bottomrule' + '\n'
        r'\multicolumn{8}{@{}p{0.96\textwidth}@{}}{\footnotesize Entries show $k{=}1/k{=}2$. Outcome tags: No ev.\ (no evasion), No sust.$^\dagger$ (no sustained evasion, transient pre-removal damage; RFFL $k{=}1$ \texttt{ddos} drop $+2.91 \to +0.16$~pp over rounds 56--60), Ev.(0) (evasion without meaningful damage), Ev.+d$^\ddagger$ (evasion with endpoint-sensitive round-60 damage, seed-5 \texttt{dos} trough $0.206/0.204$; resolves to Ev.(0) under L5 averaging).} \\' + '\n'
        r'\end{tabular}' + '\n'
        r'\end{table*}'
    )
    write_tex(out / 'tab6_adaptive_minmax_summary.tex', tex)


def build_tabS1(out):
    mm = pd.read_csv(LOGS / 'block3_edge_centralized' / 'model_metrics.csv')
    lb = pd.read_csv(LOGS / 'block3_edge_centralized' / 'lookup_bounds.csv')
    reg_map = {'original': 'Original', 'drop_conflicts': 'Drop conflicts', 'majority_consolidate': 'Majority consol.'}
    mod_map = {
        'LogisticRegression': 'Logistic Reg.',
        'DecisionTree_tuned': 'Decision Tree (tuned)',
        'RandomForest': 'Random Forest',
        'HistGradientBoosting': 'HistGradBoost',
        'MLP_FL_arch': 'MLP (FL arch.)',
    }
    rows = []
    for task in ('binary', 'multiclass'):
        tl = lb[(lb['task'] == task) & (lb['split'] == 'test')].iloc[0]
        acc_k = 'empirical_upper_acc_opt_accuracy' if 'empirical_upper_acc_opt_accuracy' in tl else 'bayes_acc_opt_accuracy'
        acc_ba_k = 'empirical_upper_acc_opt_ba' if 'empirical_upper_acc_opt_ba' in tl else 'bayes_acc_opt_ba'
        ba_opt_k = 'empirical_upper_ba_opt_ba' if 'empirical_upper_ba_opt_ba' in tl else 'bayes_ba_opt_ba'
        tlab = 'Binary (Normal 15.5\\% / Attack 84.5\\%)' if task == 'binary' else 'Multiclass (15 classes)'
        rows.append(
            r'\multicolumn{7}{@{}l}{\textit{' + tlab +
            f': test lookup oracles Acc-opt {tl[acc_k]:.4f} (BA {tl[acc_ba_k]:.4f}); BA-opt {tl[ba_opt_k]:.4f}' +
            r'}} \\'
        )
        sub = mm[mm['task'] == task]
        for _, r in sub.iterrows():
            chg = int(r['removed_rows']) if r['regime'] == 'drop_conflicts' else int(r['relabeled_rows'])
            rows.append(
                f'{reg_map[r["regime"]]} & {mod_map[r["model"]]} & {int(r["train_rows_after"]):,} & {chg:,} & '
                f'{r["accuracy"]:.4f} & {r["balanced_accuracy"]:.4f} & {r["macro_f1"]:.4f} \\\\'
            )
        if task == 'binary':
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Edge-IIoTset Centralized Upper-Bound and Conflicting-Duplicate Audit on Untouched Test Split (Leakage-Controlled v1 Features; Train+Val Only Conflict Handling).}' + '\n'
        r'\label{tab:supp_edge_audit}' + '\n'
        r'\setlength{\tabcolsep}{4.5pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}llrrccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Regime (Train+Val Only)} & \textbf{Model} & \textbf{Train Rows} & \textbf{Rem./Relab.} & \textbf{Acc} & \textbf{BA} & \textbf{Macro-F1} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Contradictory duplicate feature vectors affect $60.11\%$ (binary: $94{,}361$ rows) and $70.56\%$ (multiclass: $110{,}764$ rows) of Edge-IIoTset v1 (31 leakage-controlled features, $31{,}398$ test rows). Both lookup ceilings above are oracle bounds for the fixed test sample under this feature representation, computed directly from test-set label frequencies, and are not achievable generalization ceilings. All five models above use unweighted cross-entropy/Gini, so their binary test BA ($\le 0.7048$) is governed by the fixed-test-sample accuracy-optimal lookup rule (Acc $0.9034$, implied BA $0.7079$). Class-balanced models (e.g., centralized class-balanced Decision Tree: BA $0.8136$, and inverse-weighted FL runs: BA $0.759\text{--}0.802$) are bounded by the fixed-test-sample BA-optimal prior-adjusted lookup oracle ($0.8166$). Naive conflict dropping removes $100\%$ of \texttt{Port\_Scanning} training rows (test recall $= 0.0000$).\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS1_edge_centralized_audit.tex', tex)


def build_tabS2(out):
    pl = pd.read_csv(LOGS / 'paired_defense_pooled_ci.csv')
    cmap = {
        'combo_vs_baseline': 'WC(1)+AC(1.5) vs.\\ RFFL',
        'combo_vs_wcap-1': 'WC(1)+AC(1.5) vs.\\ WC(1)',
        'combo_vs_adap-1.5': 'WC(1)+AC(1.5) vs.\\ AC(1.5)',
    }
    rows = []
    for sid, slab in (('non_collapsed_mr_oos', '10 Out-of-Sample MR Configs (50 Paired Runs)'),
                      ('non_collapsed_mr_all', '15 Non-Collapsed MR Configs (75 Paired Runs)')):
        rows.append(r'\multicolumn{8}{l}{\textit{' + slab + r'}} \\')
        sub = pl[pl['subset_id'] == sid]
        for _, r in sub.iterrows():
            rows.append(
                f'{cmap[r["comparison"]]} & {100*r["ba_mean"]:+.2f}~pp & {int(r["ba_wins"])}/{int(r["n_runs"])} ({int(r["ba_config_wins"])}/{int(r["n_configs"])}) & '
                f'$[{100*r["ba_iid_ci_lo"]:+.2f},{100*r["ba_iid_ci_hi"]:+.2f}]$ & '
                f'\\textbf{{$[{100*r["ba_cluster_ci_lo"]:+.2f},{100*r["ba_cluster_ci_hi"]:+.2f}]$}} & '
                f'{r["hrem_mean"]:+.2f} & $[{r["hrem_iid_ci_lo"]:+.2f},{r["hrem_iid_ci_hi"]:+.2f}]$ & '
                f'\\textbf{{$[{r["hrem_cluster_ci_lo"]:+.2f},{r["hrem_cluster_ci_hi"]:+.2f}]$}} \\\\'
            )
        if sid == 'non_collapsed_mr_oos':
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[!htbp]' + '\n'
        r'\centering' + '\n'
        r'\caption{Legacy Flat i.i.d.\ vs.\ Two-Stage Cluster-Aware Hierarchical Bootstrap 95\% CIs for Paired RFFL Defense Comparisons (10,000 Replicates, Seed 42).}' + '\n'
        r'\label{tab:supp_cluster_ci}' + '\n'
        r'\setlength{\tabcolsep}{2.4pt}' + '\n'
        r'\renewcommand{\arraystretch}{1.08}' + '\n'
        r'\scriptsize' + '\n'
        r'\begin{tabular}{@{}lccccccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Comparison} & \textbf{$\Delta$BA Mean} & \textbf{Wins (Runs / Cfgs)} & \textbf{Old i.i.d.\ 95\% CI} & \textbf{Cluster 95\% CI} & \textbf{$\Delta$hRem} & \textbf{Old i.i.d.\ CI} & \textbf{Cluster CI} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Primary evidence is the per-configuration paired breakdown in Tables~S12--S14 (39 configurations). Under cluster-aware resampling, RFFL+WC(1)+AC(1.5) vs.\ RFFL+AC(1.5) OOS $\Delta$BA crosses zero ($[-0.15,+2.25]$), while comparisons against baseline RFFL, RFFL+WC(1), and honest-removal reduction ($\Delta\mathrm{hRem} = -0.36$, CI $[-0.64,-0.12]$) remain separated from zero.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tabS2_paired_cluster_ci.tex', tex)


def build_tab7_control_summary(out):
    """Compact main-text single-column summary of the 15-run attacker-excluded clean control (Round 60 & Last-5)."""
    df_sum = pd.read_csv(LOGS / 'block9_clean_dropout' / 'arm_summary.csv')
    arms = [
        ('rffl-nodef',          'RFFL'),
        ('fedavg-unif+adap1.5', 'UA+AC'),
        ('trimmed-mean-tk1',    'Trim-Mean'),
    ]
    rows = []
    for ep_idx, (ep_key, ep_hdr) in enumerate((('r60', 'Round 60 (5-Seed Mean, pp)'),
                                               ('last5', 'Last-5-Round Mean (Rounds 56--60, pp)'))):
        rows.append(r'\multicolumn{5}{@{}l}{\textit{' + ep_hdr + r'}} \\')
        for akey, alab in arms:
            r = df_sum[(df_sum['endpoint'] == ep_key) & (df_sum['arm'] == akey)].iloc[0]
            rows.append(
                f'{alab} & '
                f'{100*r["ba_passive_mean"]:+.2f}/{100*r["ba_active_mean"]:+.2f}/{100*r["ba_total_mean"]:+.2f} & '
                f'{100*r["worst_passive_mean"]:+.2f}/{100*r["worst_active_mean"]:+.2f}/{100*r["worst_total_mean"]:+.2f} & '
                f'{100*r["dos_passive_mean"]:+.2f}/{100*r["dos_active_mean"]:+.2f}/{100*r["dos_total_mean"]:+.2f} & '
                f'{100*r["ddos_passive_mean"]:+.2f}/{100*r["ddos_active_mean"]:+.2f}/{100*r["ddos_total_mean"]:+.2f} \\\\'
            )
        if ep_idx == 0:
            rows.append(r'\midrule')

    tex = (
        r'\begin{table}[t]' + '\n'
        r'\centering' + '\n'
        r'\caption{Attacker-Excluded Clean Control Decomposition (15 Runs; $N{=}10$ Dir($0.5$), $k{=}1$, Onset $t{=}30$; B/A/T in pp; Negative = Degradation).}' + '\n'
        r'\label{tab:clean_dropout_summary}' + '\n'
        r'\setlength{\tabcolsep}{1.2pt}' + '\n'
        r'\renewcommand{\arraystretch}{0.94}' + '\n'
        r'\scriptsize' + '\n'
        r'\resizebox{\columnwidth}{!}{%' + '\n'
        r'\begin{tabular}{@{}lcccc@{}}' + '\n'
        r'\toprule' + '\n'
        r'\textbf{Method} & \textbf{BA (B/A/T)} & \textbf{Worst (B/A/T)} & \textbf{\texttt{dos} (B/A/T)} & \textbf{\texttt{ddos} (B/A/T)} \\' + '\n'
        r'\midrule' + '\n'
        + '\n'.join(rows) + '\n'
        r'\bottomrule' + '\n'
        r'\end{tabular}}' + '\n'
        r'\par\vspace{2pt}{\footnotesize\raggedright Uniform sign convention (negative = degradation, differing from positive recall-drop in Table~\ref{tab:adaptive_minmax_summary}): $\mathrm{B}=\mathrm{Control}-\mathrm{Full\ Clean}$ (benign-data removal component), $\mathrm{A}=\mathrm{Attacked}-\mathrm{Control}$ (attacker-presence component), $\mathrm{T}=\mathrm{B}+\mathrm{A}$. Round-60 drops are endpoint-sensitive and consistent with oscillatory minority-class recall; with one run per seed, single-round $\mathrm{A}$ is not a causal estimate of poisoning damage. Per-seed tables appear in Supplement Tables~S10--S11.\par}' + '\n'
        r'\end{table}'
    )
    write_tex(out / 'tab7_clean_dropout_summary.tex', tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=str(ROOT / 'manuscript' / 'tables'))
    args = ap.parse_args()
    out = Path(args.out_dir)
    build_tab1(out)
    build_tab2(out)
    build_tab3_compact(out)
    build_tab4(out)
    build_tab5(out)
    build_tab6_compact(out)
    build_tab7_control_summary(out)
    build_tabS1(out)
    build_tabS2(out)
    for name in ('tab1_experimental_setup.tex', 'tab2_fltrust_harmonization.tex',
                 'tab3_block7a_wcap_unif.tex', 'tab4_edge_root_mismatch.tex',
                 'tab5_cross_paradigm.tex', 'tab6_adaptive_minmax_summary.tex',
                 'tab7_clean_dropout_summary.tex',
                 'tabS1_edge_centralized_audit.tex', 'tabS2_paired_cluster_ci.tex'):
        f = out / name
        txt = f.read_text()
        assert 'bayes' not in txt.lower(), f'Unexpected term in {f}'
        assert 'nan' not in txt.lower(), f'NaN found in {f}'
        print(f'  {f.name:38s} ({len(txt.splitlines()):3d} lines)')


if __name__ == '__main__':
    main()
