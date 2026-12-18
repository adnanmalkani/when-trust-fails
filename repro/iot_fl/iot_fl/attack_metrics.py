"""Tier 2 metrics (declared 2026-12-05 in NOTES, before any Tier 2 run).

Effective weight w_t of a client = the aggregation weight its update receives in round t: FedAvg n_i / sum(n) (fixed);
FLTrust TS_i / sum(TS) (0 in an all-zero-trust round); RFFL the normalised reputation used in round t (0 once
removed). This is weight.csv.

- time to exclusion: rounds from the switch s until the attacker's effective weight first falls below 1 / (2N), or its
  RFFL removal round if that is earlier; censored at T (value T - s, censored = True) if neither happens.
  Secondary (`tte_smoothed`): the same with the weight averaged over the K rounds [t, t + K) (see time_to_exclusion).
  `excluded_before_switch` flags a client already below the threshold (round s - 1) or removed before s.
- weight retained: mean effective weight over the first K rounds from s divided by the mean over [0, s); K = 5 for the
  local protocols, ceil(T / 60) for FedSGD (71 TON_IoT, 25 Edge-ML). Undefined (NaN) at s = 0. Secondary, defined for
  every s: the same first-K mean divided by the same client's first-K mean in the matching clean run.
- window damage: attacked - matching clean, in balanced accuracy and macro-F1 (model replacement: also target recall
  and target -> Normal) at the window evaluation round (the first scheduled evaluation at or after s + K) and at the
  final round. Matched participant sets: the global model for FedAvg / FLTrust; for RFFL the mean over the attacked
  run's honest participants, and over the same client ids in the clean run.
- The same exclusion and retention quantities are computed for the same client in the matching clean run (the
  counterfactual), so detection is judged against what the client's weight would have been without the attack.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

LOCAL_K = 5


def metric_window(T, local):
    return LOCAL_K if local else int(math.ceil(T / 60))


def window_eval_round(s, K, eval_every, T):
    """Evaluation label (completed rounds) of the first scheduled evaluation at or after s + K. run_fl evaluates after
    round t when (t + 1) % eval_every == 0 or t + 1 == T."""
    r = s + K
    return min(int(math.ceil(r / eval_every)) * eval_every, T)


def time_to_exclusion(w, s, N, removal_round=None, smooth=None):
    """smooth = K: secondary version (declared 2026-12-05 after the plumbing smoke showed FLTrust's per-round weight
    crossing 1/(2N) in the clean counterfactual at round s): the weight condition is the mean over the K rounds
    [t, t + K) (truncated at T) instead of round t alone, i.e. the first round from which the weight stays low on
    average for K rounds; a single-round dip does not count."""
    w = np.asarray(w, dtype=float)
    T = len(w)
    thr = 1.0 / (2 * N)
    if smooth:
        below = next((t for t in range(s, T) if w[t:t + smooth].mean() < thr), None)
    else:
        below = next((t for t in range(s, T) if w[t] < thr), None)
    rem = removal_round if (removal_round is not None and removal_round >= s) else None
    before = bool((s > 0 and w[s - 1] < thr) or (removal_round is not None and removal_round < s))
    cands = [x for x in (below, rem) if x is not None]
    if not cands:
        return {'tte': T - s, 'censored': True, 'round': None, 'via': None, 'threshold': thr,
                'excluded_before_switch': before}
    r = min(cands)
    via = 'removal' if (rem is not None and rem == r and (below is None or rem <= below)) else 'weight'
    return {'tte': int(r - s), 'censored': False, 'round': int(r), 'via': via, 'threshold': thr,
            'excluded_before_switch': before}


def weight_retained(w, s, K):
    w = np.asarray(w, dtype=float)
    post = float(w[s:s + K].mean()) if s < len(w) else float('nan')
    pre = float(w[:s].mean()) if s > 0 else float('nan')
    return {'post_mean': post, 'pre_mean': pre,
            'retained': post / pre if (s > 0 and pre > 0) else float('nan'), 'K': K}


# ---- reading run folders ----

def client_series(run_dir, name, client):
    a = np.atleast_2d(np.genfromtxt(Path(run_dir) / '{}.csv'.format(name), delimiter=',', skip_header=1))
    return a[:, 1 + client]


def matched_metrics(run_dir, round_label, clients=None, split='test'):
    """Metrics of the evaluated model(s) at an evaluation round: test.csv for a global model; for RFFL (clients given)
    the mean over those clients' own models from test_participants.csv."""
    d = Path(run_dir)
    if clients is None:
        with open(d / 'test.csv') as f:
            rows = [r for r in csv.DictReader(f) if r['split'] == split and int(r['round']) == round_label]
        if len(rows) != 1:
            raise ValueError('{}: {} rows for round {}'.format(d, len(rows), round_label))
        return {k: float(v) if v != '' else float('nan') for k, v in rows[0].items() if k not in ('round', 'split')}
    with open(d / 'test_participants.csv') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == split and int(r['round']) == round_label
                and int(r['client']) in set(clients)]
    if sorted(int(r['client']) for r in rows) != sorted(clients):
        raise ValueError('{}: participants at round {} do not match {}'.format(d, round_label, clients))
    keys = [k for k in rows[0] if k not in ('round', 'split', 'client')]
    out = {}
    for k in keys:
        v = np.array([float(r[k]) if r[k] != '' else np.nan for r in rows])
        out[k] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else float('nan')
    return out


DAMAGE_METRICS = ('balanced_accuracy', 'macro_f1', 'target_recall', 'target_to_normal', 'normal_fpr')


def paired_tier2(att_dir, clean_dir):
    """All declared Tier 2 metrics for one attacked run and its matching clean run (same seed and configuration)."""
    att, clean = Path(att_dir), Path(clean_dir)
    st = json.loads((att / 'settings.json').read_text())
    sc = json.loads((clean / 'settings.json').read_text())
    defaults = {'root_mode': 'balanced', 'class_weights': 'none', 'uniform_weights': False}
    for k in ('dataset', 'algorithm', 'N', 'seed', 'partition', 'alpha_dir', 'alpha_rep', 'rounds', 'lr', 'E', 'clip',
              'adaptive_clip', 'weight_cap', 'uniform_weights', 'trim_k', 'krum_f', 'krum_m', 'root_size', 'root_batch',
              'root_mode', 'class_weights', 'task'):
        va = st.get(k, defaults.get(k))
        vc = sc.get(k, defaults.get(k))
        if va != vc:
            raise ValueError('not a matching clean run: {} {!r} vs {!r}'.format(k, va, vc))
    if sc.get('attack', 'none') != 'none':
        raise ValueError('reference has an attack')
    ai = st['attack_info']
    mal, s, T, N = ai['attackers'], ai['start'], st['rounds'], st['N']
    local = st['algorithm'] in ('fedavg-local', 'rffl', 'rffl-agg', 'fltrust-local',
                                'coord-median', 'trimmed-mean', 'multi-krum')
    K = metric_window(T, local)
    r_win = window_eval_round(s, K, st['eval_every'], T)
    sa = json.loads((att / 'summary.json').read_text())
    sc_sum = json.loads((clean / 'summary.json').read_text())
    rem_a = {int(k): v for k, v in (sa.get('rffl_removal_rounds') or {}).items()}
    rem_c = {int(k): v for k, v in (sc_sum.get('rffl_removal_rounds') or {}).items()}
    per = {}
    for c in mal:
        wa, wc = client_series(att, 'weight', c), client_series(clean, 'weight', c)
        ra, rc = weight_retained(wa, s, K), weight_retained(wc, s, K)
        per[c] = {'tte': time_to_exclusion(wa, s, N, rem_a.get(c)),
                  'tte_clean': time_to_exclusion(wc, s, N, rem_c.get(c)),
                  'tte_smoothed': time_to_exclusion(wa, s, N, rem_a.get(c), smooth=K),
                  'tte_smoothed_clean': time_to_exclusion(wc, s, N, rem_c.get(c), smooth=K),
                  'retained': ra, 'retained_clean': rc,
                  'retained_vs_clean': ra['post_mean'] / rc['post_mean'] if rc['post_mean'] > 0 else float('nan')}
        for name in ('trust', 'q_applied'):
            if (att / (name + '.csv')).exists():
                xa, xc = client_series(att, name, c), client_series(clean, name, c)
                per[c][name] = {'pre_mean': float(xa[:s].mean()) if s > 0 else float('nan'),
                                'first_K_mean': float(xa[s:s + K].mean()),
                                'clean_first_K_mean': float(xc[s:s + K].mean())}
    honest = [c for c in range(N) if c not in mal] if st['algorithm'] == 'rffl' else None
    # a diverged attacked run stops early (run_fl, 2026-12-06): its last evaluation stands in for any later round and
    # is compared with the clean run at the nominal round
    div = sa.get('diverged')
    last_a = sa['final']['round'] if div else T
    damage = {}
    for label, r in (('window', r_win), ('final', T)):
        ra = min(r, last_a)
        ma, mc = matched_metrics(att, ra, honest), matched_metrics(clean, r, honest)
        damage[label] = {'round': r, 'round_attacked': ra,
                         **{'d_' + m: ma[m] - mc[m] for m in DAMAGE_METRICS if m in ma and m in mc}}
    return {'diverged_round': div['round'] if div else None,'attack': ai['attack'], 'algorithm': st['algorithm'], 'alpha_rep': st.get('alpha_rep'), 'N': N, 's': s,
            'T': T, 'K': K, 'mode': ai['mode'], 'attackers': mal, 'per_attacker': per, 'damage': damage,
            'honest_set': honest}
