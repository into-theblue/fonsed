#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Probe v2: internal epsilon-selection WITH parity guard, full candidate scores recorded.

For every (config, supplied eps') in epsilon_sensitivity_all_v1.csv:
  * run the EXACT production pipeline at the supplied eps'  -> incumbent (S0)
  * run it at each candidate eps in the canonical grid {0.1,0.2,0.3,0.5}
  * record EVERY candidate's forward-validated composite score
          score = r2_full - 0.5*forward_nrmse   (non-finite -> -inf)

The parity guard itself is NOT applied here -- it is evaluated post hoc in
_analyze_guard.py over a margin grid, using the recorded per-candidate scores,
so the margin is chosen from data rather than guessed (`replace iff
score_c > score_S0 + margin`, incumbent retained otherwise).

Outputs (one pair per model, run with --model):
  results/validation/eps_probe_v2_incumbent_<model>.csv
  results/validation/eps_probe_v2_candidates_<model>.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
DATA_DIR = os.path.join(BASE, 'deploy', 'data')

from run_fonsed import run_fonsed_pipeline, load_adjacency_matrices
from rescore_fonsed_full import rescore_row

CAND = [0.1, 0.2, 0.3, 0.5]
EPS_MODELS = ['hk', 'continuous_deffuant', 'relative_agreement', 'bc_repulsion']


def score_of(best):
    r2 = best.get('r2_full', np.nan)
    fnr = best.get('forward_nrmse', np.inf)
    fnr = fnr if np.isfinite(fnr) else np.inf
    if not np.isfinite(r2):
        return -np.inf
    return float(r2 - 0.5 * fnr)


def snap(best):
    eq = best.get('equation', '') or ''
    return (len(best.get('active_indices') or []), best.get('r2_full', np.nan),
            eq, score_of(best))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=EPS_MODELS, default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    base = pd.read_csv(os.path.join(BASE, 'results/validation/epsilon_sensitivity_all_v1.csv'))
    models = [args.model] if args.model else EPS_MODELS
    sub = base[base['model'].isin(models)].copy()
    sub = sub.drop_duplicates(['model', 'config_id', 'eps_prime']).reset_index(drop=True)
    if args.limit:
        sub = sub.head(args.limit)
    print(f'[{",".join(models)}] {len(sub)} (config, eps_prime) rows', flush=True)

    inc_cols = ['model', 'config_id', 'epsilon', 'f_negative', 'eps_prime',
                's0_nt', 's0_r2', 's0_eq', 's0_score']
    can_cols = ['model', 'config_id', 'eps_prime', 'cand', 'c_nt', 'c_r2',
                'c_score', 'c_finite', 'c_eq', 'c_sc_true', 'c_wsc_true']
    inc, can = [], []
    for model in models:
        df_all = pd.read_csv(os.path.join(DATA_DIR, f'{model}_timeseries.csv'))
        adj = load_adjacency_matrices(model, DATA_DIR)
        for _, r in sub[sub['model'] == model].iterrows():
            cid = int(r['config_id']); ep = float(r['epsilon']); fneg = float(r['f_negative']); pp = float(r['eps_prime'])
            df_c = df_all[df_all['config_id'] == cid].copy()
            if len(df_c) == 0:
                continue
            # incumbent: pipeline at the supplied bound
            df_e = df_c.copy(); df_e['epsilon'] = pp
            s0 = snap(run_fonsed_pipeline(cid, df_e, model, adj_matrices=adj, verbose=False)['discovery']['best'])
            inc.append([model, cid, ep, fneg, pp, *s0])
            # candidates over the canonical grid
            for cand in CAND:
                df_e = df_c.copy(); df_e['epsilon'] = cand
                b = run_fonsed_pipeline(cid, df_e, model, adj_matrices=adj, verbose=False)['discovery']['best']
                nt, r2, eq, sc_ = snap(b)
                fin = bool(np.isfinite(b.get('forward_nrmse', np.inf)))
                o = rescore_row(eq, model, ep, fneg)
                can.append([model, cid, pp, cand, nt, r2, sc_, fin, eq, o['sc'], o['wsc']])
                del df_e, b
            del df_c, s0
        print(f'  [{model}] done', flush=True)

    path = lambda name: os.path.join(BASE, 'results/validation', name)
    tag = args.model if args.model else 'all'
    pd.DataFrame(inc, columns=inc_cols).to_csv(path(f'eps_probe_v2_incumbent_{tag}.csv'), index=False)
    pd.DataFrame(can, columns=can_cols).to_csv(path(f'eps_probe_v2_candidates_{tag}.csv'), index=False)
    print(f'wrote incumbent({len(inc)}) + candidates({len(can)}) for tag={tag}', flush=True)


if __name__ == '__main__':
    main()