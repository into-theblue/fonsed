#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Probe: internal epsilon-selection (forward-validated grid) on the 350-run subset.

For every (config, supplied eps') in epsilon_sensitivity_all_v1.csv, run the EXACT
production pipeline once per candidate eps in the canonical confidence-bound grid
{0.1, 0.2, 0.3, 0.5}, pick the candidate maximizing the forward-validated composite
score  score = r2_full - 0.5 * forward_nrmse   (non-finite forward -> worst),
then rescore the chosen equation against the TRUE eps (rescore_row).

This tests whether an internal eps-search recovers the true bound when a wrong one
is supplied, WITHOUT doctoring any metric -- selection uses the paper's own
forward-validated composite, not plain R2 (which is documented to admit spurious
invented-threshold models, Sec. 4.1).

Output: results/validation/epsilon_selection_probe.csv  (one row per
model x config_id x eps_prime; adds chosen_eps and selection-scored SC/WSC).

Usage:
    python run_eps_selection_probe.py --model hk                  # per-model (~28-96 min)
    python run_eps_selection_probe.py --model hk --limit 2        # smoke: 2 rows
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

CAND = [0.1, 0.2, 0.3, 0.5]                      # canonical confidence bounds
EPS_MODELS = ['hk', 'continuous_deffuant', 'relative_agreement', 'bc_repulsion']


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

    rows = []
    for model in models:
        df_all = pd.read_csv(os.path.join(DATA_DIR, f'{model}_timeseries.csv'))
        adj = load_adjacency_matrices(model, DATA_DIR)
        grp = sub[sub['model'] == model]
        for _, r in grp.iterrows():
            cid = int(r['config_id']); ep = float(r['epsilon']); fneg = float(r['f_negative']); pp = float(r['eps_prime'])
            df_c = df_all[df_all['config_id'] == cid].copy()
            if len(df_c) == 0:
                continue
            best_score, best_nt, best_row = -np.inf, np.inf, None
            for cand in CAND:
                df_e = df_c.copy(); df_e['epsilon'] = cand
                res = run_fonsed_pipeline(cid, df_e, model, adj_matrices=adj, verbose=False)
                b = res['discovery']['best']
                r2 = b.get('r2_full', np.nan)
                fnr = b.get('forward_nrmse', np.inf)
                fnr = fnr if np.isfinite(fnr) else np.inf
                score = (r2 - 0.5 * fnr) if np.isfinite(r2) else -np.inf
                nt = int(len(b.get('active_indices') or []))
                if score > best_score or (abs(score - best_score) < 1e-12 and nt < best_nt):
                    best_score, best_nt, best_row = score, nt, (cand, b)
                del df_e, res, b
            ch_eps, best = best_row
            eq = best.get('equation', '')
            o = rescore_row(eq, model, ep, fneg)
            rows.append(dict(model=model, config_id=cid, epsilon=ep, f_negative=fneg,
                             eps_prime=pp, chosen_eps=ch_eps, chosen_n_terms=int(len(best.get('active_indices') or [])),
                             chosen_r2_full=best.get('r2_full', np.nan),
                             chosen_score=best_score,
                             chosen_eq=eq,
                             sc_family_sel=o['sc'], wsc_family_sel=o['wsc'],
                             coeff_err_family_sel=o['ce']))
            del df_c, best_row, best
        print(f'  [{model}] done ({len([x for x in rows if x["model"] == model])} rows)', flush=True)

    out = pd.DataFrame(rows)
    # join the no-selection baseline from the submitted input
    no = sub[['model', 'config_id', 'eps_prime', 'sc_family', 'wsc_family', 'coeff_err_family']].copy()
    no = no.rename(columns={'sc_family': 'sc_family_nosel', 'wsc_family': 'wsc_family_nosel',
                            'coeff_err_family': 'coeff_err_family_nosel'})
    out = out.merge(no, on=['model', 'config_id', 'eps_prime'], how='left')
    tag = args.model if args.model else 'all'
    out_path = os.path.join(BASE, 'results/validation',
                            f'epsilon_selection_probe_{tag}_v1.csv')
    out.to_csv(out_path, index=False)
    print(f'\nwrote {len(out)} rows -> {out_path}', flush=True)


if __name__ == '__main__':
    main()