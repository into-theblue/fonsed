#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ε-sensitivity of FONSED discovery (audit item A)
================================================
For a sample of representative configs of the four ε-models (hk,
continuous_deffuant, relative_agreement, bc_repulsion), rerun the EXACT
production pipeline (run_fonsed_pipeline, seed 42) with the confidence bound
overridden to ε' on a grid; record how family-level structure and fidelity
degrade as ε' moves away from the true ε.  Uses the same data files, same
operator code, same NN guidance — zero-code-change reuse of the pipeline.

Output: results/validation/epsilon_sensitivity_v1.csv

Usage:
    python run_epsilon_sensitivity.py --smoke           # 2 configs, 3 eps', prints keys
    python run_epsilon_sensitivity.py                   # full sample, writes CSV
"""
import argparse
import os
import glob
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
if os.path.basename(sys.argv[0]) != 'run_epsilon_sensitivity.py':
    # imported from elsewhere (e.g. subagent sandbox); keep BASE as project root
    BASE = BASE

DATA_DIR = os.environ.get('OPD_DATA_DIR', 'D:/Opinion Polarization/timeseries')

from run_fonsed import run_fonsed_pipeline, load_adjacency_matrices
from rescore_fonsed_full import rescore_row

EPS_MODELS = ['hk', 'continuous_deffuant', 'relative_agreement', 'bc_repulsion']
GRID_VALUES = [0.1, 0.2, 0.3, 0.5]          # the confidence bounds in the paper
DELTA = 0.05                                 # near-eps decoys used by the library
EPS_GRID = sorted(GRID_VALUES + [v + DELTA for v in GRID_VALUES]
                  + [v - DELTA for v in GRID_VALUES] + [0.15, 0.25, 0.45])


def eps_grid_for(eps):
    """≤5 values: {eps, eps±0.05, and the two nearest canonical grid values}."""
    cand = {eps, round(eps - DELTA, 3), round(eps + DELTA, 3)}
    for g in GRID_VALUES:                     # nearest canonical values
        cand.add(g)
    return sorted(c for c in cand if c > 0.0)[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--model', choices=EPS_MODELS, default=None,
                    help='restrict to one model (enables 4-way parallel split)')
    args = ap.parse_args()

    models = [args.model] if args.model else EPS_MODELS
    tag = args.model if args.model else 'all'
    rep = pd.read_csv(os.path.join(BASE, 'results/representative_configs.csv'))
    rows = []
    for model in models:
        sub = rep[rep['model'] == model]
        if args.smoke:
            pick = sub.groupby(['epsilon']).head(1)   # 4 canvases, one f_neg each
            pick = pick.groupby('epsilon').head(1)
        else:
            # up to 2 configs per (eps, f_neg) stratum -> 4 eps × 2 f_neg × 2 = 16/model
            pick = sub.groupby(['epsilon', 'f_negative']).head(2)
        picks = sorted(int(x) for x in pick['config_id'].unique())
        print(f'[{model}] {len(picks)} configs: {picks}', flush=True)
        data_path = os.path.join(DATA_DIR, f'{model}_timeseries.csv')
        if not os.path.exists(data_path):
            print(f'  MISSING {data_path}', flush=True)
            continue
        adj = load_adjacency_matrices(model, DATA_DIR)
        df_all = pd.read_csv(data_path)
        for cid in picks:
            df_c = df_all[df_all['config_id'] == cid]
            if len(df_c) == 0:
                print(f'  cfg {cid}: no rows', flush=True)
                continue
            eps = float(df_c['epsilon'].iloc[0])
            fneg = float(df_c['f_negative'].iloc[0])
            grid = eps_grid_for(eps)
            for ep2 in grid:
                df_e = df_c.copy()
                df_e['epsilon'] = ep2
                res = run_fonsed_pipeline(cid, df_e, model,
                                          adj_matrices=adj, verbose=False)
                best = res['discovery']['best']
                eq = best.get('equation', '')
                r2f = best.get('r2_full', float('nan'))
                act = best.get('active_indices', [])
                n_terms = int(len(act) if act is not None else 0)
                if args.smoke:
                    print(f'  cfg{cid} eps={eps}: => eps\'={ep2:.3f} '
                          f'r2_full={r2f:.4f} n_terms={n_terms} '
                          f'keys={sorted(best.keys())[:12]}', flush=True)
                out = rescore_row(str(eq), model, eps, fneg)
                rows.append(dict(model=model, config_id=cid, epsilon=eps,
                                 f_negative=fneg, eps_prime=ep2,
                                 r2_full=r2f, n_terms=n_terms,
                                 wsc_family=out['wsc'], sc_family=out['sc'],
                                 coeff_err_family=out['ce'], smape_family=out['smape']))
                del df_e, res, best
            if args.smoke:
                return   # one canvas suffices for smoke
    out_df = pd.DataFrame(rows)
    out_path = os.path.join(BASE, 'results/validation',
                            f'epsilon_sensitivity_{tag}_v1.csv')
    out_df.to_csv(out_path, index=False)
    print(f'\nwrote {len(out_df)} rows -> {out_path}', flush=True)


if __name__ == '__main__':
    main()