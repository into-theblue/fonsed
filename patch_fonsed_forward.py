#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Patch FONSED forward-NRMSE in an existing baseline comparison CSV.
================================================================

The ForwardSimEvaluator used for the full 253-config run silently zeroed Theta
columns for NN-generated terms FONSED discovers (soft_boundary_eps,
L*I(|L|<eps), L*I(|L|>=eps), x0 anchors), which erased the predicted dynamics
and inflated FONSED's forward-NRMSE. The evaluator now overlays FONSED's own
theta constructor (see evaluator.py). This script re-runs ONLY FONSED discovery
+ forward simulation per config and rewrites the FONSED rows of an existing
baseline_comparison.csv — avoiding a full re-run of all 7 methods.

Usage:
    python patch_fonsed_forward.py --csv results/validation/baseline_comparison.csv \
        --data-dir data/timeseries [--models hk friedkin_johnsen ...]
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_fonsed import NetworkOperators, compute_operators_with_real_epsilon
from run_baseline_comparison import (
    FONSEDBaseline, ForwardSimEvaluator, load_adjacency_matrices,
    preprocess_data,
)
from run_curriculum_discovery import interaction_mask


def rebuild_setup(df_config, adj_matrix, sign_matrix, model_name):
    """Mirror run_single_config_baseline's data/ops/x0 setup (lines 393-441)."""
    eps = df_config.epsilon.iloc[0]
    N = int(df_config.node_id.nunique())

    # Preprocess (masked rows, sample weights) — same as every method
    data = preprocess_data(df_config, model_name)
    x = data['x']
    dx_dt = data['dx_dt']
    sw = data.get('sample_weight')

    # Per-timestep network operators on the FULL grid, flattened + masked
    net_ops = NetworkOperators(adj_matrix, sign_matrix)
    n_nodes = N
    x_all = df_config['x'].values.reshape(-1, n_nodes)
    mask_vals = interaction_mask(df_config, model_name)
    real_epsilon = eps if eps > 0 else None

    ops_all = []
    for t in range(x_all.shape[0]):
        if real_epsilon is not None:
            ops_all.append(compute_operators_with_real_epsilon(
                net_ops, x_all[t], real_epsilon, adj_matrix, sign_matrix))
        else:
            ops_all.append(net_ops.compute_all(x_all[t], include_bc=False))
    ops = {k: np.concatenate([o[k] for o in ops_all])[mask_vals]
           for k in ops_all[0]}

    # FJ x0 (per-node initial opinions) — same construction as pipeline
    x0 = None
    if model_name == 'friedkin_johnsen':
        t_min = df_config['t'].min()
        x0_df = df_config[df_config['t'] == t_min].set_index('node_id')['x']
        node_ids = sorted(df_config['node_id'].unique())
        x0_node = np.array([x0_df.get(nid, 0.5) for nid in node_ids])
        n_t = x_all.shape[0]
        x0_rep = np.tile(x0_node, n_t)
        x0 = x0_rep[mask_vals]

    # Forward-simulation trajectory (n_forward + 1 timesteps, default 20)
    df_sorted = df_config.sort_values(['t', 'node_id'])
    x_all_sorted = df_sorted['x'].values.reshape(-1, N)
    n_forward = 20
    x_all_timesteps = [x_all_sorted[t]
                       for t in range(min(x_all_sorted.shape[0], n_forward + 1))]
    x_init = x_all_timesteps[0]

    return x, dx_dt, sw, ops, real_epsilon, x0, x_init, x_all_timesteps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results/validation/baseline_comparison.csv',
                    help='Existing results CSV to repair (read-only)')
    ap.add_argument('--out', default=None,
                    help='Output path (default: <csv>.patched.csv). The input '
                         'CSV is NEVER modified in place.')
    ap.add_argument('--data-dir', default='D:/Opinion Polarization/timeseries')
    ap.add_argument('--models', nargs='*', default=None,
                    help='Restrict to these models (default: all in CSV)')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    out_path = args.out or args.csv.rsplit('.csv', 1)[0] + '.patched.csv'

    df = pd.read_csv(args.csv)
    print(f"[patch] loaded {len(df)} rows from {args.csv}")
    print(f"[patch] methods present: {sorted(df.method.unique())}")

    # Rows to patch: FONSED only
    idx = df.index[df.method == 'FONSED']
    if args.models:
        idx = idx[df.loc[idx, 'model'].isin(args.models)]
    print(f"[patch] patching {len(idx)} FONSED rows")

    # Group by config to avoid re-loading data per method row
    groups = df.loc[idx, ['model', 'config_id']].drop_duplicates().values

    paths = {
        'altafini': os.path.join(args.data_dir, 'altafini_timeseries.csv'),
        'friedkin_johnsen': os.path.join(args.data_dir, 'friedkin_johnsen_timeseries.csv'),
        'degroot_friedkin': os.path.join(args.data_dir, 'degroot_friedkin_timeseries.csv'),
        'hk': os.path.join(args.data_dir, 'hk_timeseries.csv'),
        'continuous_deffuant': os.path.join(args.data_dir, 'continuous_deffuant_timeseries.csv'),
        'relative_agreement': os.path.join(args.data_dir, 'relative_agreement_timeseries.csv'),
        'bc_repulsion': os.path.join(args.data_dir, 'bc_repulsion_timeseries.csv'),
    }

    nased = FONSEDBaseline(w_deriv=0.2, w_state=0.8)
    changed = 0
    t_start = time.time()
    cache = {}

    for i, (model, cid) in enumerate(groups):
        if model not in cache:
            cache[model] = (
                pd.read_csv(paths[model]),
                load_adjacency_matrices(model, args.data_dir),
            )
        full_df, adj_mats = cache[model]
        df_config = full_df[full_df.config_id == cid].copy()
        if len(df_config) == 0:
            print(f"    WARN: config {cid} not found, skipping")
            continue
        adj_matrix = adj_mats[cid][0] if cid in adj_mats else None
        sign_matrix = adj_mats[cid][1] if cid in adj_mats else None
        if adj_matrix is None:
            print(f"    WARN: no adjacency for {model}/{cid}, skipping")
            continue

        try:
            (x, dx_dt, sw, ops, real_epsilon, x0,
             x_init, x_all_timesteps) = rebuild_setup(
                df_config, adj_matrix, sign_matrix, model)
            res = nased.discover(x, dx_dt, ops, model,
                                 sample_weight=sw,
                                 adj_matrix=adj_matrix,
                                 sign_matrix=sign_matrix,
                                 real_epsilon=real_epsilon,
                                 x0=x0,
                                 x_all_timesteps=x_all_timesteps)
            evaluator = ForwardSimEvaluator(adj_matrix, sign_matrix, real_epsilon)
            fwd = evaluator.compute(res, x_init,
                                    x_true_trajectory=x_all_timesteps)
            mask = (df.model == model) & (df.config_id == cid) & \
                   (df.method == 'FONSED')
            df.loc[mask, 'forward_nrmse'] = fwd
            changed += mask.sum()
            if args.verbose:
                print(f"    [{i+1}/{len(groups)}] {model}/{cid}: "
                      f"new fwd={fwd:.4f}")
            elif (i + 1) % 25 == 0 or (i + 1) == len(groups):
                print(f"    [{i+1}/{len(groups)}] {time.time()-t_start:.1f}s, "
                      f"last {model}/{cid}: fwd={fwd:.4f}", flush=True)
        except Exception as e:
            print(f"    ERROR {model}/{cid}: {e}")

    print(f"[patch] updated {changed} rows in {time.time()-t_start:.1f}s")
    df.to_csv(out_path, index=False)
    print(f"[patch] saved {out_path} (input {args.csv} untouched)")

    # Quick post-patch view for patched models
    for model in sorted(set(groups[:, 0])):
        n = df[(df.model == model) & (df.method == 'FONSED')]
        print(f"  {model}: FONSED mean fwd = {n.forward_nrmse.mean():.4f} "
              f"(n={len(n)})")


if __name__ == '__main__':
    main()