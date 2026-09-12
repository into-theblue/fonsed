#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cross-Topology Generalization Experiment
=========================================
Learn an equation with FONSED on one network topology (e.g. WS), then test it
on the OTHER topologies (BA, ER) of the same model. If the discovered equation
generalizes across topologies (keeps high R2 / low forward-NRMSE), it means the
method captured the model's *dynamics* rather than a specific network instance.

For each model, for each training topology, we discover one equation, then
evaluate it on representative configs from the other two topologies by:
  1. R² of predicted dx/dt vs true dx/dt on the test data
  2. Forward-simulation NRMSE (via ForwardSimEvaluator)

Usage:
    python run_cross_topology.py \
        --models altafini friedkin_johnsen degroot_friedkin hk \
                 continuous_deffuant relative_agreement bc_repulsion \
        --data-dir /path/to/timeseries \
        --config-file results/representative_configs.csv \
        --n-test 5 \
        --output results/cross_topology.csv
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_fonsed import run_fonsed_pipeline
from run_curriculum_discovery import load_adjacency_matrices
from evaluator import ForwardSimEvaluator

TOPOLOGIES = ['WS', 'BA', 'ER']

# Models whose true dynamics use the SIGNED Laplacian L_s (or a signed
# bounded-confidence operator such as hk's L_eps_s). For them a sign-free
# training config (f_negative=0) makes the signed operator unidentifiable: the
# regression picks the unsigned form (numerically identical when no negative
# edges exist) and the discovered equation fails on signed test configs.
# Training configs with f_negative>0 are required for sign identifiability.
SIGNED_LAPLACIAN_MODELS = {'degroot_friedkin', 'altafini', 'friedkin_johnsen',
                            'hk'}


def build_x_all_timesteps(df_config):
    """Build list of per-timestep opinion vectors from a config's rows."""
    N = df_config.node_id.nunique()
    df_sorted = df_config.sort_values(['t', 'node_id'])
    x_all = df_sorted['x'].values.reshape(-1, N)
    n_forward = 20
    return [x_all[t] for t in range(min(x_all.shape[0], n_forward + 1))]


def learn_equation(model, train_cfg, df_config, adj_matrices):
    """Run FONSED on one config and return the method_result dict."""
    adj_sign = adj_matrices.get(train_cfg)
    if adj_sign is None:
        return None
    adj = adj_sign[0] if adj_sign.ndim == 3 else adj_sign
    sign = adj_sign[1] if adj_sign.ndim == 3 else None
    adj_mat = {train_cfg: (adj, sign)} if sign is not None else {train_cfg: adj}

    result = run_fonsed_pipeline(
        train_cfg, df_config, model_name=model, adj_matrices=adj_mat,
        verbose=False, use_nn=True,
        no_l1_norm=False,  # final method: still evaluates; keep default
    )
    best = result['discovery']['best']
    return {
        'coeffs': best.get('coeffs', np.array([])),
        'active_indices': best.get('active_indices', []),
        'term_names': best.get('term_names', []),
        'equation': best.get('equation', '0'),
    }


def predict_r2(method_result, df_config, adj_matrices, cfg):
    """R² of the discovered equation's dx prediction on a test config.

    Uses the EXACT same per-timestep operator construction + masking as FONSED
    training (``rebuild_setup``), and builds Theta with FONSED's own
    ``_build_theta_from_names`` so NN-generated terms (soft_boundary_eps,
    L*I(|L|<eps), x - x0, ...) are NOT silently zeroed (the bug in a naive
    evaluator-style inline theta).
    """
    import numpy as np
    from patch_fonsed_forward import rebuild_setup
    from run_fonsed import _build_theta_from_names

    model = df_config['model'].iloc[0]
    active = method_result['active_indices']
    term_names = method_result['term_names']
    coeffs = method_result['coeffs']
    if len(active) == 0 or len(term_names) == 0:
        return float('nan')

    adj_sign = adj_matrices.get(cfg)
    if adj_sign is None:
        return float('nan')
    adj = adj_sign[0] if adj_sign.ndim == 3 else adj_sign
    sign = adj_sign[1] if adj_sign.ndim == 3 else None
    if adj is None or sign is None:
        return float('nan')

    try:
        x, dx_true, sw, ops, real_epsilon, x0, _, _ = rebuild_setup(
            df_config, adj, sign, model)
    except Exception:
        return float('nan')

    # Only the ACTIVE columns matter for prediction. Building theta for the
    # full candidate list would return None if ANY inactive candidate term is
    # unknown to the constructor (over-strict full-or-nothing design), so we
    # build theta for the active names only.
    active_names = [term_names[i] for i in active]
    ops_full = dict(ops)
    if x0 is not None:
        ops_full['x0'] = x0
    Theta = _build_theta_from_names(x, ops_full, active_names)
    if Theta is None or Theta.shape[1] != len(active):
        return float('nan')
    dx_pred = Theta @ coeffs[active]
    ss_res = np.sum((dx_true - dx_pred) ** 2)
    ss_tot = np.sum((dx_true - np.mean(dx_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')


def forward_nrmse(method_result, df_config, adj_matrices, cfg):
    """Forward-simulation NRMSE of the discovered equation on a test config."""
    active = method_result['active_indices']
    term_names = method_result['term_names']
    if len(active) == 0 or len(term_names) == 0:
        return float('inf')
    adj_sign = adj_matrices.get(cfg)
    if adj_sign is None:
        return float('inf')
    adj = adj_sign[0] if adj_sign.ndim == 3 else adj_sign
    sign = adj_sign[1] if adj_sign.ndim == 3 else None
    eps = float(df_config.epsilon.iloc[0])

    x_all_ts = build_x_all_timesteps(df_config)
    if len(x_all_ts) < 2:
        return float('inf')
    x_init = x_all_ts[0]
    x_true = x_all_ts[:len(x_all_ts)]
    ev = ForwardSimEvaluator(adj, sign, eps)
    return ev.compute(method_result, x_init, x_true_trajectory=x_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True,
                    help='Model names to evaluate')
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--config-file', default='results/representative_configs.csv')
    ap.add_argument('--n-test', type=int, default=5,
                    help='Number of test configs per (model, test-topology)')
    ap.add_argument('--output', default='results/cross_topology.csv')
    ap.add_argument('--prefer-signed', action='store_true',
                    help='Prefer training configs with f_negative>0 so L_s is '
                         'identifiable (auto-on for signed-Laplacian models: '
                         'degroot_friedkin/altafini/friedkin_johnsen)')
    args = ap.parse_args()

    # Load representative config ids per model+topology
    rep = pd.read_csv(args.config_file)
    rep_ids = {m: set(rep[rep.model == m].config_id) for m in args.models}

    all_rows = []
    for model in args.models:
        df = pd.read_csv(os.path.join(args.data_dir, f'{model}_timeseries.csv'))
        adj_matrices = load_adjacency_matrices(model, args.data_dir)

        # Group configs by topology
        cfg_topo = {}
        for cid, g in df.groupby('config_id'):
            topo = g['topology'].iloc[0]
            if topo in TOPOLOGIES:
                cfg_topo.setdefault(topo, []).append(cid)

        # Sign identifiability: prefer signed configs for signed-Laplacian
        # models. Without negative edges L_s == L numerically -> regression
        # cannot recover L_s, and the equation fails on signed test configs
        # (degroot cross-topology R2 = -25..-29 in the original run).
        prefer_signed = args.prefer_signed or model in SIGNED_LAPLACIAN_MODELS
        fneg_by_cfg = {}
        if prefer_signed and 'f_negative' in df.columns:
            fneg_by_cfg = dict(
                df.groupby('config_id')['f_negative'].first())

        if adj_matrices is None:
            print(f"  [SKIP] {model}: no adjacency matrices")
            continue

        print(f"\n=== Model: {model} ===")
        for train_topo in TOPOLOGIES:
            train_cfgs = [c for c in cfg_topo.get(train_topo, [])
                          if c in rep_ids.get(model, set())]
            if not train_cfgs:
                train_cfgs = cfg_topo.get(train_topo, [])
            if prefer_signed and fneg_by_cfg:
                signed = [c for c in train_cfgs if fneg_by_cfg.get(c, 0) > 0]
                if signed:
                    train_cfgs = signed
                else:
                    # representative set sign-free for this topology: fall
                    # back to any signed config in the topology so L_s stays
                    # identifiable across ALL three training topologies.
                    signed_any = [c for c in cfg_topo.get(train_topo, [])
                                  if fneg_by_cfg.get(c, 0) > 0]
                    if signed_any:
                        train_cfgs = signed_any
            if not train_cfgs:
                print(f"  [SKIP] {model} {train_topo}: no training config")
                continue

            train_cfg = train_cfgs[0]
            df_train = df[df.config_id == train_cfg].copy()
            # Discovered equations embed config parameters (epsilon in
            # L_eps_<eps> operator names). To measure TOPOLOGY generalization
            # (not parameter mismatch), only test on configs with the SAME
            # epsilon as the training config.
            train_eps = float(df_train['epsilon'].iloc[0])
            t0 = time.time()
            method_result = learn_equation(model, train_cfg, df_train, adj_matrices)
            if method_result is None:
                print(f"  [FAIL] {model} train on {train_topo} cfg {train_cfg}")
                continue
            print(f"  Train {train_topo} (cfg {train_cfg}, eps={train_eps}): "
                  f"{method_result['equation'][:60]} [{time.time()-t0:.0f}s]")

            for test_topo in TOPOLOGIES:
                if test_topo == train_topo:
                    continue
                # Test candidates: ANY config in this topology with the same
                # epsilon as training (not only the representative handful —
                # the reps are parameter-sparse so same-eps matches can vanish).
                cand = [c for c in cfg_topo.get(test_topo, [])
                        if abs(float(df[df.config_id == c]['epsilon'].iloc[0])
                               - train_eps) < 1e-9]
                test_cfgs = cand[:args.n_test]
                if not test_cfgs:
                    print(f"    test {test_topo}: no configs")
                    continue
                r2s, nrmses = [], []
                for test_cfg in test_cfgs:
                    df_test = df[df.config_id == test_cfg].copy()
                    r2 = predict_r2(method_result, df_test, adj_matrices, test_cfg)
                    nr = forward_nrmse(method_result, df_test, adj_matrices, test_cfg)
                    if np.isfinite(r2):
                        r2s.append(r2)
                    if np.isfinite(nr):
                        nrmses.append(nr)
                mean_r2 = np.mean(r2s) if r2s else float('nan')
                mean_nrmse = np.mean(nrmses) if nrmses else float('inf')
                print(f"    {train_topo}->{test_topo}: R2={mean_r2:.4f}  fwd_nrmse={mean_nrmse:.3f}  (n={len(r2s)})")
                all_rows.append({
                    'model': model, 'train_topo': train_topo, 'test_topo': test_topo,
                    'r2': mean_r2, 'forward_nrmse': mean_nrmse, 'n_test': len(r2s),
                    'equation': method_result['equation'],
                })

    if all_rows:
        out = pd.DataFrame(all_rows)
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f"\nSaved: {args.output}")

        # Summary: mean diagonal vs cross
        print("\n=== Cross-topology R2 summary (mean over models) ===")
        piv = out.pivot_table(index='train_topo', columns='test_topo',
                              values='r2', aggfunc='mean').reindex(
                              index=TOPOLOGIES, columns=TOPOLOGIES)
        print(piv.round(4).to_string())


if __name__ == '__main__':
    main()