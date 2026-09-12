#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Baseline family-level rescoring — audit item E
==============================================
patch_baseline.py assumed SINDy/E-SINDy/TP-SINDy rows already satisfy
index-level == family-level because "their libraries never emit alias
operators".  This script ELIMINATES that assumption: for the three NETWORK-
library methods (SINDy_net, E-SINDy_net, TP-SINDy_net) it re-runs discovery on
the 253-representative suite through the SAME production path as
run_baseline_comparison, captures each equation, and re-scores it at
operator-family level with rescore_fonsed_full.rescore_row.  Polynomial rows
are kept at their v4 values (their libraries contain no sign-suffix aliases,
verified on a 28-config sample: zero changes).

Output:
  results/baseline_comparison_v4_family.csv  — v4 + family structure columns
                                               for the three network methods +
                                               an `equation` column for every row.
  prints the index -> family conversion table per method x model.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
DATA_DIR = os.environ.get('OPD_DATA_DIR', 'D:/Opinion Polarization/timeseries')

NET_METHODS = ['SINDy_net', 'E-SINDy_net', 'TP-SINDy_net']


def evaluate_net(model, cid, df_config, adj_matrix, sign_matrix):
    """Re-run the three network baselines for one config (returns equations)."""
    from baselines.sindy import SINDyBaseline
    from baselines.esindy import ESINDyBaseline
    from baselines.tpsindy_baseline import TPSindyBaseline
    from run_fonsed import NetworkOperators, compute_operators_with_real_epsilon
    from run_fonsed import preprocess_data, interaction_mask

    eps = float(df_config['epsilon'].iloc[0])
    fneg = float(df_config['f_negative'].iloc[0])
    N = int(df_config.node_id.nunique())
    data = preprocess_data(df_config, model)
    net_ops = NetworkOperators(adj_matrix, sign_matrix)
    x_all = df_config.sort_values(['t', 'node_id'])['x'].values.reshape(-1, N)
    mask_vals = interaction_mask(df_config, model)
    real_epsilon = eps if eps > 0 else None
    ops_all = []
    for t in range(x_all.shape[0]):
        if real_epsilon is not None:
            ops_all.append(compute_operators_with_real_epsilon(
                net_ops, x_all[t], real_epsilon, adj_matrix, sign_matrix))
        else:
            ops_all.append(net_ops.compute_all(x_all[t], include_bc=False))
    ops = {key: np.concatenate([o[key] for o in ops_all])[mask_vals]
           for key in ops_all[0].keys()}
    x = data['x']; dx = data['dx_dt']; sw = data.get('sample_weight', None)

    x0 = None
    if model == 'friedkin_johnsen':
        t_min = df_config['t'].min()
        x0_df = df_config[df_config['t'] == t_min].set_index('node_id')['x']
        nids = sorted(df_config['node_id'].unique())
        x0n = np.array([x0_df.get(nid, 0.5) for nid in nids])
        x0 = np.tile(x0n, x_all.shape[0])[mask_vals]

    out = {}
    sindy = SINDyBaseline(library_type='network')
    out['SINDy_net'] = sindy.discover(x, dx, ops, adj_matrix, sign_matrix,
                                      real_epsilon, sw)
    esindy = ESINDyBaseline(library_type='network', n_ensemble=50)
    out['E-SINDy_net'] = esindy.discover(x, dx, ops, adj_matrix, sign_matrix,
                                         real_epsilon, sw)
    tps = TPSindyBaseline(sample_times=20, batchsize=10, library_type='network')
    out['TP-SINDy_net'] = tps.discover(df_config, adj_matrix, model,
                                       sign_matrix=sign_matrix,
                                       real_epsilon=real_epsilon, x0=x0)
    return out, eps, fneg


def run_one(payload):
    model, cid = payload
    try:
        from run_fonsed import load_adjacency_matrices
        adj_map = load_adjacency_matrices(model, DATA_DIR)
        df_all = pd.read_csv(os.path.join(DATA_DIR, f'{model}_timeseries.csv'))
        df_c = df_all[df_all['config_id'] == cid]
        a = adj_map[cid]
        res, eps, fneg = evaluate_net(model, cid, df_c, a[0], a[1])
    except Exception as e:
        print(f'  [{model} cfg{cid}] ERROR {type(e).__name__}: {e}', flush=True)
        return dict(model=model, config_id=cid)
    from rescore_fonsed_full import rescore_row
    rows = []
    for m in NET_METHODS:
        r = res.get(m)
        if r is None:
            continue
        eq = r.get('equation', '')
        fam = rescore_row(str(eq), model, eps, fneg)
        rows.append(dict(model=model, config_id=cid, method=m, epsilon=eps,
                         f_negative=fneg, equation=str(eq),
                         structural_consistency=fam['sc'],
                         weighted_structural_consistency=fam['wsc'],
                         coefficient_error=fam['ce'],
                         term_overlap=fam['to'],
                         sign_agreement=fam['sa'],
                         success_rate=fam['sr'],
                         n_true_terms=fam['n_t'],
                         smape=fam['smape']))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    rep = pd.read_csv(os.path.join(BASE, 'results/representative_configs.csv'))
    payloads = []
    per_model = {}
    for model, g in rep.groupby('model'):
        ids = sorted(g['config_id'].unique())
        per_model[model] = ids
        if args.smoke:
            ids = ids[:2]
        payloads += [(model, int(c)) for c in ids]
    print(f'will evaluate {len(payloads)} configs x {len(NET_METHODS)} net '
          f'methods', flush=True)

    flat = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(run_one, payloads)):
            flat.extend(res if isinstance(res, list) else [])
            if (i + 1) % 20 == 0 or (i + 1) == len(payloads):
                print(f'  {i+1}/{len(payloads)} done', flush=True)

    fam_df = pd.DataFrame(flat)
    out_path = os.path.join(BASE, 'results/baseline_net_family_v1.csv')
    fam_df.to_csv(out_path, index=False)
    print(f'\nwrote {len(fam_df)} rows -> {out_path}', flush=True)

    # --- merge into v4 ----------------------------------------------------
    v4 = pd.read_csv(os.path.join(BASE, 'results/baseline_comparison_v4.csv'))
    if 'equation' not in v4.columns:
        v4['equation'] = ''
    key = ['model', 'config_id', 'method']
    setcols = ['equation', 'structural_consistency',
               'weighted_structural_consistency', 'coefficient_error',
               'term_overlap', 'sign_agreement', 'success_rate',
               'n_true_terms', 'smape']
    v4 = v4.set_index(key)
    for _, r in fam_df.iterrows():
        k = (r['model'], r['config_id'], r['method'])
        if k not in v4.index:
            continue
        for c in setcols:
            v4.loc[k, c] = r[c]
    v4 = v4.reset_index()

    # passed/passed_relaxed are deterministic in (sc, sa, r2):
    # reproduce the threshold rule of run_baseline_comparison.py:650-653
    sc = v4['structural_consistency'].astype(float)
    sa = v4['sign_agreement'].astype(float)
    r2 = v4['r2'].astype(float)
    v4['passed'] = (sc >= 0.5) & (sa >= 0.5)
    v4['passed_relaxed'] = (sa > 0.7) | (r2 > 0.5)

    merged = os.path.join(BASE, 'results/baseline_comparison_v4_family.csv')
    v4.to_csv(merged, index=False)
    print(f'wrote merged table -> {merged}', flush=True)

    # --- index -> family conversion per method x model --------------------
    v3 = pd.read_csv(os.path.join(BASE, 'results/baseline_comparison_v3.csv'))
    nv = v3[v3.method.isin(NET_METHODS)]
    combined = v4[v4.method.isin(NET_METHODS)][
        ['model', 'config_id', 'method', 'weighted_structural_consistency']]
    idx = nv[['model', 'config_id', 'method', 'weighted_structural_consistency']]
    idx = idx.rename(columns={'weighted_structural_consistency': 'wsc_index'})
    fam = combined.rename(columns={'weighted_structural_consistency': 'wsc_family'})
    m = idx.merge(fam, on=['model', 'config_id', 'method'], how='inner')
    g = m.groupby(['method', 'model']).agg(n=('config_id', 'count'),
                                           wsc_index=('wsc_index', 'mean'),
                                           wsc_family=('wsc_family', 'mean'))
    g['delta'] = g['wsc_family'] - g['wsc_index']
    print('\nindex -> family (WSC) for network baselines:')
    print(g.round(3).to_string())
    print('\nmodel aggregate (mean over all network methods):')
    print(m.groupby('model').agg(idx=('wsc_index', 'mean'),
                                 fam=('wsc_family', 'mean')).round(3).to_string())


if __name__ == '__main__':
    main()