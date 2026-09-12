#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TS-SPIND Baseline — MCTS tree-search discovery (audit item C)
=============================================================
Fair wrapper for Dong & Liang, "A novel tree-search based method ... in complex
network dynamics", Nonlinear Dynamics 114:333 (2026) — the release code at
``TS_FOUND/utils/ts_spind.py``.

Fairness contract (identical to TP-SINDy_net):
  * SAME per-config data: ``df_config`` with the pipeline's precomputed dx_dt.
  * SAME network-operator library as SINDy_net / E-SINDy_net / TP-SINDy_net /
    FONSED (``TPSindyBaseline.build_network_library``), so differences isolate
    the SELECTION ALGORITHM (MCTS tree search) given an identical candidate
    space and identical derivative.
  * Deterministic ``random_state=42`` (same seed family as every other method).
  * Hyperparameters are the defaults shipped in the released TS_FOUND code
    (``node_no=100, threshold=1e-3, kfold=5, weights=(0.2,0.8)``) plus a
    documented ``max_epoch``; they are NOT grid-tuned on our data.
  * GPU off (``use_gpu=False``) for reproducibility on all machines.
  * The wrapper's ``equation`` string is rendered in the same operator
    vocabulary, so ``evaluate_against_ground_truth`` works unchanged.

The MCTS prints a lot by default; ``verbose=False`` (default) silences it.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'TS_FOUND'))

from baselines.tpsindy_baseline import TPSindyBaseline


class TSSpindBaseline:
    """MCTS tree-search baseline (TS-SPIND), network-operator library."""

    def __init__(self, max_epoch: int = 60, c_param: float = 0.8,
                 beta: float = 0.05, scaling: float = 0.9,
                 threshold: float = 1e-3, kfold: int = 5,
                 random_state: int = 42, verbose: bool = False,
                 use_gpu: bool = False):
        self.max_epoch = max_epoch
        self.c_param = c_param
        self.beta = beta
        self.scaling = scaling
        self.threshold = threshold
        self.kfold = kfold
        self.random_state = random_state
        self.verbose = verbose
        self.use_gpu = use_gpu
        # library + derivative builders reused verbatim from TP-SINDy_net
        self._builder = TPSindyBaseline(library_type='network')

    def discover(self, df_config: pd.DataFrame,
                 adj_matrix: np.ndarray,
                 model_name: str = None,
                 sign_matrix: np.ndarray = None,
                 real_epsilon: float = None,
                 x0: np.ndarray = None,
                 verbose: bool = None) -> dict:
        """Run TS-SPIND on one configuration (single output dim = dx)."""
        if adj_matrix is None:
            raise ValueError('TS-SPIND requires the adjacency matrix')
        if verbose is None:
            verbose = self.verbose

        from TS_FOUND.utils.ts_spind import TS_SPIND

        df = df_config.sort_values(['t', 'node_id']).reset_index(drop=True)
        N = int(df.node_id.nunique())
        T = int(df.t.nunique())
        TimeSeries = df['x'].values.astype(float).reshape(T, N)
        dx_mat = df['dx_dt'].values.astype(float).reshape(T, N)

        # FJ true x0 (same construction as every other method)
        x0_lib = None
        if model_name == 'friedkin_johnsen':
            t_min = df['t'].min()
            x0_df = df[df['t'] == t_min].set_index('node_id')['x']
            node_ids = sorted(df['node_id'].unique())
            x0_lib = np.array([x0_df.get(nid, 0.5) for nid in node_ids])

        X, names = self._builder.build_network_library(
            TimeSeries, np.asarray(adj_matrix), sign_matrix,
            real_epsilon, x0_lib)
        Y = self._builder.build_derivative(dx_mat)

        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf if not verbose
                                        else sys.stdout):
            indicator, coef_final = TS_SPIND(
                X, Y, TimeSeries, t_delt=1.0,
                c_param=self.c_param, beta=self.beta,
                max_epoch=self.max_epoch, scaling=self.scaling,
                dim=0, dim_all=1, node_no=N, data_length=T,
                threshold=self.threshold, penalty=0.0,
                choose_type='most_visited',
                rollout_depth=10, rollout_repeats=10, rollout_agg='mean',
                random_state=self.random_state,
                verbose=False, nmin=1,
                include_pairs_from_delete=True,
                max_pairs_from_delete=20, include_stop=True,
                use_gpu=self.use_gpu, kfold=self.kfold,
                alphas=None, weights=(0.2, 0.8))

        # ---- render in pipeline vocabulary ---------------------------------
        vocab = names                       # network library names verbatim
        pos = {n: i for i, n in enumerate(vocab)}
        full = np.zeros(len(vocab))
        active = []
        eq_parts = []
        for term, c in coef_final.items():
            vn = str(term)
            if abs(c) < 1e-10 or vn not in pos:
                continue
            full[pos[vn]] = float(c)
            active.append(pos[vn])
            eq_parts.append(f"{c:+.4f}*{vn}")
        active = sorted(set(active))

        # R^2 on the same grid the fit used (node-major, all rows)
        y = Y.values[:, 0]
        if active:
            Xa = X.values[:, active]
            pred = Xa @ full[active]
        else:
            pred = np.zeros_like(y)
        r2 = 1.0 - float(np.sum((y - pred) ** 2) /
                         np.sum((y - y.mean()) ** 2)) if len(y) > 1 else float('nan')

        first_terms = min(len(names), 5)
        return {
            'method': 'TS-SPIND',
            'equation': " ".join(eq_parts) if eq_parts else "0",
            'coeffs': full,
            'term_names': vocab,
            'active_indices': active,
            'n_terms': len(active),
            'r2': r2,
        }


if __name__ == '__main__':
    # tiny self-test on a real config
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='D:/Opinion Polarization/timeseries')
    ap.add_argument('--config-id', type=int, default=88)
    ap.add_argument('--model', default='hk')
    args = ap.parse_args()
    from run_fonsed import load_adjacency_matrices
    adj = load_adjacency_matrices(args.model, args.data_dir)
    df = pd.read_csv(os.path.join(args.data_dir,
                                  f'{args.model}_timeseries.csv'))
    df = df[df.config_id == args.config_id]
    eps = float(df.epsilon.iloc[0]) if 'epsilon' in df.columns else None
    a = adj[args.config_id]
    bl = TSSpindBaseline(verbose=True, max_epoch=60)
    import time
    t0 = time.time()
    res = bl.discover(df, a[0], args.model, sign_matrix=a[1],
                      real_epsilon=eps)
    print(f'\nRESULT ({time.time()-t0:.1f}s): ', res['equation'])
    print('n_terms:', res['n_terms'], 'r2:', res['r2'])