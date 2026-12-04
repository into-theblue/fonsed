#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TP-SINDy Baseline (Two-Phase Sparse Identification of Nonlinear Dynamics)
=========================================================================

Faithful Python port of the two-phase inference approach of

    Ting-Ting Gao, Gang Yan, "Autonomous inference of complex network dynamics
    from incomplete and noisy data", Nature Computational Science 2:160-168,
    2022.
    Reference code (Tingting Gao, Gang Yan):
    https://github.com/Ting-TingGao/Two-Phase-Inference-Approach

Algorithm (dim = 1 here):
  Phase 1: L1-normalize the whole elementary-function matrix, run LassoCV on
           dx/dt, take the |coef|-largest candidates, and decide with an
           AIC-based test whether a constant term belongs.
  Phase 2: Randomly sub-sample {batchsize} nodes; on the candidate library run
           leave-one-out AIC to rank terms, then sequentially drop terms until
           AIC stops improving (threshold Lambda[dim,2]). Repeat over
           sample_times draws; a feature that is exactly 0 in >= 70% of draws
           is discarded, the median coefficient of the survivors is the final
           equation.

Adaptations for the FONSED baseline comparison (fair + fast):
  1. Modern-API compatibility: pandas >= 2 removed DataFrame.append, and
     sklearn >= 1.4 removed the ``normalize=`` kwarg -> both fixed here, so the
     port runs on the pipeline's current numpy/sklearn/pandas.
  2. Same-data fairness: the pipeline's pre-computed dx/dt column is used
     (identical derivative to every other method) instead of the package's own
     five-point stencil.
  3. Speed knobs: polynomial-only basis by default (sufficient for network
     consensus/opinion dynamics), sample_times / batchsize / keep exposed.
  4. Deterministic random seeding.
  5. Discovered terms are renamed into the pipeline's operator vocabulary
     (x, x^2, L, neighbor_sum, x * neighbor_sum, x / degree, constant) so that
     structural consistency and the ForwardSimEvaluator work unchanged.

Network-library variant (library_type='network'):
    The AUGMENTED arm that closes the information asymmetry for the paper's
    ablation: the exact same two-phase algorithm, but handed the SAME network
    operator library as SINDy_net / E-SINDy_net (L, L_s, x*L, bounded-confidence
    / weighted / repulsion Laplacians from run_fonsed's NetworkOperators,
    censor, x - x0). Operators depend on the running state, so each is
    re-evaluated per timestep on the full configuration grid, then arranged
    node-major (identical data layout to the generic arm). The delta
    TP-SINDy+net vs TP-SINDy isolates the value of the *library*, and
    TP-SINDy+net vs SINDy_net isolates the algorithm (two-phase AIC selection
    vs STLSQ) given the same library.

Usage:
    from baselines.tpsindy_baseline import TPSindyBaseline
    tpsindy = TPSindyBaseline(sample_times=12, batchsize=10)
    result = tpsindy.discover(df_config, adj_matrix, model_name)
    result_net = TPSindyBaseline(sample_times=12, batchsize=10,
                                 library_type='network').discover(
        df_config, adj_matrix, model_name,
        sign_matrix=sign, real_epsilon=eps, x0=x0)
"""

import warnings
from math import log
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error

warnings.filterwarnings('ignore')

# Feature-name mapping from TP-SINDy internal names to the pipeline vocabulary.
# Names NOT in this map are passed through unchanged (e.g. extra basis terms).
_NAME_MAP = {
    'x1': 'x',
    'x1^2': 'x^2',
    'x1^3': 'x^3',
    'x1j': 'neighbor_sum',
    'x1ix1j': 'x * neighbor_sum',
    'x1jMinusx1i': 'L',
    'rescalx1': 'x / degree',
    'constant': 'constant',
}


class TPSindyBaseline:
    """Two-Phase SINDy (Gao & Yan 2022) baseline, dim = 1."""

    def __init__(self,
                 keep: int = 8,
                 sample_times: int = 12,
                 batchsize: int = 10,
                 include_extra_basis: bool = False,
                 lambda_thresholds: np.ndarray = None,
                 stability_threshold: float = 0.7,
                 n_jobs: int = 1,
                 random_state: int = 42,
                 verbose: bool = False,
                 library_type: str = 'generic'):
        """
        Parameters
        ----------
        keep : int
            Number of Phase-1 candidates (must be even, <= n_features+1).
        sample_times : int
            Number of Phase-2 structural-sampling draws (paper used 20).
        batchsize : int
            Nodes drawn per Phase-2 draw. Homogeneous dynamics: >= 10 (paper
            recommendation); heterogeneous: 1.
        include_extra_basis : bool
            Add trig/exp/fractional/activation members as in the original demo
            (off by default: polynomial basis suffices for opinion dynamics).
        lambda_thresholds : np.ndarray, shape (1, 3)
            (beta1, beta2, beta3) of the paper's Lambda_*.csv matrices.
            Default [[0.2, 0.1, 0.1]] (FHN row).
        stability_threshold : float
            Phase-2 feature must be non-zero in >= (1 - threshold) of draws to
            survive (paper used 0.7).
        n_jobs : int
            LassoCV parallelism.
        random_state : int
            Seed for Phase-2 node sampling.
        verbose : bool
        library_type : 'generic' or 'network'
            'generic' = the paper's elementary-function library (operator-blind);
            'network' = the pipeline's network-operator library (same one handed
            to SINDy_net / E-SINDy_net / FONSED).
        """
        self.keep = keep
        self.sample_times = sample_times
        self.batchsize = batchsize
        self.self_poly_order = 3
        self.include_extra_basis = include_extra_basis
        if lambda_thresholds is None:
            lambda_thresholds = np.array([[0.2, 0.1, 0.1]])
        self.lambda_row = np.asarray(lambda_thresholds, dtype=float).reshape(-1)[:3]
        self.stability_threshold = stability_threshold
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        if library_type not in ('generic', 'network'):
            raise ValueError(f"library_type must be 'generic' or 'network', "
                             f"got {library_type!r}")
        self.library_type = library_type

    # ------------------------------------------------------------------ #
    # Library construction (dim = 1)                                      #
    # ------------------------------------------------------------------ #

    def build_library(self, TimeSeries: np.ndarray,
                      A: np.ndarray) -> Tuple[pd.DataFrame, List[str]]:
        """Elementary-function matrix.

        TimeSeries : (T, N) numpy, columns = nodes in node_id order.
        A          : (N, N) adjacency matrix.

        Returns (T*N, p) DataFrame in node-major order (node i occupies rows
        i*T:(i+1)*T) plus the internal feature names. dim = 1.
        """
        T, N = TimeSeries.shape
        x = TimeSeries
        cols: Dict[str, np.ndarray] = {}

        # Self-dynamics polynomials: x, x^2, x^3
        for k in range(1, self.self_poly_order + 1):
            cols['x1' if k == 1 else f'x1^{k}'] = x ** k

        # Adjacency-coupled polynomials (the dim-1 set of the reference code)
        neighbor = (A @ x.T).T                       # (T, N) neighbor sum
        cols['x1j'] = neighbor
        cols['x1ix1j'] = x * neighbor
        cols['x1jMinusx1i'] = neighbor - A.sum(axis=1)[None, :] * x   # Laplacian

        # Rescaling feature: x / degree
        deg = A.sum(axis=1)
        deg_safe = np.where(deg < 1e-12, 1.0, deg)
        cols['rescalx1'] = x / deg_safe[None, :]

        if self.include_extra_basis:
            cols['sin(x1)'] = np.sin(x)
            cols['cos(x1)'] = np.cos(x)
            cols['tan(x1)'] = np.tan(x)
            cols['exp(x1)'] = np.exp(np.clip(x, -5, 5))
            cols['1/x1'] = 1.0 / np.clip(x, 1e-6, None)
            cols['1/x1^2'] = 1.0 / np.clip(x, 1e-6, None) ** 2
            cols['1/x1^3'] = 1.0 / np.clip(x, 1e-6, None) ** 3
            cols['sigmoid(x1)'] = 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
            cols['tanh(x1)'] = np.tanh(x)

        names = list(cols.keys())
        mat = np.zeros((T * N, len(names)))
        for j, key in enumerate(names):
            for i in range(N):
                mat[i * T:(i + 1) * T, j] = cols[key][:, i]

        df = pd.DataFrame(mat, columns=names)
        return df.replace([np.inf, -np.inf], np.nan).fillna(0.0), names

    def build_network_library(self, TimeSeries: np.ndarray,
                              A: np.ndarray,
                              sign_matrix: np.ndarray = None,
                              real_epsilon: float = None,
                              x0: np.ndarray = None
                              ) -> Tuple[pd.DataFrame, List[str]]:
        """Network-operator library (the SINDy_net feature set).

        TimeSeries : (T, N) columns = nodes in node_id order.
        A          : (N, N) adjacency matrix.

        Feature set mirrors baselines.sindy._build_network_library so the AUG-
        MENTED TP-SINDy arm shares the exact library handed to SINDy_net /
        E-SINDy_net / FONSED: L, L_s, state-derived terms, bounded-confidence /
        weighted / repulsion Laplacians (computed by run_fonsed's
        NetworkOperators), censor and x - x0. Operators depend on the running
        state, so each is re-evaluated per timestep, then arranged node-major
        (same layout as the generic arm; node i occupies rows i*T:(i+1)*T).
        """
        T, N = TimeSeries.shape

        # Lazy import: run_fonsed lives at the repo root and pulls torch.
        import os
        import sys
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        from run_fonsed import NetworkOperators, compute_operators_with_real_epsilon

        net_ops = NetworkOperators(np.asarray(A, dtype=float), sign_matrix)
        ops_all = []
        for t in range(T):
            xt = TimeSeries[t]
            if real_epsilon is not None and real_epsilon > 0:
                ops_t = compute_operators_with_real_epsilon(
                    net_ops, xt, real_epsilon, np.asarray(A, dtype=float),
                    sign_matrix)
            else:
                ops_t = net_ops.compute_all(xt, include_bc=False)
            ops_all.append(ops_t)

        L = np.vstack([o['L'] for o in ops_all])                 # (T, N)
        L_s = np.vstack([o.get('L_s', o['L']) for o in ops_all])
        x = TimeSeries

        cols: Dict[str, np.ndarray] = {
            'L': L,
            'L_s': L_s,
            'x': x,
            'x * L': x * L,
            'x * L_s': x * L_s,
            'x^2': x ** 2,
            'L^2': L ** 2,
            'L_s^2': L_s ** 2,
            'L * L_s': L * L_s,
            'x^3': x ** 3,
            'L^3': L ** 3,
            '|L|': np.abs(L),
            '|x-0.5|': np.abs(x - 0.5),
            'tanh(L)': np.tanh(L),
        }

        # Epsilon-dependent operators (keys produced by
        # compute_operators_with_real_epsilon): L_bc_*, L_eps_*, L_eps_s_*,
        # L_w_deff_*, L_w_ra_*, L_repel_*, ..._pos_/..._neg_ decompositions.
        if real_epsilon is not None and real_epsilon > 0:
            eps_keys = set()
            for key in ops_all[0]:
                if (key.startswith('L_bc_') or key.startswith('L_eps_')
                        or key.startswith('L_w_deff_')
                        or key.startswith('L_w_ra_')
                        or key.startswith('L_repel_')
                        or '_pos_' in key or '_neg_' in key):
                    eps_keys.add(key)
            for key in sorted(eps_keys):
                cols[key] = np.vstack([o[key] for o in ops_all])

        # Censor (degroot_friedkin) and x - x0 (friedkin_johnsen). Use the true
        # per-node x0 when given; fall back to x - 0.5 mirroring SINDy_net.
        censor = 1.0 - np.abs(2.0 * x - 1.0)
        cols['censor'] = censor
        cols['L_s * censor'] = L_s * censor
        if x0 is not None and len(x0) >= N:
            x0v = np.tile(np.asarray(x0)[:N], T).reshape(T, N)
            cols['x - x0'] = x - x0v
        else:
            cols['x - x0'] = x - 0.5

        names = list(cols.keys())
        mat = np.zeros((T * N, len(names)))
        for j, key in enumerate(names):
            for i in range(N):
                mat[i * T:(i + 1) * T, j] = cols[key][:, i]

        df = pd.DataFrame(mat, columns=names)
        return df.replace([np.inf, -np.inf], np.nan).fillna(0.0), names

    def build_derivative(self, dx_mat: np.ndarray) -> pd.DataFrame:
        """Node-major derivative column from a (T, N) derivative matrix."""
        T, N = dx_mat.shape
        out = np.zeros((T * N, 1))
        for i in range(N):
            out[i * T:(i + 1) * T, 0] = dx_mat[:, i]
        return pd.DataFrame(out, columns=['dx'])

    # ------------------------------------------------------------------ #
    # Ported core algorithm (TwoPhaseInference.py, fixed)                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calculate_aic(n: int, mse: float, num_params: int) -> float:
        mse = max(float(mse), 1e-12)         # guard log(0) on noiseless data
        return n * log(mse) + 2 * num_params

    @staticmethod
    def _library_matching(candidates: pd.Series,
                          X: pd.DataFrame) -> pd.DataFrame:
        """Select candidate columns from X by index name (skip 'constant')."""
        cols = [X[name] for name in candidates.index
                if name != 'constant' and name in X.columns]
        if not cols:
            raise ValueError('no candidate columns matched the library')
        return pd.concat(cols, axis=1)

    def _terms_sort(self, X: pd.DataFrame, y: pd.Series,
                    intercept: bool) -> Tuple[float, float, float, pd.Series]:
        """LassoCV fit + AIC. No ``normalize=`` kwarg (removed sklearn>=1.4)."""
        reg = LassoCV(cv=5, fit_intercept=intercept, n_jobs=self.n_jobs,
                      max_iter=1000).fit(X.values, y.values)
        coef = pd.Series(reg.coef_, index=X.columns)
        if intercept:
            coef['constant'] = float(reg.intercept_)
        yhat = reg.predict(X.values)
        mse = mean_squared_error(y.values, yhat)
        aic = self._calculate_aic(len(y), mse, len(coef))
        return (float(reg.score(X.values, y.values)), mse, aic,
                coef.sort_values())

    def _phase_one(self, FuncMatrix: pd.DataFrame, NumDiv: pd.DataFrame,
                   Nnodes: int, dim: int, keep: int) -> Tuple[bool, pd.Series, pd.Series]:
        """Phase 1: LassoCV candidate selection + constant-term test."""
        T_len = FuncMatrix.shape[0] // Nnodes
        mask = getattr(self, '_benchmark_row_mask', None)
        X_mat = FuncMatrix.values.astype(float)
        y_mat = NumDiv.values.astype(float)
        if mask is not None:
            X_mat, y_mat = X_mat[mask], y_mat[mask]
        L = X_mat.shape[0]

        x_norml1 = np.abs(X_mat).sum(axis=0)
        y_norml1 = np.abs(y_mat).sum(axis=0)
        x_norml1 = np.where(x_norml1 < 1e-12, 1.0, x_norml1)
        y_norml1 = np.where(y_norml1 < 1e-12, 1.0, y_norml1)

        Xn = pd.DataFrame(normalize(X_mat, norm='l1', axis=0) * L,
                          columns=FuncMatrix.columns)
        yn = pd.DataFrame(normalize(y_mat, norm='l1', axis=0) * L,
                          columns=NumDiv.columns)
        Xn = Xn.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        reg1 = LassoCV(cv=5, fit_intercept=True, n_jobs=self.n_jobs,
                       max_iter=10000).fit(Xn.values, yn.values[:, dim])
        coef_denorm = reg1.coef_ * (y_norml1[dim] / x_norml1)
        srt = pd.Series(coef_denorm, index=FuncMatrix.columns).sort_values()

        half = int(keep // 2)
        imp_no_cons = pd.concat([srt.head(half), srt.tail(half)]) + 1e-10
        imp_coef1 = pd.concat([srt.head(half), srt.tail(max(half - 1, 1))])
        imp_cons = imp_coef1 + 1e-10
        imp_cons['constant'] = float(reg1.intercept_) * y_norml1[dim] / L

        # De-duplicate index (head/tail can overlap on a 7-feature library)
        imp_no_cons = imp_no_cons[~imp_no_cons.index.duplicated()]
        imp_cons = imp_cons[~imp_cons.index.duplicated()]

        # Constant-term test on the first 10 nodes (mirrors reference code)
        X_test = FuncMatrix.iloc[:T_len * 10]
        y_test = NumDiv.iloc[:T_len * 10]
        if mask is not None:
            eligible = np.flatnonzero(mask.reshape(Nnodes, T_len).any(axis=1))[:10]
            test_idx = np.concatenate([np.arange(i*T_len, (i+1)*T_len) for i in eligible])
            test_idx = test_idx[mask[test_idx]]
            X_test, y_test = FuncMatrix.iloc[test_idx], NumDiv.iloc[test_idx]
            if len(X_test) < 5:
                raise ValueError('Insufficient valid observations in TP constant test')
        d1 = y_test.iloc[:, dim]
        new_data1 = self._library_matching(imp_cons, X_test)
        imp_coef1_1 = pd.concat([srt.head(half), srt.tail(max(half - 2, 0))])
        imp_cons_1 = imp_coef1_1 + 1e-10
        imp_cons_1['constant'] = float(reg1.intercept_) * y_norml1[dim] / L
        imp_cons_1 = imp_cons_1[~imp_cons_1.index.duplicated()]
        new_data2 = self._library_matching(imp_cons_1, X_test)

        _, _, aic_constant, _ = self._terms_sort(new_data1, d1, True)
        _, _, aic_no_con, _ = self._terms_sort(new_data1, d1, False)
        _, _, aic_1, _ = self._terms_sort(new_data2, d1, True)

        b1, b2 = float(self.lambda_row[0]), float(self.lambda_row[1])
        denom = abs(aic_constant) + 1e-30
        con1 = aic_constant / denom           # == 1.0 by construction
        no_con = aic_no_con / denom
        con2 = aic_1 / denom

        if aic_constant <= 0 and aic_no_con >= 0:
            intercept = True
        elif aic_constant <= 0 and aic_no_con < 0:
            intercept = (con1 - no_con > b1 and abs(con1 - con2) <= b2)
        elif aic_constant > 0 and aic_no_con < 0:
            intercept = False
        else:
            intercept = (no_con - con1 > b1 and abs(con1 - con2) <= b2)

        if self.verbose:
            print(f"    [TP-SINDy] Phase-1: {len(imp_cons)} candidates, "
                  f"intercept={intercept}, AIC const={aic_constant:.2f} "
                  f"no-const={aic_no_con:.2f}")
        return intercept, imp_cons, imp_no_cons

    def _phase_two(self, FuncMatrix: pd.DataFrame, NumDiv: pd.DataFrame,
                   Nnodes: int, dim: int, batchsize: int, lambda_row: np.ndarray,
                   intercept: bool, imp_cons: pd.Series, imp_no_cons: pd.Series,
                   rng: np.random.RandomState,
                   sample_times: int) -> pd.DataFrame:
        """Phase 2: leave-one-out AIC ranking + sequential removal."""
        weight = 10.0
        b3 = float(lambda_row[2])
        per_node = FuncMatrix.shape[0] // Nnodes
        all_samples = []

        for _ in range(sample_times):
            mask = getattr(self, '_benchmark_row_mask', None)
            eligible = np.arange(Nnodes)
            if mask is not None:
                eligible = eligible[mask.reshape(Nnodes, per_node).any(axis=1)]
            if len(eligible) == 0:
                raise ValueError('No eligible nodes for TP sampling')
            sel = np.sort(rng.choice(eligible, size=min(batchsize, len(eligible)), replace=False))
            idx = np.concatenate([np.arange(s * per_node, (s + 1) * per_node)
                                  for s in sel])
            if mask is not None:
                idx = idx[mask[idx]]
            X_ori = FuncMatrix.iloc[idx]
            d1 = NumDiv.iloc[idx].iloc[:, dim]

            cand = imp_cons if intercept else imp_no_cons
            new_data = self._library_matching(cand, X_ori)

            _, _, aic_const, _ = self._terms_sort(new_data, d1, True)
            _, _, aic_no_const, _ = self._terms_sort(new_data, d1, False)

            # Leave-one-out AIC ranking. Dropping a necessary term worsens the
            # fit (AIC up); dropping a superfluous term improves it (AIC down).
            # The reference weights each drop-AIC by the Phase-1 |coef| so strong
            # Phase-1 candidates are kept. Smallest weighted AIC = removable.
            nf = len(new_data.columns)
            aic_row = np.zeros(nf)
            for i in range(nf):
                part = new_data.drop(columns=[new_data.columns[i]])
                _, _, aic_i, _ = self._terms_sort(part, d1, intercept)
                coef_w = abs(cand[new_data.columns[i]]) * weight
                aic_row[i] = (aic_i * coef_w + 1e-10) if aic_i >= 0 \
                    else (aic_i / coef_w + 1e-10)
            d_idx = np.argsort(aic_row)

            # Sequential removal in AIC order; record AIC + coeffs of every
            # reduced model (rows 2..nf of the AIC trajectory).
            names_dropped = []
            reduced_aics = []
            models = {}
            for k in range(1, nf):
                names_dropped.append(new_data.columns[d_idx[k - 1]])
                reduced = new_data.drop(columns=names_dropped)
                _, _, aic_d, sort_d = self._terms_sort(reduced, d1, intercept)
                reduced_aics.append(aic_d)
                models[k] = sort_d

            aic_series = np.array([aic_const, aic_no_const] + reduced_aics)
            span = aic_series.max() - aic_series.min()
            norm = ((aic_series - aic_series.min()) / span
                    if span > 1e-30 else np.zeros_like(aic_series))

            # Stop when the next removal no longer helps (or the normalized AIC
            # drift stays within beta3).
            stop = 0
            for i in range(2, len(aic_series) - 1):
                diff = aic_series[i + 1] - aic_series[i]
                if diff <= 0 or (diff >= 0 and norm[i + 1] - norm[i] <= b3):
                    stop += 1
                else:
                    break
            k_best = min(stop + 1, nf - 1)
            best_model = models.get(k_best)
            if best_model is None:
                best_model = self._terms_sort(new_data, d1, intercept)[3]
            all_samples.append(best_model)

        # Each sample is one draw's coefficient series; align by feature name.
        return pd.concat(all_samples, axis=1).fillna(0)

    # ------------------------------------------------------------------ #
    # Public API (mirrors the other baselines)                           #
    # ------------------------------------------------------------------ #

    def discover(self, df_config: pd.DataFrame,
                 adj_matrix: np.ndarray,
                 model_name: str = None,
                 sign_matrix: np.ndarray = None,
                 real_epsilon: float = None,
                 x0: np.ndarray = None,
                 verbose: bool = None) -> Dict:
        """Run TP-SINDy on one configuration.

        df_config  : full per-config time-series DataFrame (columns: t, node_id,
                     x, dx_dt, ...). Uses the pipeline's own dx_dt column.
        adj_matrix : (N, N) adjacency matrix.
        model_name : model id (used to build the FJ x0 feature).
        sign_matrix : (N, N) sign matrix (network library only).
        real_epsilon : epsilon of the generating model (network library only).
        x0 : per-node initial opinions; for friedkin_johnsen the true x0 is
             re-derived from df_config (same construction as the pipeline uses
             for every method), so this argument is informational.

        Returns equation/coeffs/active_indices/term_names/r2/n_terms/method.
        """
        if adj_matrix is None:
            raise ValueError('TP-SINDy requires the adjacency matrix')
        if verbose is None:
            verbose = self.verbose

        df = df_config.sort_values(['t', 'node_id']).reset_index(drop=True)
        N = int(df.node_id.nunique())
        T = int(df.t.nunique())
        TimeSeries = df['x'].values.astype(float).reshape(T, N)
        dx_mat = df['dx_dt'].values.astype(float).reshape(T, N)
        self._benchmark_row_mask = None
        if '_benchmark_keep' in df:
            self._benchmark_row_mask = df['_benchmark_keep'].to_numpy(dtype=bool).reshape(T, N).T.ravel()

        if self.library_type == 'network':
            x0_lib = None
            if model_name == 'friedkin_johnsen':
                # True per-node x0 = opinion at t_min, same construction the
                # pipeline hands to every method (run_baseline_comparison).
                t_min = df['t'].min()
                x0_df = df[df['t'] == t_min].set_index('node_id')['x']
                node_ids = sorted(df['node_id'].unique())
                x0_lib = np.array([x0_df.get(nid, 0.5) for nid in node_ids])
            FuncMatrix, names = self.build_network_library(
                TimeSeries, np.asarray(adj_matrix), sign_matrix,
                real_epsilon, x0_lib)
        else:
            FuncMatrix, names = self.build_library(
                TimeSeries, np.asarray(adj_matrix))
        NumDiv = self.build_derivative(dx_mat)

        n_max = len(names) + 1
        keep = self.keep
        if keep > n_max:
            keep = n_max
        if keep % 2 == 0:
            pass
        else:
            keep = keep - 1
        keep = max(keep, 2)

        dim = 0
        intercept, imp_cons, imp_no_cons = self._phase_one(
            FuncMatrix, NumDiv, N, dim, keep)

        rng = np.random.RandomState(self.random_state)
        InferredResults = self._phase_two(
            FuncMatrix, NumDiv, N, dim, self.batchsize, self.lambda_row,
            intercept, imp_cons, imp_no_cons, rng, self.sample_times)

        # ---- Final equation: drop features zero in >= stability share ----
        n_draws = InferredResults.shape[1]
        zero_counts = (InferredResults.values == 0).sum(axis=1)
        keep_rows = zero_counts < n_draws * self.stability_threshold
        stable_terms = InferredResults.index[keep_rows].tolist()

        # Coherent final coefficients: refit the majority-voted term set on the
        # FULL data (all nodes, all time) by least squares (with intercept if
        # the constant was admitted). The per-draw LassoCV estimates are
        # unstable on collinear terms (weight is spread arbitrarily across
        # draws), so we keep TP-SINDy's SELECTION but stabilize the ESTIMATION.
        lib = FuncMatrix.values
        wanted = [c for c in FuncMatrix.columns if c in stable_terms]
        const_on = intercept
        Xr = lib[:, [FuncMatrix.columns.tolist().index(c) for c in wanted]]
        y_full = NumDiv.values[:, dim]
        if const_on:
            Xr = np.hstack([Xr, np.ones((Xr.shape[0], 1))])
            wanted = wanted + ['constant']
        Xw = Xr
        if self._benchmark_row_mask is not None:
            Xw = Xr[self._benchmark_row_mask]
            y_full = y_full[self._benchmark_row_mask]
        coefs_fit = np.linalg.lstsq(Xw.T @ Xw + 1e-8 * np.eye(Xw.shape[1]),
                                    Xw.T @ y_full, rcond=None)[0]
        final_coeffs = dict(zip(wanted, coefs_fit))

        # ---- Render in the pipeline vocabulary (full library vector) ----
        vocab_names = [_NAME_MAP.get(n, n) for n in names] + ['constant']
        full = np.zeros(len(vocab_names))
        pos = {}
        for i, vn in enumerate(vocab_names):
            pos.setdefault(vn, i)

        active = []
        eq_parts = []
        for term, c in final_coeffs.items():
            vn = _NAME_MAP.get(term, term)
            if abs(c) < 1e-10 or vn not in pos:
                continue
            full[pos[vn]] = c
            active.append(pos[vn])
            eq_parts.append(f"{c:+.4f}*{vn}")
        active = sorted(set(active))
        equation = " ".join(eq_parts) if eq_parts else "0"

        # ---- R2 on the same grid TP-SINDy fitted on ----
        X_eval = np.hstack([FuncMatrix.values,
                            np.ones((FuncMatrix.shape[0], 1))])
        y = NumDiv.values[:, dim]
        y_pred = X_eval @ full
        if self._benchmark_row_mask is not None:
            y, y_pred = y[self._benchmark_row_mask], y_pred[self._benchmark_row_mask]
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        if verbose:
            print(f"      {equation}")
            print(f"      R2={r2:.4f}, {len(active)} terms, "
                  f"draws={self.sample_times}, keep={keep}")

        return {
            'equation': equation,
            'coeffs': full,
            'active_indices': active,
            'term_names': vocab_names,
            'r2': r2,
            'n_terms': len(active),
            'method': 'TP-SINDy+net' if self.library_type == 'network' else 'TP-SINDy',
            'library_type': self.library_type,
        }


if __name__ == '__main__':
    # Quick synthetic smoke test: dx/dt = 0.7*L_x - 0.3*x on a small graph
    rng = np.random.RandomState(0)
    N, T = 30, 40
    A = (rng.rand(N, N) < 0.15).astype(float)
    np.fill_diagonal(A, 0.0)
    A = np.maximum(A, A.T)
    deg = A.sum(axis=1)

    cur = rng.rand(N)
    X = np.zeros((T, N))
    dX = np.zeros((T, N))
    for t in range(T):
        d = 0.7 * (A @ cur - deg * cur) - 0.3 * cur
        dX[t] = d
        if t < T - 1:
            cur = np.clip(cur + d * 0.1, 0, 1)
        X[t] = cur

    recs = [{'t': t, 'node_id': i, 'x': X[t, i], 'dx_dt': dX[t, i]}
            for t in range(T) for i in range(N)]
    df = pd.DataFrame(recs)

    algo = TPSindyBaseline(sample_times=6, batchsize=10,
                           random_state=1, verbose=True)
    res = algo.discover(df, A, 'smoke')
    print('== smoke result ==')
    print(res['equation'])
    print('r2=', res['r2'], 'n_terms=', res['n_terms'])
