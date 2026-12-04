#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E-SINDy Baseline for Opinion Dynamics
======================================
Ensembled SINDy (Bootstrap + Intersection) with tuned hyperparameters.

Features:
- Bootstrap ensembling for robust feature selection
- Intersection-based feature selection (features must appear in ≥60% of runs)
- Both polynomial and network-aware libraries
- Adaptive threshold selection via BIC

Usage:
    from baselines.esindy import ESINDyBaseline
    esindy = ESINDyBaseline(library_type='network')
    result = esindy.discover(x, dx_dt, ops, adj_matrix, sign_matrix, real_epsilon)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from baselines.sindy import SINDyBaseline


class ESINDyBaseline:
    """Ensembled SINDy with bootstrap ensembling and intersection selection."""

    def __init__(self, library_type: str = 'polynomial',
                 n_ensemble: int = 50,
                 subsample_ratio: float = 0.8,
                 selection_threshold: float = 0.6,
                 thresholds: List[float] = None,
                 max_iter: int = 20,
                 alpha: float = 0.05,
                 use_l1_norm: bool = True,
                 random_state: int = 42):
        """
        Parameters
        ----------
        library_type : str
            'polynomial' or 'network'
        n_ensemble : int
            Number of bootstrap iterations
        subsample_ratio : float
            Fraction of data to use in each bootstrap
        selection_threshold : float
            Feature must appear in ≥ this fraction of runs to be selected
        thresholds : list of float
            Threshold values for STLSQ
        max_iter : int
            Maximum iterations for STLSQ
        alpha : float
            Regularization parameter
        use_l1_norm : bool
            Whether to use L1 column normalization
        random_state : int
            Random seed for reproducibility
        """
        self.library_type = library_type
        self.n_ensemble = n_ensemble
        self.subsample_ratio = subsample_ratio
        self.selection_threshold = selection_threshold
        self.thresholds = thresholds or [0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1]
        self.max_iter = max_iter
        self.alpha = alpha
        self.use_l1_norm = use_l1_norm
        self.random_state = random_state

    def discover(self, x: np.ndarray, dx_dt: np.ndarray,
                 ops: Dict[str, np.ndarray] = None,
                 adj_matrix: np.ndarray = None,
                 sign_matrix: np.ndarray = None,
                 real_epsilon: float = None,
                 sample_weight: np.ndarray = None,
                 x0: np.ndarray = None) -> Dict:
        """
        Run E-SINDy with bootstrap ensembling.

        Parameters
        ----------
        x : (n_samples,) state vector
        dx_dt : (n_samples,) target (dx/dt)
        ops : dict of network operators (for network library)
        adj_matrix : adjacency matrix (for network library)
        sign_matrix : sign matrix (for network library)
        real_epsilon : epsilon value (for network library)
        sample_weight : sample weights

        Returns
        -------
        dict with equation, coeffs, active_indices, r2, n_terms, method
        """
        np.random.seed(self.random_state)
        n_samples = len(x)
        subsample_size = int(n_samples * self.subsample_ratio)

        # Build feature library once
        sindy = SINDyBaseline(library_type=self.library_type,
                               thresholds=self.thresholds,
                               max_iter=self.max_iter,
                               alpha=self.alpha,
                               use_l1_norm=self.use_l1_norm)

        if self.library_type == 'network' and ops is not None:
            X, feature_names = sindy._build_network_library(x, ops, real_epsilon, x0)
        else:
            L = ops.get('L', np.zeros_like(x)) if ops else np.zeros_like(x)
            L_s = ops.get('L_s', L) if ops else L
            X, feature_names = sindy._build_polynomial_library(x, degree=3, L=L, L_s=L_s)

        n_features = X.shape[1]

        # Bootstrap ensembling
        feature_counts = np.zeros(n_features)
        all_coeffs = []
        all_r2 = []

        for i in range(self.n_ensemble):
            # Subsample
            idx = np.random.choice(n_samples, subsample_size, replace=True)
            X_sub = X[idx]
            y_sub = dx_dt[idx]
            sw_sub = sample_weight[idx] if sample_weight is not None else None

            # Run SINDy on subsample. IMPORTANT: ops arrays are full-length
            # (aligned with x); slice them at idx too, otherwise the internal
            # library builder mixes full-length operator columns into the
            # subsampled x[idx] matrix (dimension mismatch -> every ensemble
            # run silently fails via except:continue -> 0 terms selected).
            try:
                x0_sub = x0[idx] if x0 is not None else None
                ops_sub = {k: v[idx] for k, v in ops.items()} if ops is not None else None
                result = sindy.discover(x[idx], y_sub, ops_sub, adj_matrix, sign_matrix,
                                         real_epsilon, sw_sub, x0_sub)

                # Record selected features
                for idx_feat in result['active_indices']:
                    feature_counts[idx_feat] += 1

                all_coeffs.append(result['coeffs'])
                all_r2.append(result['r2'])
            except Exception:
                continue

        # Select features that appear in ≥ selection_threshold fraction of runs
        selection_freq = feature_counts / self.n_ensemble
        stable_features = np.where(selection_freq >= self.selection_threshold)[0].tolist()

        # Final fit on full data using stable features
        if len(stable_features) > 0:
            X_stable = X[:, stable_features]
            w = sample_weight if sample_weight is not None else np.ones(n_samples)
            Xw = X_stable * w[:, None]
            coeffs_stable = np.linalg.lstsq(Xw.T @ X_stable + self.alpha * np.eye(len(stable_features)),
                                              Xw.T @ dx_dt, rcond=None)[0]

            # Full coefficient vector
            coeffs = np.zeros(n_features)
            coeffs[stable_features] = coeffs_stable

            # Compute R2
            y_pred = X_stable @ coeffs_stable
            ss_res = np.sum((dx_dt - y_pred) ** 2)
            ss_tot = np.sum((dx_dt - np.mean(dx_dt)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        else:
            coeffs = np.zeros(n_features)
            r2 = 0.0

        # Build equation string
        eq_terms = []
        for idx in stable_features:
            c = coeffs[idx]
            if abs(c) > 1e-10:
                eq_terms.append(f"{c:+.4f}*{feature_names[idx]}")
        equation = " ".join(eq_terms) if eq_terms else "0"

        return {
            'equation': equation,
            'coeffs': coeffs.copy(),
            'active_indices': stable_features.copy(),
            'term_names': feature_names,
            'r2': r2,
            'n_terms': len(stable_features),
            'method': f'E-SINDy_{self.library_type}',
            'selection_freq': selection_freq,
            'ensemble_successes': len(all_coeffs),
        }


if __name__ == '__main__':
    # Quick test
    print("Testing E-SINDy baseline...")
    np.random.seed(42)
    N = 100
    x = np.random.rand(N)
    L = np.random.randn(N) * 0.1
    dx_dt = 0.7 * L - 0.3 * (x - 0.5) + np.random.randn(N) * 0.01

    ops = {'L': L, 'L_s': L}

    # Test polynomial library
    esindy_poly = ESINDyBaseline(library_type='polynomial', n_ensemble=20)
    result_poly = esindy_poly.discover(x, dx_dt, ops)
    print(f"Polynomial: R2={result_poly['r2']:.4f}, {result_poly['n_terms']} terms")
    print(f"  Equation: {result_poly['equation']}")

    # Test network library
    esindy_net = ESINDyBaseline(library_type='network', n_ensemble=20)
    result_net = esindy_net.discover(x, dx_dt, ops)
    print(f"Network: R2={result_net['r2']:.4f}, {result_net['n_terms']} terms")
    print(f"  Equation: {result_net['equation']}")
