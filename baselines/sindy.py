#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SINDy Baseline for Opinion Dynamics
====================================
Standard SINDy (Brunton et al. 2016) with tuned hyperparameters.

Features:
- Standard polynomial library [1, x, x², x³, L, L², L³, xL, ...]
- Network-aware library [L, L_s, L_eps, L_w_deff, L_w_ra, ...]
- Adaptive threshold selection via BIC
- L1 column normalization (TS_FOUND style)

Usage:
    from baselines.sindy import SINDyBaseline
    sindy = SINDyBaseline(library_type='network')
    result = sindy.discover(x, dx_dt, ops, adj_matrix, sign_matrix, real_epsilon)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class SINDyBaseline:
    """Standard SINDy with STLSQ optimizer and tuned hyperparameters."""

    def __init__(self, library_type: str = 'polynomial',
                 thresholds: List[float] = None,
                 max_iter: int = 20,
                 alpha: float = 0.05,
                 use_l1_norm: bool = True):
        """
        Parameters
        ----------
        library_type : str
            'polynomial' for standard polynomial library
            'network' for network-aware library (requires ops)
        thresholds : list of float
            Threshold values to try (default: adaptive selection)
        max_iter : int
            Maximum iterations for STLSQ
        alpha : float
            Regularization parameter
        use_l1_norm : bool
            Whether to use L1 column normalization
        """
        self.library_type = library_type
        self.thresholds = thresholds or [0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.1]
        self.max_iter = max_iter
        self.alpha = alpha
        self.use_l1_norm = use_l1_norm

    def _build_polynomial_library(self, x: np.ndarray, degree: int = 3,
                                   L: np.ndarray = None, L_s: np.ndarray = None
                                   ) -> Tuple[np.ndarray, List[str]]:
        """Build standard polynomial library."""
        terms = []
        names = []

        N = len(x)
        terms.append(np.ones(N)); names.append('1')
        terms.append(x.copy()); names.append('x')

        if L is not None:
            terms.append(L.copy()); names.append('L')
            if L_s is not None:
                terms.append(L_s.copy()); names.append('L_s')

        if degree >= 2:
            terms.append(x ** 2); names.append('x^2')
            if L is not None:
                terms.append(L ** 2); names.append('L^2')
                terms.append(x * L); names.append('x * L')
            if L_s is not None:
                terms.append(L_s ** 2); names.append('L_s^2')
                terms.append(x * L_s); names.append('x * L_s')
                terms.append(L * L_s); names.append('L * L_s')

        if degree >= 3:
            terms.append(x ** 3); names.append('x^3')
            if L is not None:
                terms.append(L ** 3); names.append('L^3')
                terms.append(x ** 2 * L); names.append('x^2 * L')
                terms.append(x * L ** 2); names.append('x * L^2')
            if L_s is not None:
                terms.append(L_s ** 3); names.append('L_s^3')

        return np.column_stack(terms), names

    def _build_network_library(self, x: np.ndarray, ops: Dict[str, np.ndarray],
                                real_epsilon: float = None,
                                x0: np.ndarray = None
                                ) -> Tuple[np.ndarray, List[str]]:
        """Build network-aware library with domain-specific features."""
        terms = []
        names = []
        N = len(x)

        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)

        # Core Laplacian features
        terms.append(L.copy()); names.append('L')
        terms.append(L_s.copy()); names.append('L_s')

        # State-dependent features
        terms.append(x.copy()); names.append('x')
        terms.append(x * L); names.append('x * L')
        terms.append(x * L_s); names.append('x * L_s')

        # Quadratic features
        terms.append(x ** 2); names.append('x^2')
        terms.append(L ** 2); names.append('L^2')
        terms.append(L_s ** 2); names.append('L_s^2')
        terms.append(L * L_s); names.append('L * L_s')

        # Cubic features
        terms.append(x ** 3); names.append('x^3')
        terms.append(L ** 3); names.append('L^3')

        # Nonlinear transformations
        terms.append(np.abs(L)); names.append('|L|')
        terms.append(np.abs(x - 0.5)); names.append('|x-0.5|')
        terms.append(np.tanh(L)); names.append('tanh(L)')

        # Bounded confidence features (if epsilon available)
        if real_epsilon is not None and real_epsilon > 0:
            for key, val in ops.items():
                if key.startswith('L_bc_') or key.startswith('L_eps_'):
                    terms.append(val.copy()); names.append(key)

            # Signed L_eps
            for key, val in ops.items():
                if key.startswith('L_eps_s_'):
                    terms.append(val.copy()); names.append(key)

        # Weighted Laplacian features
        for key, val in ops.items():
            if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
                terms.append(val.copy()); names.append(key)

        # Decomposed attract/repel features
        for key, val in ops.items():
            if '_pos_' in key or '_neg_' in key:
                terms.append(val.copy()); names.append(key)

        # Censor feature (for degroot_friedkin)
        censor = 1.0 - np.abs(2.0 * x - 1.0)
        terms.append(censor); names.append('censor')
        terms.append(L_s * censor); names.append('L_s * censor')

        # x-x0 feature (for friedkin_johnsen). Use the TRUE per-node x0 when
        # provided (fairness: FONSED gets real x0); fall back to x-0.5 only if
        # no x0 is available.
        if x0 is not None:
            x0v = np.tile(x0, len(x) // len(x0) + 1)[:len(x)]
            terms.append(x - x0v); names.append('x - x0')
        else:
            terms.append(x - 0.5); names.append('x - x0')  # Approximate

        return np.column_stack(terms), names

    def _stridge(self, X: np.ndarray, y: np.ndarray, threshold: float,
                  sample_weight: np.ndarray = None) -> Tuple[np.ndarray, List[int]]:
        """STLSQ optimizer with L1 normalization."""
        n, d = X.shape

        # Sample weights
        if sample_weight is None:
            w = np.ones(n)
        else:
            w = sample_weight.copy()

        # L1 column normalization
        if self.use_l1_norm:
            col_scale = np.sum(np.abs(X), axis=0)
            col_scale[col_scale < 1e-10] = 1.0
            X_norm = (X / col_scale) * n
        else:
            col_scale = np.ones(d)
            X_norm = X.copy()

        active = list(range(d))
        coeffs = np.zeros(d)

        for iteration in range(self.max_iter):
            if len(active) == 0:
                break

            X_act = X_norm[:, active]
            Xw = X_act * w[:, None]
            W = np.linalg.lstsq(Xw.T @ X_act + self.alpha * np.eye(len(active)),
                                 Xw.T @ y, rcond=None)[0]

            # De-normalize coefficients
            coeffs_act = W * n / col_scale[active]

            # Threshold
            max_abs = np.max(np.abs(coeffs_act))
            if max_abs < 1e-15:
                active = []
                break

            small_mask = np.abs(coeffs_act) < threshold * max_abs

            if np.all(small_mask):
                active_idx = np.argmax(np.abs(coeffs_act))
                active = [active[active_idx]]
                coeffs[active[0]] = coeffs_act[active_idx]
                break

            new_active = [active[i] for i in range(len(active)) if not small_mask[i]]
            if len(new_active) == len(active):
                break
            active = new_active

        # Final fit on active set
        if len(active) > 0:
            X_act = X_norm[:, active]
            Xw = X_act * w[:, None]
            W = np.linalg.lstsq(Xw.T @ X_act + self.alpha * np.eye(len(active)),
                                 Xw.T @ y, rcond=None)[0]
            coeffs[active] = W * n / col_scale[active]

        return coeffs, active

    def _bic(self, y: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
        """Bayesian Information Criterion."""
        n = len(y)
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return -np.inf
        return n * np.log(rss / n) + n_params * np.log(n)

    def discover(self, x: np.ndarray, dx_dt: np.ndarray,
                 ops: Dict[str, np.ndarray] = None,
                 adj_matrix: np.ndarray = None,
                 sign_matrix: np.ndarray = None,
                 real_epsilon: float = None,
                 sample_weight: np.ndarray = None,
                 x0: np.ndarray = None) -> Dict:
        """
        Run SINDy with adaptive threshold selection.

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
        # Build feature library
        if self.library_type == 'network' and ops is not None:
            X, feature_names = self._build_network_library(x, ops, real_epsilon, x0)
        else:
            L = ops.get('L', np.zeros_like(x)) if ops else np.zeros_like(x)
            L_s = ops.get('L_s', L) if ops else L
            X, feature_names = self._build_polynomial_library(x, degree=3, L=L, L_s=L_s)

        # Adaptive threshold selection via BIC
        best_bic = np.inf
        best_coeffs = np.zeros(X.shape[1])
        best_active = []

        for thresh in self.thresholds:
            coeffs, active = self._stridge(X, dx_dt, thresh, sample_weight)

            if len(active) > 0:
                y_pred = X[:, active] @ coeffs[active]
                bic = self._bic(dx_dt, y_pred, len(active))
            else:
                bic = self._bic(dx_dt, np.zeros_like(dx_dt), 0)

            if bic < best_bic:
                best_bic = bic
                best_coeffs = coeffs.copy()
                best_active = active.copy()

        # Compute R2
        if len(best_active) > 0:
            y_pred = X[:, best_active] @ best_coeffs[best_active]
            ss_res = np.sum((dx_dt - y_pred) ** 2)
            ss_tot = np.sum((dx_dt - np.mean(dx_dt)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        else:
            r2 = 0.0

        # Build equation string
        eq_terms = []
        for idx in best_active:
            c = best_coeffs[idx]
            if abs(c) > 1e-10:
                eq_terms.append(f"{c:+.4f}*{feature_names[idx]}")
        equation = " ".join(eq_terms) if eq_terms else "0"

        return {
            'equation': equation,
            'coeffs': best_coeffs.copy(),
            'active_indices': best_active.copy(),
            'term_names': feature_names,
            'r2': r2,
            'n_terms': len(best_active),
            'method': f'SINDy_{self.library_type}',
        }


if __name__ == '__main__':
    # Quick test
    print("Testing SINDy baseline...")
    np.random.seed(42)
    N = 100
    x = np.random.rand(N)
    L = np.random.randn(N) * 0.1
    dx_dt = 0.7 * L - 0.3 * (x - 0.5) + np.random.randn(N) * 0.01

    ops = {'L': L, 'L_s': L}

    # Test polynomial library
    sindy_poly = SINDyBaseline(library_type='polynomial')
    result_poly = sindy_poly.discover(x, dx_dt, ops)
    print(f"Polynomial: R2={result_poly['r2']:.4f}, {result_poly['n_terms']} terms")
    print(f"  Equation: {result_poly['equation']}")

    # Test network library
    sindy_net = SINDyBaseline(library_type='network')
    result_net = sindy_net.discover(x, dx_dt, ops)
    print(f"Network: R2={result_net['r2']:.4f}, {result_net['n_terms']} terms")
    print(f"  Equation: {result_net['equation']}")
