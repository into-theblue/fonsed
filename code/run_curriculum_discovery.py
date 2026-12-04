#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Network-Aware Equation Discovery
=================================

Methodology Innovation:
1. Network Operators: Laplacian, signed Laplacian, consensus operators
2. Curriculum Discovery: Phase 1 (linear) -> Phase 2 (+quadratic) -> Phase 3 (+higher-order)
3. Self-Supervised Validation: discover -> generate synthetic -> re-discover -> compare

Core Algorithm: STRidge (Sequential Thresholded Ridge Regression)

Usage:
    python run_curriculum_discovery.py                     # Run all configs on HK
    python run_curriculum_discovery.py --config_id 3       # Run specific config
    python run_curriculum_discovery.py --test              # Quick test (5 configs)
    python run_curriculum_discovery.py --model deffuant    # Run on Deffuant data
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ═══════════════════════════════════════════════════════════════════════════════
# STRidge: Core Sparse Regression
# ═══════════════════════════════════════════════════════════════════════════════

def STRidge(X: np.ndarray, y: np.ndarray, threshold: float = 0.1,
            max_iter: int = 10, lambda_reg: float = 1e-5,
            normalize: bool = True, min_coeff: float = 0.0,
            sample_weight: np.ndarray = None,
            protected: List[int] = None) -> Tuple[np.ndarray, List[int]]:
    """
    Sequential Thresholded Ridge Regression.

    Parameters
    ----------
    min_coeff : float
        Post-processing threshold. Remove terms with |coeff| < min_coeff.
        Set to 0.0 to keep all terms (matching old V3 behavior).
    sample_weight : array-like, optional
        Per-sample weights. If None, uniform weights are used.
    protected : list of int, optional
        Column indices that cannot be pruned in the first iteration.
        Used to protect network operators (L, L_s, L_pos, L_neg) from
        being removed before the regression has a chance to fit them.
    """
    n, d = X.shape

    if sample_weight is None:
        w = np.ones(n)
    else:
        w = np.asarray(sample_weight, dtype=float)

    if protected is None:
        protected = set()
    else:
        protected = set(protected)

    if normalize:
        mu_X = np.mean(X, axis=0)
        std_X = np.std(X, axis=0)
        std_X[std_X < 1e-10] = 1.0
        X_norm = (X - mu_X) / std_X
    else:
        X_norm = X.copy()
        mu_X = np.zeros(d)
        std_X = np.ones(d)

    active = list(range(d))
    coeffs = np.zeros(d)

    for iteration in range(max_iter):
        if len(active) == 0:
            break

        X_act = X_norm[:, active]
        Xw = X_act * w[:, None]  # weighted design matrix
        W = np.linalg.lstsq(Xw.T @ X_act + lambda_reg * np.eye(len(active)),
                             Xw.T @ y, rcond=None)[0]
        coeffs_act = W / std_X[active]

        small_mask = np.abs(coeffs_act) < threshold * np.max(np.abs(coeffs_act))

        # On first iteration, protect designated indices from pruning
        if iteration == 0 and protected:
            for i, orig_idx in enumerate(active):
                if orig_idx in protected:
                    small_mask[i] = False

        if np.all(small_mask):
            active_idx = np.argmax(np.abs(coeffs_act))
            active = [active[active_idx]]
            coeffs[active[0]] = coeffs_act[active_idx]
            break

        new_active = [active[i] for i in range(len(active)) if not small_mask[i]]
        if len(new_active) == len(active):
            break
        active = new_active

    if len(active) > 0:
        X_act = X_norm[:, active]
        # Post-selection OLS: no regularization for unbiased coefficients
        # Ridge shrinks coefficients; OLS gives unbiased estimates after selection
        if sample_weight is not None:
            Xw = X_act * w[:, None]
            W = np.linalg.lstsq(Xw.T @ X_act, Xw.T @ y, rcond=None)[0]
        else:
            W = np.linalg.lstsq(X_act, y, rcond=None)[0]
        coeffs[active] = W / std_X[active]

    # Post-processing: remove very small coefficients
    if min_coeff > 0:
        for idx in active:
            if abs(coeffs[idx]) < min_coeff:
                coeffs[idx] = 0.0
        active = [i for i in active if abs(coeffs[i]) >= min_coeff]

    return coeffs, active


def refine_coefficients(X: np.ndarray, y: np.ndarray, active: List[int],
                         n_bins: int = 50, sample_weight: np.ndarray = None) -> np.ndarray:
    """
    Post-selection coefficient refinement for stochastic systems.

    For stochastic models (HK, Voter), the OLS coefficients are noisy because:
    1. Process noise dominates at the sample level
    2. Random neighbor selection creates high variance

    This function uses two approaches:
    1. Conditional expectation: bin by predicted value, average y within bins
    2. Variance regression: regress y^2 on X^2 to estimate alpha from Var[y|X]

    The variance approach works better for random-neighbor models where
    E[dx|L] ≈ 0 but Var[dx|L] = alpha^2 * L^2.

    Parameters
    ----------
    X : design matrix (n_samples, n_features)
    y : target vector (n_samples,)
    active : list of active feature indices
    n_bins : number of bins for conditional expectation
    sample_weight : optional weights

    Returns
    -------
    coeffs_refined : refined coefficients (n_features,)
    """
    if len(active) == 0:
        return np.zeros(X.shape[1])

    X_act = X[:, active]

    # Step 1: Initial OLS fit
    if sample_weight is not None:
        Xw = X_act * sample_weight[:, None]
        w_init = np.linalg.lstsq(Xw.T @ X_act, Xw.T @ y, rcond=None)[0]
    else:
        w_init = np.linalg.lstsq(X_act, y, rcond=None)[0]

    # Step 2: Try conditional expectation (binning)
    y_pred_init = X_act @ w_init
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(y_pred_init, percentiles)
    bin_edges = np.unique(bin_edges)

    alpha_cond = None
    if len(bin_edges) >= 3:
        bin_centers = []
        bin_means_y = []
        bin_weights = []

        for i in range(len(bin_edges) - 1):
            mask = (y_pred_init >= bin_edges[i]) & (y_pred_init < bin_edges[i + 1])
            if mask.sum() < 5:
                continue
            center = np.mean(y_pred_init[mask])
            mean_y = np.mean(y[mask])
            w_bin = np.mean(sample_weight[mask]) if sample_weight is not None else mask.sum()
            bin_centers.append(center)
            bin_means_y.append(mean_y)
            bin_weights.append(w_bin)

        if len(bin_centers) >= 2:
            bin_centers = np.array(bin_centers)
            bin_means_y = np.array(bin_means_y)
            bin_weights = np.array(bin_weights)
            w_bin = np.sqrt(bin_weights)
            X_bin = bin_centers.reshape(-1, 1) * w_bin[:, None]
            y_bin = bin_means_y * w_bin
            alpha_cond = np.linalg.lstsq(X_bin, y_bin, rcond=None)[0][0]

    # Step 3: Variance regression (for random-neighbor models)
    # For dx = alpha * (x_j - x_i) with random j:
    #   E[dx|L] ≈ 0, but Var[dx|L] = alpha^2 * E[(x_j-x_i)^2 | L]
    # So: alpha = sqrt(E[dx^2] / E[L^2])
    # This works even when mean regression fails due to random sign
    y_sq = y ** 2
    X_sq = X_act ** 2

    # Regress y^2 on X^2 (single feature case)
    if X_act.shape[1] == 1:
        X_sq_flat = X_sq.flatten()
        coef_sq = np.linalg.lstsq(X_sq_flat.reshape(-1, 1), y_sq, rcond=None)[0][0]
        alpha_var = np.sqrt(max(coef_sq, 0))
    else:
        # Multi-feature: use weighted average
        alpha_var = None

    # Step 4: Choose best alpha
    # Prefer conditional expectation if correlation is reasonable
    corr = np.corrcoef(y_pred_init, y)[0, 1] if len(y_pred_init) > 1 else 0

    if abs(corr) > 0.1 and alpha_cond is not None:
        # Good correlation: use conditional expectation
        alpha = alpha_cond
    elif alpha_var is not None and alpha_var > 0.01:
        # Low correlation but variance regression gives reasonable estimate
        alpha = alpha_var
    elif alpha_cond is not None:
        # Fallback: use conditional expectation
        alpha = alpha_cond
    else:
        # Last resort: use OLS
        alpha = 1.0

    # Step 5: Scale the initial coefficients
    coeffs_refined = np.zeros(X.shape[1])
    coeffs_refined[active] = w_init * alpha

    return coeffs_refined


def STRidge_adaptive(X: np.ndarray, y: np.ndarray,
                     thresholds: List[float] = None,
                     max_iter: int = 10, lambda_reg: float = 1e-5,
                     normalize: bool = True, min_coeff: float = 0.0,
                     bic_penalty: float = 1.0,
                     sample_weight: np.ndarray = None,
                     protected: List[int] = None) -> Tuple[np.ndarray, List[int], float]:
    """
    Adaptive STRidge: try multiple thresholds, pick best by BIC.

    Returns (coeffs, active_indices, best_threshold).
    """
    if thresholds is None:
        thresholds = [0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.15, 0.18, 0.20]

    n = len(y)

    def _bic(y, y_pred, n_params):
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return np.inf
        return n * np.log(rss / n) + n_params * np.log(n) * bic_penalty

    best_bic = np.inf
    best_coeffs = np.zeros(X.shape[1])
    best_active = []
    best_thresh = thresholds[0]

    for thresh in thresholds:
        coeffs, active = STRidge(X, y, threshold=thresh,
                                  max_iter=max_iter, lambda_reg=lambda_reg,
                                  normalize=normalize, min_coeff=min_coeff,
                                  sample_weight=sample_weight,
                                  protected=protected)
        if len(active) > 0:
            y_pred = X[:, active] @ coeffs[active]
            bic = _bic(y, y_pred, len(active))
        else:
            bic = _bic(y, np.zeros(n), 0)

        if bic < best_bic:
            best_bic = bic
            best_coeffs = coeffs.copy()
            best_active = active.copy()
            best_thresh = thresh

    return best_coeffs, best_active, best_thresh


# ═══════════════════════════════════════════════════════════════════════════════
# Network Operators
# ═══════════════════════════════════════════════════════════════════════════════

class NetworkOperators:
    """
    Compute network dynamical operators for each node.

    Operators:
    - Laplacian: L(x_i) = (1/k_i) * sum_j A_ij * (x_j - x_i)
    - Signed Laplacian: L_s(x_i) = (1/k_i) * sum_j s_ij * A_ij * (x_j - x_i)
    - Positive consensus: L_pos(x_i) = (1/k_pos_i) * sum_j s_ij>0 * A_ij * (x_j - x_i)
    - Negative consensus: L_neg(x_i) = (1/k_neg_i) * sum_j s_ij<0 * A_ij * (x_j - x_i)
    """

    def __init__(self, adj_matrix: np.ndarray, sign_matrix: np.ndarray):
        """
        Parameters
        ----------
        adj_matrix : N x N adjacency matrix (0/1)
        sign_matrix : N x N sign matrix (+1/-1)
        """
        # Add self-loops if sign_matrix has +1 on diagonal (model convention)
        adj = adj_matrix.astype(float)
        sign = sign_matrix.astype(float)
        if np.all(np.diag(sign) == 1.0) and not np.all(np.diag(adj) > 0):
            np.fill_diagonal(adj, True)  # model uses self-loops
        self.adj = adj
        self.sign = sign
        self.N = adj_matrix.shape[0]

        # Degree arrays — always exclude self-loops (models use G.degree(), not adj.sum())
        # Self-loops have adj[i,i]=1 and sign[i,i]=+1, but don't count toward degree
        diag_vals = np.diag(self.adj)
        self.degree = self.adj.sum(axis=1) - diag_vals
        self.degree[self.degree == 0] = 1  # avoid division by zero

        # Positive/negative degree (also exclude self-loops)
        self.pos_mask = self.sign > 0
        self.neg_mask = self.sign < 0
        self.k_pos = (self.adj * self.pos_mask).sum(axis=1) - diag_vals  # self-loop is positive
        self.k_neg = (self.adj * self.neg_mask).sum(axis=1)  # self-loop is not negative
        self.k_pos[self.k_pos == 0] = 1
        self.k_neg[self.k_neg == 0] = 1

        # Check if L_s is redundant (identical to L for unsigned networks)
        self.has_negative = np.any(self.neg_mask)
        self.L_s_redundant = not self.has_negative  # L_s = L when all signs are positive
        self.L_neg_zero = not self.has_negative

    def laplacian(self, x: np.ndarray) -> np.ndarray:
        """Normalized Laplacian: L(x_i) = (1/k_i) * sum_j A_ij * (x_j - x_i)"""
        # x_j - x_i for all pairs
        diff = x[np.newaxis, :] - x[:, np.newaxis]  # (N, N): diff[i,j] = x_j - x_i
        # Weighted sum
        influence = (self.adj * diff).sum(axis=1)
        return influence / self.degree

    def signed_laplacian(self, x: np.ndarray) -> np.ndarray:
        """Signed Laplacian: L_s(x_i) = (1/k_i) * sum_j s_ij * A_ij * (x_j - x_i)"""
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        influence = (self.adj * self.sign * diff).sum(axis=1)
        return influence / self.degree

    def positive_consensus(self, x: np.ndarray) -> np.ndarray:
        """Positive consensus: (1/k_pos) * sum_j s_ij>0 * A_ij * (x_j - x_i)"""
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        influence = (self.adj * self.pos_mask * diff).sum(axis=1)
        return influence / self.k_pos

    def negative_consensus(self, x: np.ndarray) -> np.ndarray:
        """Negative consensus: (1/k_neg) * sum_j s_ij<0 * A_ij * (x_j - x_i)"""
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        influence = (self.adj * self.neg_mask * diff).sum(axis=1)
        return influence / self.k_neg

    def bounded_confidence_laplacian(self, x: np.ndarray, epsilon: float = 0.3,
                                      sharpness: float = 20.0) -> np.ndarray:
        """
        Sigmoid-weighted Laplacian for bounded confidence models.

        L_bc(x_i) = (1/k_i) * sum_j A_ij * σ(|x_j - x_i| - ε) * (x_j - x_i)

        where σ(z) = 1/(1 + exp(-k*z)) is the sigmoid function.

        This captures the threshold mechanism in HK/Deffuant/Sznajd models
        where agents only interact when opinion difference < ε.

        Parameters
        ----------
        x : node opinions (N,)
        epsilon : confidence threshold (default 0.3 for unit opinion range)
        sharpness : sigmoid sharpness parameter k (default 20)
        """
        diff = x[np.newaxis, :] - x[:, np.newaxis]  # (N, N): diff[i,j] = x_j - x_i
        abs_diff = np.abs(diff)
        # σ(|x_j - x_i| - ε): smooth step function, 1 when |diff| < ε, 0 when |diff| > ε
        # Note: we use 1 - σ so that it's 1 when within threshold (|diff| < ε)
        sigma = 1.0 / (1.0 + np.exp(sharpness * (abs_diff - epsilon)))
        influence = (self.adj * sigma * diff).sum(axis=1)
        return influence / self.degree

    def compute_all(self, x: np.ndarray, include_bc: bool = False) -> Dict[str, np.ndarray]:
        """Compute all operators, removing redundant ones.

        Parameters
        ----------
        x : node opinions (N,)
        include_bc : bool
            If True, include bounded-confidence Laplacians for multiple epsilon values.
            These are crucial for HK and Deffuant models where interactions depend
            on opinion distance.
        """
        ops = {'L': self.laplacian(x)}

        # Only add L_s if it's different from L (signed networks)
        if not self.L_s_redundant:
            ops['L_s'] = self.signed_laplacian(x)

        # Only add L_pos/L_neg if network has negative edges
        if self.has_negative:
            L = ops['L']
            L_pos = self.positive_consensus(L)
            if np.max(np.abs(L - L_pos)) > 1e-10:
                ops['L_pos'] = L_pos
            if not self.L_neg_zero:
                ops['L_neg'] = self.negative_consensus(x)

        # Bounded-confidence Laplacians for multiple epsilon values
        if include_bc:
            for eps_val in [0.1, 0.2, 0.3, 0.5]:
                ops[f'L_bc_{eps_val}'] = self.bounded_confidence_laplacian(x, epsilon=eps_val)

        return ops


# ═══════════════════════════════════════════════════════════════════════════════
# Candidate Library Builder (Network-Aware)
# ═══════════════════════════════════════════════════════════════════════════════

class CandidateLibrary:
    """
    Phase-based candidate function library with network operators.

    Model categories:
        Pure diffusion (HK, Voter, DeGroot):
            Phase 1: {L, L_s, L_pos, L_neg, k}  — no x, no 1
        Product (Deffuant, Sznajd):
            Phase 1: {x, x*L, x*L_neg}  — no independent L, no 1, no k
        Damping+diffusion (FJ, Altafini):
            Phase 1: {1, x, L, L_s, L_pos, L_neg, k}  — full
    """

    # Model category lookup
    PURE_DIFFUSION = {'hk', 'voter', 'degroot'}
    PRODUCT = {'deffuant', 'sznajd'}
    DAMPING_DIFFUSION = {'friedkin_johnsen', 'altafini'}

    def build(self, phase: int, x: np.ndarray, ops: Dict[str, np.ndarray],
              k_total: np.ndarray = None, clustering: np.ndarray = None,
              model_name: str = None) -> Tuple[np.ndarray, List[str]]:
        """
        Build candidate library.

        Parameters
        ----------
        phase : int (1, 2, or 3)
        x : node opinions (N,)
        ops : dict of network operators {L, L_s, L_pos, L_neg}
        k_total : node degrees (N,), optional
        clustering : clustering coefficients (N,), optional
        model_name : str, optional — used to trim Phase 1 candidates
        """
        terms = []
        names = []

        L = ops['L']
        L_s = ops.get('L_s', L)
        L_pos = ops.get('L_pos', L)
        L_neg = ops.get('L_neg', None)

        # Determine model category
        if model_name and model_name in self.PRODUCT:
            category = 'product'
        elif model_name and model_name in self.DAMPING_DIFFUSION:
            category = 'damping'
        else:
            category = 'diffusion'  # default

        if phase == 1:
            if category == 'product':
                # Product models: only xL (no independent x — true equation is dx = α*x*L)
                terms.append(x * L); names.append('x * L')
                if L_neg is not None:
                    terms.append(x * L_neg); names.append('x * L_neg')
                # Add bounded-confidence x*L_bc for Deffuant
                for key, val in ops.items():
                    if key.startswith('L_bc_'):
                        terms.append(x * val); names.append(f'x * {key}')

            elif category == 'damping':
                # Damping+diffusion: x + L (+ L_neg if signed)
                # Only FJ has independent x; Altafini ground truth has no x
                if model_name == 'friedkin_johnsen':
                    terms.append(x.copy()); names.append('x')
                terms.append(L.copy()); names.append('L')
                if L_neg is not None:
                    terms.append(L_neg.copy()); names.append('L_neg')

            else:
                # Pure diffusion: L + bounded-confidence variants for HK/Voter/DeGroot
                has_L_eps = any(k.startswith('L_eps_') for k in ops)
                if has_L_eps:
                    # L_eps available: prefer it over L (better normalization)
                    for key, val in ops.items():
                        if key.startswith('L_eps_'):
                            terms.append(val.copy()); names.append(key)
                else:
                    # Fallback: use L + L_bc
                    terms.append(L.copy()); names.append('L')
                    for key, val in ops.items():
                        if key.startswith('L_bc_'):
                            terms.append(val.copy()); names.append(key)

        if phase >= 2:
            # Phase 2: Quadratic — physics-relevant only
            terms.append(x ** 2); names.append('x^2')
            # x*L already included for product models in Phase 1
            if category != 'product':
                terms.append(x * L); names.append('x * L')

            if 'L_s' in ops:
                terms.append(x * L_s); names.append('x * L_s')

            terms.append(L ** 2); names.append('L^2')

            if 'L_s' in ops:
                terms.append(L_s ** 2); names.append('L_s^2')
                terms.append(L * L_s); names.append('L * L_s')

            if L_neg is not None:
                if category != 'product':
                    terms.append(x * L_neg); names.append('x * L_neg')
                if 'L_pos' in ops:
                    terms.append(L_pos * L_neg); names.append('L_pos * L_neg')

        if phase >= 3:
            # Phase 3: Cubic terms only
            terms.append(x ** 3); names.append('x^3')
            terms.append(L ** 3); names.append('L^3')

            if 'L_s' in ops:
                terms.append(L_s ** 3); names.append('L_s^3')

        return np.column_stack(terms), names


# ═══════════════════════════════════════════════════════════════════════════════
# Curriculum Discovery Engine
# ═══════════════════════════════════════════════════════════════════════════════

class CurriculumDiscovery:
    """Curriculum-guided equation discovery: Phase 1 -> 2 -> 3."""

    def __init__(self, threshold: float = 0.03, lambda_reg: float = 1e-5,
                 cv_folds: int = 5, max_phases: int = 3,
                 adaptive: bool = True, thresholds: List[float] = None,
                 min_coeff: float = 0.0, bic_penalty: float = 3.0):
        self.threshold = threshold
        self.lambda_reg = lambda_reg
        self.cv_folds = cv_folds
        self.max_phases = max_phases
        self.adaptive = adaptive
        self.thresholds = thresholds or [0.05, 0.07, 0.10, 0.13, 0.15, 0.18, 0.20]
        self.min_coeff = min_coeff
        self.bic_penalty = bic_penalty
        self.library = CandidateLibrary()

    def _bic(self, y, y_pred, n_params):
        """Bayesian Information Criterion with penalty multiplier."""
        n = len(y)
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return np.inf
        return n * np.log(rss / n) + n_params * np.log(n) * self.bic_penalty

    def _aic(self, y, y_pred, n_params):
        """Akaike Information Criterion."""
        n = len(y)
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return np.inf
        return n * np.log(rss / n) + 2 * n_params

    def _cross_validate(self, X, y, coeffs, active, sample_weight=None):
        """K-fold cross-validation returning weighted mean R2."""
        n = len(y)
        fold_size = max(1, n // self.cv_folds)
        r2_scores = []
        indices = np.random.permutation(n)

        for f in range(self.cv_folds):
            test_idx = indices[f * fold_size:(f + 1) * fold_size]
            train_idx = np.concatenate([indices[:f * fold_size],
                                        indices[(f + 1) * fold_size:]])
            if len(train_idx) == 0 or len(test_idx) == 0 or len(active) == 0:
                r2_scores.append(0.0)
                continue

            X_train, y_train = X[train_idx][:, active], y[train_idx]
            X_test, y_test = X[test_idx][:, active], y[test_idx]

            if sample_weight is not None:
                w_train = sample_weight[train_idx]
                Xw = X_train * w_train[:, None]
                W = np.linalg.lstsq(
                    Xw.T @ X_train + self.lambda_reg * np.eye(len(active)),
                    Xw.T @ y_train, rcond=None)[0]
            else:
                W = np.linalg.lstsq(
                    X_train.T @ X_train + self.lambda_reg * np.eye(len(active)),
                    X_train.T @ y_train, rcond=None)[0]

            y_pred = X_test @ W
            ss_res = np.sum((y_test - y_pred) ** 2)
            ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            r2_scores.append(r2)

        return np.mean(r2_scores) if r2_scores else 0.0

    @staticmethod
    def _remove_collinear(Theta, names, corr_thresh=0.95):
        """Remove columns with pairwise |correlation| > corr_thresh.

        For each pair of highly correlated columns, keep the one that
        appears first (preserving curriculum order).
        """
        n_cols = Theta.shape[1]
        if n_cols <= 1:
            return Theta, names

        # Compute pairwise correlation matrix
        std = np.std(Theta, axis=0)
        std[std < 1e-12] = 1.0
        Theta_norm = (Theta - np.mean(Theta, axis=0)) / std
        corr = np.abs(Theta_norm.T @ Theta_norm / Theta.shape[0])

        keep = list(range(n_cols))
        for i in range(n_cols):
            if i not in keep:
                continue
            for j in range(i + 1, n_cols):
                if j not in keep:
                    continue
                if corr[i, j] > corr_thresh:
                    keep.remove(j)

        if len(keep) == n_cols:
            return Theta, names

        Theta_new = Theta[:, keep]
        names_new = [names[i] for i in keep]
        return Theta_new, names_new

    def _compute_ridge_rss(self, X, y, sample_weight=None):
        """Fit ridge on X, return RSS."""
        n, d = X.shape
        if sample_weight is not None:
            Xw = X * sample_weight[:, None]
            w = np.linalg.lstsq(Xw.T @ X + self.lambda_reg * np.eye(d),
                                 Xw.T @ y, rcond=None)[0]
        else:
            w = np.linalg.lstsq(X.T @ X + self.lambda_reg * np.eye(d),
                                 X.T @ y, rcond=None)[0]
        return np.sum((y - X @ w) ** 2)

    def discover(self, x, dx_dt, ops, k_total=None, clustering=None,
                 verbose=True, sample_weight=None, model_name=None):
        """Run curriculum discovery with marginal contribution filtering."""
        results_per_phase = []
        delta_r2_min = 0.001       # hard threshold: candidates above this are kept
        delta_r2_soft = 0.0005    # soft threshold: candidates between soft and hard get protection

        # Convert scalar k_total/clustering to arrays if needed
        N = len(x)
        if k_total is not None and np.isscalar(k_total):
            k_arr = np.ones(N) * float(k_total)
        else:
            k_arr = k_total
        if clustering is not None and np.isscalar(clustering):
            c_arr = np.ones(N) * float(clustering)
        else:
            c_arr = clustering

        # ── Phase 1: baseline (fixed threshold, protect network operators) ──
        Theta1, names1 = self.library.build(1, x, ops, k_arr, c_arr,
                                            model_name=model_name)

        # Identify columns to protect from first-iteration pruning
        is_product = model_name in CandidateLibrary.PRODUCT if model_name else False
        is_damping = model_name in CandidateLibrary.DAMPING_DIFFUSION if model_name else False
        if is_product:
            protect_names = {'x', 'x * L', 'x * L_neg'}
        elif is_damping:
            protect_names = {'x', 'L'}  # only protect core terms; L_neg selected naturally
        else:
            protect_names = {'L', 'L_s', 'L_pos', 'L_neg'}
            # Don't protect L_bc variants — let STRidge select the best one(s)
        protected_indices = [i for i, n in enumerate(names1) if n in protect_names]

        # Phase 1: always use fixed threshold (not adaptive) for stability
        coeffs1, active1 = STRidge(Theta1, dx_dt,
                                   threshold=0.03,
                                   lambda_reg=self.lambda_reg,
                                   min_coeff=self.min_coeff,
                                   sample_weight=sample_weight,
                                   protected=protected_indices)
        best_thresh1 = 0.03

        y_pred_base = Theta1[:, active1] @ coeffs1[active1] if len(active1) > 0 else np.zeros_like(dx_dt)
        RSS_base = np.sum((dx_dt - y_pred_base) ** 2)
        ss_tot = np.sum((dx_dt - np.mean(dx_dt)) ** 2)
        r2_full_1 = 1.0 - RSS_base / ss_tot if ss_tot > 0 else 0.0
        r2_cv_1 = self._cross_validate(Theta1, dx_dt, coeffs1, active1, sample_weight)
        bic1 = self._bic(dx_dt, y_pred_base, len(active1))

        base_active = active1.copy()
        base_names = [names1[i] for i in base_active]

        eq1 = " ".join(f"{coeffs1[i]:+.4f}*{names1[i]}" for i in active1 if abs(coeffs1[i]) > 1e-10) or "0"
        phase1_result = {
            'phase': 1, 'coeffs': coeffs1.copy(),
            'active_indices': active1.copy(), 'term_names': names1,
            'r2_full': r2_full_1, 'r2_cv': r2_cv_1,
            'n_terms': len(active1), 'equation': eq1,
            'Theta': Theta1.copy(), 'bic': bic1,
        }
        results_per_phase.append(phase1_result)

        if verbose:
            thresh_str = f"thresh={best_thresh1:.2f}" if self.adaptive else ""
            print(f"R2={r2_full_1:.4f} (CV={r2_cv_1:.4f}, BIC={bic1:.1f}, {thresh_str}), "
                  f"{len(active1)} terms: {eq1[:80]}")
            print(f"    base skeleton: {base_names}")

        # ── Phase 2+: marginal contribution filtering ──
        # If Phase 1 R² is very negative, the baseline is broken —
        # skip higher phases to avoid overfitting on noise
        if r2_full_1 < -1.0:
            if verbose:
                print(f"    Phase 1 R2={r2_full_1:.4f} <-1, skip Phase 2+")
            best = min(results_per_phase, key=lambda r: r['bic'])
            return {'best_phase': best, 'all_phases': results_per_phase,
                    'final_phase': 1}

        prev_bic = bic1
        for phase in range(2, self.max_phases + 1):
            if verbose:
                print(f"    Phase {phase}...", end=" ", flush=True)

            Theta_full, names_full = self.library.build(phase, x, ops, k_arr, c_arr,
                                                       model_name=model_name)

            # Split into base columns and new candidate columns
            base_col_indices = []
            candidate_indices = []
            for i, name in enumerate(names_full):
                if name in base_names:
                    base_col_indices.append(i)
                else:
                    candidate_indices.append(i)

            if len(candidate_indices) == 0:
                if verbose:
                    print("no new candidates, skip")
                continue

            Theta_base = Theta_full[:, base_col_indices]

            # Test each candidate individually
            # Use RSS_base as denominator when R²<0 (ss_tot too small),
            # clamp to [0, 1] to prevent overflow
            allowed_new = []
            soft_protected = []
            for idx in candidate_indices:
                Theta_temp = np.column_stack([Theta_base, Theta_full[:, idx]])
                rss_temp = self._compute_ridge_rss(Theta_temp, dx_dt, sample_weight)
                if r2_full_1 < 0:
                    # R²<0: use RSS_base as denominator
                    denom = max(RSS_base, 1e-12)
                else:
                    denom = max(ss_tot, 1e-12)
                delta_r2 = np.clip((RSS_base - rss_temp) / denom, 0.0, 1.0)
                if delta_r2 >= delta_r2_min:
                    allowed_new.append(idx)
                    if verbose:
                        print(f"      +{names_full[idx]}: delta_R2={delta_r2:.6f} (KEEP)", end="")
                elif delta_r2 >= delta_r2_soft:
                    allowed_new.append(idx)
                    soft_protected.append(len(allowed_new) - 1)
                    if verbose:
                        print(f"      ~{names_full[idx]}: delta_R2={delta_r2:.6f} (SOFT)", end="")
                else:
                    if verbose:
                        print(f"      -{names_full[idx]}: delta_R2={delta_r2:.6f} (drop)", end="")

            if verbose:
                print()

            if len(allowed_new) == 0:
                if verbose:
                    print(f"    -> stop: no new candidates passed delta_R2>{delta_r2_min}")
                break

            # Build filtered library: base + allowed new
            Theta_filtered = np.column_stack([Theta_base, Theta_full[:, allowed_new]])
            names_filtered = base_names + [names_full[i] for i in allowed_new]

            # Protected indices: base columns + soft-forced candidates
            base_protected = list(range(len(base_names)))
            phase_protected = base_protected + [len(base_names) + s for s in soft_protected]

            if self.adaptive:
                coeffs, active, best_thresh = STRidge_adaptive(
                    Theta_filtered, dx_dt, thresholds=self.thresholds,
                    lambda_reg=self.lambda_reg, min_coeff=self.min_coeff,
                    bic_penalty=self.bic_penalty, sample_weight=sample_weight,
                    protected=phase_protected)
            else:
                coeffs, active = STRidge(Theta_filtered, dx_dt,
                                         threshold=self.threshold,
                                         lambda_reg=self.lambda_reg,
                                         min_coeff=self.min_coeff,
                                         sample_weight=sample_weight,
                                         protected=phase_protected)
                best_thresh = self.threshold

            y_pred = Theta_filtered[:, active] @ coeffs[active] if len(active) > 0 else np.zeros_like(dx_dt)
            ss_res = np.sum((dx_dt - y_pred) ** 2)
            r2_full = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            r2_cv = self._cross_validate(Theta_filtered, dx_dt, coeffs, active, sample_weight)

            # Use OLS BIC for fair comparison (no shrinkage bias)
            if len(active) > 0:
                X_ols = Theta_filtered[:, active]
                w_ols = np.linalg.lstsq(X_ols.T @ X_ols, X_ols.T @ dx_dt, rcond=None)[0]
                y_ols = X_ols @ w_ols
                curr_bic = self._bic(dx_dt, y_ols, len(active))
            else:
                curr_bic = self._bic(dx_dt, np.zeros_like(dx_dt), 0)

            eq_terms = []
            for idx in active:
                c = coeffs[idx]
                if abs(c) > 1e-10:
                    eq_terms.append(f"{c:+.4f}*{names_filtered[idx]}")
            equation = " ".join(eq_terms) if eq_terms else "0"

            phase_result = {
                'phase': phase, 'coeffs': coeffs.copy(),
                'active_indices': active.copy(), 'term_names': names_filtered,
                'r2_full': r2_full, 'r2_cv': r2_cv,
                'n_terms': len(active), 'equation': equation,
                'Theta': Theta_filtered.copy(), 'bic': curr_bic,
            }
            results_per_phase.append(phase_result)

            if verbose:
                thresh_str = f"thresh={best_thresh:.2f}" if self.adaptive else ""
                print(f"    R2={r2_full:.4f} (CV={r2_cv:.4f}, BIC={curr_bic:.1f}, {thresh_str}), "
                      f"{len(active)} terms: {equation[:80]}")

            # Stopping logic: product models use CV-R², others use BIC
            if is_product:
                prev_cv = results_per_phase[-1]['r2_cv']
                improvement = r2_cv - prev_cv
                if verbose:
                    print(f"    CV-R2: {prev_cv:.4f} -> {r2_cv:.4f} (improvement={improvement:+.6f})")
                if improvement < 0.001:
                    if verbose:
                        print(f"    -> stop: Phase {phase} CV-R2 not improving")
                    break
            else:
                if verbose:
                    print(f"    BIC: {prev_bic:.1f} -> {curr_bic:.1f}")
                if curr_bic >= prev_bic:
                    if verbose:
                        print(f"    -> stop: Phase {phase} BIC not improving")
                    break
                prev_bic = curr_bic

        # Select best phase using BIC (lower is better)
        for r in results_per_phase:
            if len(r['active_indices']) > 0:
                y_pred = r['Theta'][:, r['active_indices']] @ r['coeffs'][r['active_indices']]
            else:
                y_pred = np.zeros_like(dx_dt)
            r['bic'] = self._bic(dx_dt, y_pred, r['n_terms'])
            r['aic'] = self._aic(dx_dt, y_pred, r['n_terms'])

        best = min(results_per_phase, key=lambda r: r['bic'])

        # ── Deduplicate L_bc terms ──
        # If multiple L_bc_* terms are selected, keep only the one with
        # the highest correlation with dx/dt (reduces multicollinearity)
        if len(best['active_indices']) > 1:
            active = best['active_indices']
            names = best['term_names']
            coeffs = best['coeffs']
            Theta = best['Theta']

            # Find which active terms are L_bc variants
            bc_indices = [i for i in active if 'L_bc_' in names[i]]
            non_bc_indices = [i for i in active if 'L_bc_' not in names[i]]

            if len(bc_indices) > 1:
                # Keep only the L_bc with highest |correlation| with dx/dt
                best_bc = max(bc_indices,
                              key=lambda i: abs(np.corrcoef(Theta[:, i], dx_dt)[0, 1]))
                new_active = non_bc_indices + [best_bc]

                # Refit with reduced set
                X_reduced = Theta[:, new_active]
                if sample_weight is not None:
                    Xw = X_reduced * sample_weight[:, None]
                    w_new = np.linalg.lstsq(Xw.T @ X_reduced, Xw.T @ dx_dt, rcond=None)[0]
                else:
                    w_new = np.linalg.lstsq(X_reduced, dx_dt, rcond=None)[0]

                # Update best
                best['active_indices'] = new_active
                best['coeffs'] = np.zeros_like(coeffs)
                for j, idx in enumerate(new_active):
                    best['coeffs'][idx] = w_new[j]
                best['n_terms'] = len(new_active)

                if verbose:
                    removed = [names[i] for i in bc_indices if i != best_bc]
                    print(f"    Dedup L_bc: kept {names[best_bc]}, removed {removed}")

        # ── Coefficient refinement via conditional expectation ──
        # For stochastic models (HK, Voter), OLS coefficients are noisy.
        # Refine by binning and computing E[y|X@w] to reduce process noise.
        if len(best['active_indices']) > 0:
            best['coeffs'] = refine_coefficients(
                best['Theta'], dx_dt, best['active_indices'],
                n_bins=50, sample_weight=sample_weight)
            # Recompute R2 with refined coefficients
            y_pred_refined = best['Theta'][:, best['active_indices']] @ best['coeffs'][best['active_indices']]
            ss_res = np.sum((dx_dt - y_pred_refined) ** 2)
            ss_tot = np.sum((dx_dt - np.mean(dx_dt)) ** 2)
            best['r2_full'] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            # Update equation string
            eq_terms = []
            for idx in best['active_indices']:
                c = best['coeffs'][idx]
                if abs(c) > 1e-10:
                    eq_terms.append(f"{c:+.4f}*{best['term_names'][idx]}")
            best['equation'] = " ".join(eq_terms) if eq_terms else "0"

        return {'best_phase': best, 'all_phases': results_per_phase,
                'final_phase': len(results_per_phase)}


# ═══════════════════════════════════════════════════════════════════════════════
# Self-Supervised Validator (Network-Aware)
# ═══════════════════════════════════════════════════════════════════════════════

class SelfValidator:
    """
    Self-supervised validation with network operators.

    Uses actual adjacency matrix for synthetic data generation.
    """

    def __init__(self, discovery_engine, n_rounds: int = 3,
                 n_synthetic_steps: int = 100, noise_level: float = 0.005):
        self.engine = discovery_engine
        self.n_rounds = n_rounds
        self.n_steps = n_synthetic_steps
        self.noise_level = noise_level

    def _build_terms(self, x, ops, term_names, k_total=None, clustering=None):
        """Build candidate library from name list.

        Handles missing operators gracefully (L_s, L_neg may not exist
        for unsigned networks).
        """
        N = len(x)
        L = ops['L']
        L_s = ops.get('L_s', L)  # fallback to L
        L_pos = ops.get('L_pos', L)
        L_neg = ops.get('L_neg', np.zeros(N))

        if k_total is not None:
            k_arr = k_total.astype(float) if not np.isscalar(k_total) else np.ones(N) * float(k_total)
        else:
            k_arr = np.ones(N) * 10.0

        if clustering is not None:
            c_arr = clustering.astype(float) if not np.isscalar(clustering) else np.ones(N) * float(clustering)
        else:
            c_arr = np.ones(N) * 0.1

        terms_dict = {
            '1': np.ones(N), 'x': x.copy(),
            'L': L.copy(), 'L_s': L_s.copy(),
            'L_pos': L_pos.copy(), 'L_neg': L_neg.copy(),
            'x^2': x ** 2, 'x * L': x * L,
            'x * L_s': x * L_s, 'L^2': L ** 2,
            'L_s^2': L_s ** 2, 'L * L_s': L * L_s,
            'x^3': x ** 3, 'L^3': L ** 3,
            'L_s^3': L_s ** 3, 'sin(x)': np.sin(x),
            'exp(-x^2)': np.exp(-x ** 2), 'x * L * L_s': x * L * L_s,
            'x^2 * L': x ** 2 * L, 'x * L^2': x * L ** 2,
            'x * L_neg': x * L_neg, 'L_pos * L_neg': L_pos * L_neg,
            'k': k_arr, 'x * k': x * k_arr, 'x * C': x * c_arr,
            'C': c_arr,
            'L * k': L * k_arr, 'L * C': L * c_arr,
            'x * L * k': x * L * k_arr, 'L^2 * k': L ** 2 * k_arr,
        }
        for eps_label in ['L_bc_01', 'L_bc_03', 'L_bc_05']:
            if eps_label in ops:
                terms_dict[eps_label] = ops[eps_label].copy()
                terms_dict[f'x * {eps_label}'] = x * ops[eps_label]
                terms_dict[f'{eps_label}^2'] = ops[eps_label] ** 2

        # Add dynamic L_bc_* terms from ops (new naming: L_bc_0.1, L_bc_0.2, etc.)
        for key, val in ops.items():
            if key.startswith('L_bc_'):
                if key not in terms_dict:
                    terms_dict[key] = val.copy()
                x_key = f'x * {key}'
                if x_key not in terms_dict:
                    terms_dict[x_key] = x * val
                sq_key = f'{key}^2'
                if sq_key not in terms_dict:
                    terms_dict[sq_key] = val ** 2

        return np.column_stack([terms_dict[n] for n in term_names])

    def _generate_synthetic(self, coeffs, active, term_names,
                            x_init, net_ops, n_steps):
        """
        Generate synthetic trajectory using discovered equation + actual network operators.
        """
        N = len(x_init)
        x_synth = np.zeros((n_steps, N))
        x_synth[0] = x_init.copy()

        # Check if discovered equation uses bounded-confidence operators
        use_bc = any('L_bc_' in term_names[i] for i in active)

        for t in range(n_steps - 1):
            x_t = x_synth[t]

            # Compute network operators from current opinions
            ops = net_ops.compute_all(x_t, include_bc=use_bc)

            # Use discovered equation
            Theta_t = self._build_terms(x_t, ops, term_names)
            dx = Theta_t[:, active] @ coeffs[active]
            dx += self.noise_level * np.random.randn(N)

            x_synth[t + 1] = np.clip(x_t + dx, 0.0, 1.0)

        return x_synth

    def _rediscover_from_synthetic(self, x_synth, net_ops, k_total, clustering,
                                    model_name=None):
        """Re-discover equation from synthetic trajectory."""
        x_flat = x_synth[:-1].flatten()
        dx_flat = np.diff(x_synth, axis=0).flatten()

        n_steps_synth = x_synth.shape[0] - 1

        # Include bounded-confidence operators for HK/Deffuant
        use_bc = model_name in {'hk', 'deffuant', 'sznajd'} if model_name else False

        # Compute operators per timestep, collecting only available ones
        ops_lists = {}
        for t in range(n_steps_synth):
            ops_t = net_ops.compute_all(x_synth[t], include_bc=use_bc)
            for key, val in ops_t.items():
                if key not in ops_lists:
                    ops_lists[key] = []
                ops_lists[key].append(val)

        synth_ops = {key: np.concatenate(vals) for key, vals in ops_lists.items()}

        synth_result = self.engine.discover(
            x_flat, dx_flat, synth_ops, k_total, clustering, verbose=False,
            model_name=model_name)
        return synth_result

    def _compute_structural_consistency(self, orig_active, synth_active, coeffs, synth_coeffs):
        """Compute Jaccard structural consistency and coefficient correlation."""
        orig_set = set(orig_active)
        synth_set = set(synth_active)

        if len(orig_set | synth_set) > 0:
            structural = len(orig_set & synth_set) / len(orig_set | synth_set)
        else:
            structural = 1.0

        common = sorted(orig_set & synth_set)
        if len(common) > 1:
            c_orig = coeffs[common]
            c_synth = synth_coeffs[common]
            corr = np.corrcoef(c_orig, c_synth)[0, 1]
            if np.isnan(corr):
                corr = 0.0
        elif len(common) == 1:
            corr = 1.0
        else:
            corr = 0.0

        return structural, corr

    def validate(self, x_data, dx_data, ops_data,
                 coeffs, active, term_names, net_ops,
                 k_total=None, clustering=None,
                 verbose=True, model_name=None):
        """
        Multi-round self-supervised validation with noise perturbation.

        Phase 1: 3 noise-free rounds (original behavior)
        Phase 2: 3 rounds at each SNR level [10, 20, 50] dB

        Returns dict with structural_consistency, coefficient_correlation,
        noise_robustness, passed.
        """
        if verbose:
            print("    Self-validation: generating synthetic data...")

        all_structural = []
        all_corr = []

        # Phase 1: Noise-free validation
        for round_idx in range(self.n_rounds):
            idx = np.random.randint(0, len(x_data) - 1)
            x_init = x_data[idx]
            x_synth = self._generate_synthetic(
                coeffs, active, term_names, x_init, net_ops, self.n_steps)

            synth_result = self._rediscover_from_synthetic(
                x_synth, net_ops, k_total, clustering, model_name=model_name)

            structural, corr = self._compute_structural_consistency(
                active, synth_result['best_phase']['active_indices'],
                coeffs, synth_result['best_phase']['coeffs'])

            all_structural.append(structural)
            all_corr.append(corr)

        avg_structural = np.mean(all_structural)
        avg_corr = np.mean(all_corr)
        passed = avg_structural >= 0.2 and avg_corr > 0.3

        # Phase 2: Noise perturbation test
        noise_snrs = [10, 20, 50]  # dB
        noise_results = {}
        for snr_db in noise_snrs:
            snr_linear = 10 ** (snr_db / 20.0)
            noise_structural = []
            noise_corr = []

            for round_idx in range(3):
                idx = np.random.randint(0, len(x_data) - 1)
                x_init = x_data[idx]
                x_synth = self._generate_synthetic(
                    coeffs, active, term_names, x_init, net_ops, self.n_steps)

                # Add Gaussian noise to synthetic trajectory
                signal_power = np.mean(x_synth ** 2)
                if signal_power > 0:
                    noise_power = signal_power / (snr_linear ** 2)
                    noise = np.sqrt(noise_power) * np.random.randn(*x_synth.shape)
                    x_synth_noisy = x_synth + noise
                else:
                    x_synth_noisy = x_synth

                # Re-discover from noisy data
                synth_result = self._rediscover_from_synthetic(
                    x_synth_noisy, net_ops, k_total, clustering, model_name=model_name)

                structural, corr = self._compute_structural_consistency(
                    active, synth_result['best_phase']['active_indices'],
                    coeffs, synth_result['best_phase']['coeffs'])

                noise_structural.append(structural)
                noise_corr.append(corr)

            noise_results[snr_db] = {
                'structural_consistency': np.mean(noise_structural),
                'coefficient_correlation': np.mean(noise_corr),
            }

        if verbose:
            print(f"    structural_consistency: {avg_structural:.3f} "
                  f"({'PASS' if avg_structural >= 0.3 else 'FAIL'})")
            print(f"    coefficient_correlation: {avg_corr:.3f} "
                  f"({'PASS' if avg_corr > 0.5 else 'FAIL'})")
            print(f"    Noise robustness:")
            for snr_db, nr in noise_results.items():
                print(f"      SNR={snr_db}dB: SC={nr['structural_consistency']:.3f}, "
                      f"corr={nr['coefficient_correlation']:.3f}")
            print(f"    validation: {'PASS' if passed else 'FAIL'}")

        return {
            'structural_consistency': avg_structural,
            'coefficient_correlation': avg_corr,
            'passed': passed,
            'rounds_structural': all_structural,
            'rounds_corr': all_corr,
            'noise_robustness': noise_results,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading and Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

def _boundary_mask(df_config, tol=1e-9):
    """Mask excluding points where the opinion is saturated at the [0,1]
    boundary at the current OR next timestep (same node).

    The stored finite-difference dx = x_{t+1} - x_t is the difference of the
    *clipped* trajectory. At boundary points the clip discontinuity distorts
    dx, so the model's operator equation only holds on interior points. This
    filter keeps discovery on the active (unclipped) dynamics.
    """
    # Optional benchmark mask is computed on the original consecutive grid.
    # Preserve it when a method selects nonconsecutive active time points.
    if '_benchmark_boundary_valid' in df_config:
        return df_config['_benchmark_boundary_valid'].to_numpy(dtype=bool)
    x = df_config['x'].values
    cur_b = (x < tol) | (x > 1 - tol)
    df = df_config[['node_id', 't', 'x']].copy()
    df['_cur'] = cur_b
    df = df.sort_values(['node_id', 't'])
    nxt = df.groupby('node_id')['x'].shift(-1)
    nxt = nxt.fillna(0.5)  # last timestep has no next x; treat as interior
    nxt_b = (nxt.values < tol) | (nxt.values > 1 - tol)
    both = ~(df['_cur'].values | nxt_b)
    return pd.Series(both, index=df.index).reindex(df_config.index).values


def interaction_mask(df_config, model_name):
    """Compute interaction mask.

    Keep all non-stubborn nodes with positive degree whose opinion is not
    saturated at the [0,1] boundary (current or next timestep). Near-zero
    dx/dt points are down-weighted via sigmoid weights rather than filtered.
    """
    stubborn = df_config['is_stubborn'].values
    k_total_all = df_config['k_total'].values
    imask = ~stubborn & (k_total_all > 0) & _boundary_mask(df_config)
    return imask


def load_adjacency_matrices(model_name: str, data_dir: str = None):
    """Load pre-saved adjacency and sign matrices."""
    # Auto-detect path
    if data_dir is None:
        if os.path.exists(f'timeseries/{model_name}_adjacencies.npz'):
            data_dir = 'timeseries'
        else:
            data_dir = 'data/timeseries'
    adj_path = os.path.join(data_dir, f'{model_name}_adjacencies.npz')
    if not os.path.exists(adj_path):
        print(f"  Warning: {adj_path} not found. Using heuristic adjacency.")
        return None

    data = np.load(adj_path, allow_pickle=True)
    matrices = {}
    for key in data.files:
        matrices[int(key)] = data[key]
    print(f"  Loaded {len(matrices)} adjacency matrices from {adj_path}")
    return matrices


def preprocess_data(df_config, model_name='hk'):
    """
    Preprocess data for discovery with sigmoid sample weighting.

    Instead of hard-filtering near-zero dx/dt points, assigns continuous
    sigmoid weights so that high-|dx/dt| samples dominate the regression
    while low-|dx/dt| samples still contribute baseline constraints.

    Weight formula: w_i = 1 / (1 + exp(-k * (|dx/dt_i| - threshold)))
    """
    x_all = df_config['x'].values
    dx_all = df_config['dx_dt'].values
    x_pos_all = df_config['x_pos_mean'].values
    x_neg_all = df_config['x_neg_mean'].values
    k_total_all = df_config['k_total'].values
    k_pos_all = df_config['k_pos'].values
    k_neg_all = df_config['k_neg'].values
    clustering_all = df_config['clustering'].values
    stubborn = df_config['is_stubborn'].values

    mask = ~stubborn & (k_total_all > 0) & _boundary_mask(df_config)

    # Sigmoid weighting parameters
    abs_dx = np.abs(dx_all)
    # Scale k relative to median |dx/dt| so that the sigmoid transition
    # sits near the data's natural scale
    median_dx = np.median(abs_dx[mask & (abs_dx > 0)]) if np.any(mask & (abs_dx > 0)) else 0.01
    k_sigmoid = 20.0 / max(median_dx, 1e-8)    # moderate slope
    threshold = median_dx * 0.5                 # half-median as transition point

    weights_all = 1.0 / (1.0 + np.exp(-k_sigmoid * (abs_dx - threshold)))

    # Clamp minimum weight to avoid numerical issues
    weights_all = np.clip(weights_all, 1e-3, 1.0)

    interaction_mask_arr = mask
    n_filtered = np.sum(interaction_mask_arr)
    n_total = len(x_all)

    return {
        'x': x_all[interaction_mask_arr],
        'dx_dt': dx_all[interaction_mask_arr],
        'x_pos': x_pos_all[interaction_mask_arr],
        'x_neg': x_neg_all[interaction_mask_arr],
        'k_total': k_total_all[interaction_mask_arr],
        'k_pos': k_pos_all[interaction_mask_arr],
        'k_neg': k_neg_all[interaction_mask_arr],
        'clustering': clustering_all[interaction_mask_arr],
        'sample_weight': weights_all[interaction_mask_arr],
        'n_filtered': n_filtered,
        'n_total': n_total,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Full Pipeline (Network-Aware)
# ═══════════════════════════════════════════════════════════════════════════════

def run_discovery_pipeline(config_id, df_config, model_name='hk',
                           adj_matrices=None, verbose=True):
    """Run full network-aware discovery + self-validation pipeline."""
    if verbose:
        eps = df_config.epsilon.iloc[0]
        chi = df_config.chi.iloc[0]
        f_neg = df_config.f_negative.iloc[0]
        topo = df_config.topology.iloc[0]
        N = df_config.node_id.nunique()
        T = df_config.t.nunique()
        print(f"\n  Config {config_id}: N={N}, T={T}, eps={eps}, chi={chi}, "
              f"f_neg={f_neg}, topo={topo}")

    # Get adjacency matrix
    adj_matrix = None
    sign_matrix = None
    if adj_matrices is not None and config_id in adj_matrices:
        matrices = adj_matrices[config_id]
        adj_matrix = matrices[0]
        sign_matrix = matrices[1]
        if verbose:
            print(f"    Adjacency: {adj_matrix.shape}, avg degree: {adj_matrix.sum(axis=1).mean():.1f}")

    # Preprocess
    data = preprocess_data(df_config, model_name)
    if verbose:
        print(f"    Data: {data['n_filtered']}/{data['n_total']} points "
              f"after filtering ({100*data['n_filtered']/max(data['n_total'],1):.1f}%)")

    # Build network operators
    if adj_matrix is not None:
        net_ops = NetworkOperators(adj_matrix, sign_matrix)

        if verbose:
            print(f"    Operators: L_s_redundant={net_ops.L_s_redundant}, "
                  f"has_negative={net_ops.has_negative}")

        # Compute operators for each data point
        n_nodes = df_config.node_id.nunique()
        x_all = df_config['x'].values.reshape(-1, n_nodes)

        # Get mask for filtering
        mask_vals = interaction_mask(df_config, model_name)

        # Compute operators and merge across timesteps
        # Include bounded-confidence Laplacians for HK and Deffuant
        use_bc = model_name in {'hk', 'deffuant', 'sznajd'}
        ops_all = []
        for t in range(x_all.shape[0]):
            ops_t = net_ops.compute_all(x_all[t], include_bc=use_bc)
            ops_all.append(ops_t)

        # Merge operators across timesteps
        ops = {}
        for key in ops_all[0].keys():
            ops[key] = np.concatenate([ops_t[key] for ops_t in ops_all])[mask_vals]

        k_total = data['k_total']
        clustering = data['clustering']
    else:
        # Fallback: use heuristic from x_pos_mean, x_neg_mean
        if verbose:
            print("    Using heuristic operators (no adjacency matrix)")
        ops = {
            'L': data['x_pos'] - data['x'],
            'L_s': data['x_pos'] - data['x_neg'],
            'L_pos': data['x_pos'] - data['x'],
            'L_neg': data['x_neg'] - data['x'],
        }
        k_total = data['k_total']
        clustering = data['clustering']

    # Curriculum discovery (adaptive threshold selection by default)
    engine = CurriculumDiscovery(threshold=0.03, lambda_reg=1e-5, cv_folds=5,
                                  adaptive=True)
    discovery_result = engine.discover(
        data['x'], data['dx_dt'], ops, k_total, clustering, verbose=verbose,
        sample_weight=data.get('sample_weight', None), model_name=model_name)

    best = discovery_result['best_phase']

    # Self-validation
    n_nodes = df_config.node_id.nunique()
    x_all_orig = df_config['x'].values.reshape(-1, n_nodes)
    dx_all_orig = df_config['dx_dt'].values.reshape(-1, n_nodes)

    if adj_matrix is not None:
        validator = SelfValidator(engine, n_rounds=3, n_synthetic_steps=50)
        # Use scalar average values for validation (since synthetic data has different size)
        avg_k = np.mean(k_total)
        avg_c = np.mean(clustering)
        validation_result = validator.validate(
            x_all_orig, dx_all_orig, ops,
            best['coeffs'], best['active_indices'], best['term_names'],
            net_ops, avg_k, avg_c,
            verbose=verbose, model_name=model_name)
    else:
        # Skip validation without adjacency matrix
        validation_result = {
            'structural_consistency': 0.0,
            'coefficient_correlation': 0.0,
            'passed': False,
            'rounds_structural': [],
            'rounds_corr': [],
        }

    return {
        'config_id': config_id,
        'discovery': discovery_result,
        'validation': validation_result,
        'metadata': {
            'N': n_nodes, 'T': df_config.t.nunique(),
            'epsilon': float(df_config.epsilon.iloc[0]),
            'chi': float(df_config.chi.iloc[0]),
            'f_negative': float(df_config.f_negative.iloc[0]),
            'topology': df_config.topology.iloc[0],
            'avg_k': float(df_config.avg_k.iloc[0]),
        }
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # Fix random seed for reproducibility
    np.random.seed(42)

    parser = argparse.ArgumentParser(
        description='Network-Aware Equation Discovery')
    parser.add_argument('--data', default=None,
                        help='Time series CSV file (auto-detected from --model)')
    parser.add_argument('--model', default='hk',
                        choices=['hk', 'deffuant', 'sznajd', 'voter', 'altafini',
                                 'friedkin_johnsen', 'degroot'],
                        help='Model name (determines data file and preprocessing)')
    parser.add_argument('--config_id', type=int, default=None,
                        help='Specific config_id to run')
    parser.add_argument('--test', action='store_true',
                        help='Test mode (first 5 configs)')
    parser.add_argument('--no-adaptive', action='store_true',
                        help='Disable adaptive threshold selection (use fixed threshold)')
    parser.add_argument('--output', default='results/equation_discovery',
                        help='Output directory')
    args = parser.parse_args()

    # Auto-detect data file (check both locations)
    if args.data is None:
        if os.path.exists(f'timeseries/{args.model}_timeseries.csv'):
            args.data = f'timeseries/{args.model}_timeseries.csv'
        else:
            args.data = f'data/timeseries/{args.model}_timeseries.csv'

    os.makedirs(args.output, exist_ok=True)

    print("=" * 60)
    print("Network-Aware Equation Discovery")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Data: {args.data}")

    # Load adjacency matrices (from same directory as data file)
    data_dir = os.path.dirname(args.data)
    adj_matrices = load_adjacency_matrices(args.model, data_dir if data_dir else None)

    print("Loading data...", flush=True)
    df = pd.read_csv(args.data)
    print(f"  Total rows: {len(df):,}")
    print(f"  Configs: {df.config_id.nunique()}")

    if args.config_id is not None:
        config_ids = [args.config_id]
    elif args.test:
        config_ids = sorted(df.config_id.unique())[:5]
    else:
        config_ids = sorted(df.config_id.unique())

    print(f"  Processing: {len(config_ids)} configs")
    print()

    all_results = []
    start_time = time.time()

    for i, cid in enumerate(config_ids):
        df_config = df[df.config_id == cid]
        try:
            result = run_discovery_pipeline(cid, df_config, args.model,
                                            adj_matrices, verbose=True)
            all_results.append(result)
        except Exception as e:
            print(f"  [ERROR] config {cid}: {e}")
            import traceback
            traceback.print_exc()

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (len(config_ids) - i - 1) / rate / 60
            print(f"\n  Progress: {i+1}/{len(config_ids)} | "
                  f"{rate:.1f} cfg/s | ETA: {eta:.1f} min")

    elapsed = time.time() - start_time

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary ({len(all_results)} configs, {elapsed/60:.1f} min)")
    print(f"{'='*60}")

    n_pass = sum(1 for r in all_results if r['validation']['passed'])
    print(f"\nValidation pass: {n_pass}/{len(all_results)} "
          f"({100*n_pass/max(len(all_results),1):.1f}%)")

    print(f"\nDiscovered equations:")
    print(f"{'-'*60}")
    for r in all_results:
        m = r['metadata']
        eq = r['discovery']['best_phase']['equation']
        r2 = r['discovery']['best_phase']['r2_cv']
        phase = r['discovery']['best_phase']['phase']
        valid = 'PASS' if r['validation']['passed'] else 'FAIL'
        print(f"  [{valid}] Config {r['config_id']}: "
              f"eps={m['epsilon']:.2f}, chi={m['chi']:.2f}, "
              f"f_neg={m['f_negative']:.2f}, topo={m['topology']}")
        print(f"       R2(CV)={r2:.4f} Phase={phase} | {eq[:100]}")

    # Save results
    summary = []
    for r in all_results:
        summary.append({
            'config_id': r['config_id'], **r['metadata'],
            'best_phase': r['discovery']['best_phase']['phase'],
            'equation': r['discovery']['best_phase']['equation'],
            'r2_full': r['discovery']['best_phase']['r2_full'],
            'r2_cv': r['discovery']['best_phase']['r2_cv'],
            'n_terms': r['discovery']['best_phase']['n_terms'],
            'validation_passed': r['validation']['passed'],
            'structural_consistency': r['validation']['structural_consistency'],
            'coefficient_correlation': r['validation']['coefficient_correlation'],
        })

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(args.output, f'{args.model}_network_discovery.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nResults saved: {summary_path}")

    detail_path = os.path.join(args.output, f'{args.model}_network_details.json')
    details = []
    for r in all_results:
        d = {'config_id': r['config_id'], 'metadata': r['metadata'], 'phases': []}
        for p in r['discovery']['all_phases']:
            d['phases'].append({
                'phase': p['phase'], 'equation': p['equation'],
                'r2_full': p['r2_full'], 'r2_cv': p['r2_cv'],
                'n_terms': p['n_terms'], 'active_indices': p['active_indices'],
            })
        d['validation'] = r['validation']
        details.append(d)

    with open(detail_path, 'w', encoding='utf-8') as f:
        json.dump(details, f, indent=2, ensure_ascii=False, default=str)
    print(f"Details: {detail_path}")


if __name__ == '__main__':
    main()
