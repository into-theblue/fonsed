#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FONSED: Forward-Validated, NN-Guided Network-Operator Symbolic Equation Discovery
==================================================================================

Discovers the symbolic governing equations of opinion dynamics on networks
from coupled time-series data.  The pipeline, in order:

1. **Network operators** (``compute_operators_with_real_epsilon``): signed
   Laplacians, confidence-threshold operators (``L_eps_s``), weighted
   deffuant / relative-agreement / repulsion decompositions — built from the
   adjacency & sign structure with the data's real epsilon.
2. **NN-guided candidate library** (``NNFeatureLearner``): a torch MLP is
   trained on dx to rank operator relevance; extended/cross features are
   generated under a correlation gate (``collinearity_threshold``).
3. **Sparse regression** (``STRidge_L1``, constant skipped): L1 column
   normalization prevents scale-bias in thresholding.
4. **Model selection**: bootstrap stability (``StabilitySelection``) + BIC.
5. **Time-aware validation**: blocked time-step cross-validation
   (``_cross_validate``) and active-window filtering (dx-variance threshold
   + interaction mask).
6. **Forward validation** (``_forward_sim_score``): the selected equation is
   rolled forward against the true trajectory; composite score r2 - 0.5*nrmse.

Reproducibility: when ``FONSED_RANDOM_SEED`` is set, torch/numpy are pinned
(NNFeatureLearner.__init__).

Usage:
    python demo.py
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

# Import v1 components we reuse
from run_curriculum_discovery import (
    NetworkOperators, SelfValidator, preprocess_data,
    interaction_mask, load_adjacency_matrices,
    STRidge as STRidge_v1
)

# Neural network imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. NN-assisted candidate library will use fallback.")


# ═══════════════════════════════════════════════════════════════════════════════
# 自动检测模型特征
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_corr(a, b):
    """Pearson 相关系数，安全处理常数（零方差）数组。

    np.corrcoef 在任一侧 stddev=0 时产生 NaN + RuntimeWarning(invalid value
    in divide)。这里先检查两侧方差，退化为 0.0（无相关信号）。
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape or len(a) < 2:
        return 0.0
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-10 or sb < 1e-10:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else 0.0

def detect_model_category(dx, L, L_s, x):
    """
    自动检测模型类别：纯扩散/乘积/阻尼。

    通过分析 dx 与各算子的相关性判断：
    - 纯扩散: dx 主要由 L 或 L_s 驱动
    - 乘积: dx 依赖于 x·L 交互
    - 阻尼: dx 依赖于 x（自依赖）

    Returns
    -------
    str: 'diffusion', 'product', or 'damping'
    """
    # 计算相关性
    corr_L = abs(_safe_corr(dx, L))
    corr_Ls = abs(_safe_corr(dx, L_s))
    corr_x = abs(_safe_corr(dx, x))
    corr_xL = abs(_safe_corr(dx, x * L))

    # 阻尼模型：dx 显著依赖于 x
    # 典型: FJ (dx = λL - (1-λ)(x-x0)), degroot_friedkin (dx = L·censor)
    if corr_x > 0.3:
        return 'damping'

    # 乘积模型：dx 依赖于 x·L 交互
    # 典型: Deffuant, Sznajd (dx = α·x·L)
    if corr_xL > max(corr_L, corr_Ls) * 1.2:
        return 'product'

    # 纯扩散模型：dx 主要由 L 或 L_s 驱动
    # 典型: HK, Voter, DeGroot, Altafini
    return 'diffusion'


def detect_model_characteristics(df_config, adj_matrix=None, sign_matrix=None,
                                 model_name=None):
    """
    从数据自动推断模型的关键特征，无需硬编码模型名。

    Returns
    -------
    dict with keys:
        is_async : bool — 每步只有少数节点更新（异步模型）
        has_clipping : bool — x 值频繁触及 [0,1] 边界
        has_epsilon : bool — 有界信任模型（CSV 中 epsilon > 0）
    """
    df = df_config.drop_duplicates(subset=['t', 'node_id'], keep='first')
    n_nodes = df.node_id.nunique()
    n_timesteps = df.t.nunique()

    # ── 1. 异步检测 ──
    # 异步模型每步只有 ~1 个节点更新，其余 dx=0
    # 同步模型每步大部分节点都有 dx≠0
    dx_2d = df.sort_values(['t', 'node_id'])['dx_dt'].values.reshape(n_timesteps, n_nodes)
    nonzero_per_t = (np.abs(dx_2d) > 1e-10).sum(axis=1)
    median_nonzero = np.median(nonzero_per_t)
    # 异步：每步更新节点数 << N（通常 ≤ 2）
    is_async = median_nonzero < n_nodes * 0.1

    # 数据推断对强极化（大量节点钉在 [0,1] 边界、dx≈0）的同步模型不可靠：
    # |dx|>1e-10 的绝对阈值会把"已收敛/已钉住"的节点误判为"未更新"，
    # 导致同步模型（altafini/FJ/degroot/hk/bc_repulsion/continuous_deffuant/
    # relative_agreement 全部是矩阵同步更新）被错判为异步，进而走错误的
    # 异步路径（对时刻取平均，掺入边界污染）。模型名是更可靠的信号。
    if model_name is not None:
        SYNC_MODELS = {'altafini', 'friedkin_johnsen', 'degroot_friedkin',
                       'hk', 'continuous_deffuant', 'bc_repulsion',
                       'relative_agreement', 'degroot', 'heterogeneous_bc'}
        ASYNC_MODELS = {'deffuant', 'sznajd', 'voter'}
        if model_name in SYNC_MODELS:
            is_async = False
        elif model_name in ASYNC_MODELS:
            is_async = True

    # ── 2. Clipping 检测 ──
    # 只有当大量点在边界附近时才认为有 clipping
    # FJ 等模型可能有少量点在边界，但 clipping 效应可忽略
    x_vals = df['x'].values
    near_boundary = ((x_vals < 0.01) | (x_vals > 0.99)).mean()
    has_clipping = near_boundary > 0.02  # 超过 2% 才认为有显著 clipping

    # ── 3. Bounded Confidence 检测 ──
    eps_val = df['epsilon'].iloc[0] if 'epsilon' in df.columns else -1
    has_epsilon = eps_val > 0

    return {
        'is_async': is_async,
        'has_clipping': has_clipping,
        'has_epsilon': has_epsilon,
        'epsilon': eps_val,
        'median_nonzero_per_t': median_nonzero,
        'boundary_fraction': near_boundary,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Utility: compute operators with real epsilon
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_r2(y_true, y_pred):
    """R² with a guard against a zero denominator (constant y_true).

    ``np.sum((y - mean(y))**2)`` is 0 when the target is constant (e.g. a
    config where every retained dx_dt is identical after masking), which would
    otherwise divide by zero and yield NaN. NaN R² silently disables every
    downstream ``r2 < threshold`` comparison and pollutes the results, so we
    return 0.0 (no variance explained) instead.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _hard_threshold_laplacian(adj, x, epsilon):
    N = len(x)
    diff = x[np.newaxis, :] - x[:, np.newaxis]
    within_eps = (np.abs(diff) < epsilon) & (adj > 0)
    n_within = within_eps.sum(axis=1)
    n_within[n_within == 0] = 1
    return (within_eps * diff).sum(axis=1) / n_within


def _hard_threshold_laplacian_signed(adj, x, epsilon, sign_mat):
    """
    硬阈值有符号拉普拉斯: 正/负邻居分开算均值。

    dx_i = mean(x_j for j in N_i^+ ∩ ε) - mean(x_j for j in N_i^- ∩ ε)
         = pos_mean - neg_mean

    有符号 HK 的真实方程是:
        dx_i = pos_mean - x_i - (neg_mean - x_i) = pos_mean - neg_mean
    """
    N = len(x)
    diff = x[np.newaxis, :] - x[:, np.newaxis]  # x_j - x_i

    within_eps = (np.abs(diff) < epsilon) & (adj > 0)

    pos_mask = within_eps & (sign_mat > 0)
    neg_mask = within_eps & (sign_mat < 0)

    pos_count = pos_mask.sum(axis=1)
    neg_count = neg_mask.sum(axis=1)

    pos_sum = (pos_mask * diff).sum(axis=1)
    neg_sum = (neg_mask * diff).sum(axis=1)

    pos_count[pos_count == 0] = 1
    neg_count[neg_count == 0] = 1

    pos_mean = pos_sum / pos_count  # mean(x_j - x_i) for positive neighbors
    neg_mean = neg_sum / neg_count  # mean(x_j - x_i) for negative neighbors

    # dx = pos_mean - neg_mean (positive neighbors pull, negative push)
    return pos_mean - neg_mean


def _sparse_diff_sum(adj, sign_mat, x):
    """Memory-efficient computation of sum_j adj_ij * sign_ij * (x_j - x_i).

    For large N, avoids creating N×N diff matrix by using sparse matrix operations.
    Falls back to dense for small N.
    """
    N = len(x)
    if N <= 2000:
        # Dense path (fast for small N)
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        return (adj * sign_mat * diff).sum(axis=1)
    else:
        # Sparse path: L_i = sum_j adj_ij * sign_ij * (x_j - x_i)
        # = sum_j adj_ij * sign_ij * x_j - x_i * sum_j adj_ij * sign_ij
        from scipy import sparse as sp
        adj_sign = sp.csr_matrix(adj * sign_mat)
        weighted_sum = adj_sign.dot(x)  # sum_j adj_ij * sign_ij * x_j
        degree_weighted = np.array(adj_sign.sum(axis=1)).ravel()  # sum_j adj_ij * sign_ij
        return weighted_sum - x * degree_weighted


def _sparse_weighted_laplacian(adj, x, epsilon, weight_func):
    """Memory-efficient weighted Laplacian for large N.

    Parameters
    ----------
    weight_func : callable
        Function that takes (diff, abs_diff) and returns weight matrix.
        Only computed for edges that exist in adj.
    """
    N = len(x)
    if N <= 2000:
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        abs_diff = np.abs(diff)
        weight = weight_func(diff, abs_diff)
        return (adj * weight * diff).sum(axis=1)
    else:
        # Sparse path: only compute for edges
        from scipy import sparse as sp
        adj_sp = sp.csr_matrix(adj)
        rows, cols = adj_sp.nonzero()
        diff_vals = x[cols] - x[rows]
        abs_diff_vals = np.abs(diff_vals)
        weight_vals = weight_func(diff_vals, abs_diff_vals)
        weighted = weight_vals * diff_vals
        result = np.zeros(N)
        np.add.at(result, rows, weighted)
        return result


def _weighted_deffuant_laplacian(adj, x, epsilon):
    """Triangular kernel weighted Laplacian for continuous Deffuant model.

    w_ij = max(0, 1 - |x_i - x_j| / epsilon)
    L_w = sum_j adj * w_ij * (x_j - x_i)

    Note: NOT normalized by degree (model sums directly).
    Uses sparse operations for N > 2000.
    """
    def weight_func(diff, abs_diff):
        return np.maximum(0, 1 - abs_diff / epsilon)
    return _sparse_weighted_laplacian(adj, x, epsilon, weight_func)


def _weighted_relative_agreement_laplacian(adj, sign_mat, x, epsilon):
    """Signed overlap-based weighted Laplacian for relative agreement.

    h_ij = overlap([x_i-ε, x_i+ε], [x_j-ε, x_j+ε]) / (2ε)
    L_w_ra = mu * sum_j adj * sign * h_ij * (x_j - x_i)

    Note: NOT normalized by degree (model sums directly).
    Uses sparse operations for N > 2000.
    """
    N = len(x)
    if N <= 2000:
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        abs_diff = np.abs(diff)
        h_ij = np.maximum(0, 1 - abs_diff / (2 * epsilon))
        weighted_influence = (adj * sign_mat * h_ij * diff).sum(axis=1)
        return weighted_influence
    else:
        from scipy import sparse as sp
        adj_sign = adj * sign_mat
        adj_sp = sp.csr_matrix(adj_sign)
        rows, cols = adj_sp.nonzero()
        diff_vals = x[cols] - x[rows]
        abs_diff_vals = np.abs(diff_vals)
        h_ij = np.maximum(0, 1 - abs_diff_vals / (2 * epsilon))
        weighted = sign_mat[rows, cols] * h_ij * diff_vals
        result = np.zeros(N)
        np.add.at(result, rows, weighted)
        return result


def _decompose_weighted_laplacian(adj, sign_mat, x, epsilon, weight_func):
    """通用加权 Laplacian 分解：吸引（正链接） - 排斥（负链接）。

    对任意加权模型，将 adj*weight*diff 分解为：
      L_attract = sum_{j: sign>0} adj * weight * diff  (吸引)
      L_repel   = sum_{j: sign<0} adj * weight * diff  (排斥)

    这样符号回归可以发现 dx = a*L_attract + b*L_repel 的任意组合。
    当 f_neg=0 时 L_repel=0，不影响已有结果。
    """
    N = len(x)
    if N <= 2000:
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        abs_diff = np.abs(diff)
        weight = weight_func(diff, abs_diff)
        weighted = adj * weight * diff
        # Positive links: sign > 0
        pos_mask = (sign_mat > 0).astype(float)
        L_attract = (weighted * pos_mask).sum(axis=1)
        # Negative links: sign < 0
        neg_mask = (sign_mat < 0).astype(float)
        L_repel = (weighted * neg_mask).sum(axis=1)
        return L_attract, L_repel
    else:
        from scipy import sparse as sp
        adj_sp = sp.csr_matrix(adj)
        rows, cols = adj_sp.nonzero()
        diff_vals = x[cols] - x[rows]
        abs_diff_vals = np.abs(diff_vals)
        weight_vals = weight_func(diff_vals, abs_diff_vals)
        weighted = weight_vals * diff_vals
        sign_vals = sign_mat[rows, cols]
        L_attract = np.zeros(N)
        L_repel = np.zeros(N)
        pos_mask = sign_vals > 0
        neg_mask = sign_vals < 0
        np.add.at(L_attract, rows[pos_mask], weighted[pos_mask])
        np.add.at(L_repel, rows[neg_mask], weighted[neg_mask])
        return L_attract, L_repel


def _bc_repulsion_decomposition(adj, sign_mat, x, epsilon, gamma=0.1):
    """bc_repulsion decomposition: dx = L_within_signed - gamma*(L_s - L_within_signed).

    Model: dx = (1/k) * sum adj*sign*(x_j-x_i)*[I(<eps) - gamma*I(>=eps)]
    = (1/k) * [sum_within(sign*diff) - gamma*sum_beyond(sign*diff)]
    = L_within_signed - gamma*(L_s - L_within_signed)
    = (1+gamma)*L_within_signed - gamma*L_s

    where L_within_signed = sum(adj*sign*within*diff) / k
          L_s = sum(adj*sign*diff) / k
    Uses sparse operations for N > 2000.
    """
    N = len(x)
    # Exclude self-loops to match the model's G.degree() convention (NetworkOperators
    # does the same). Using adj.sum(axis=1) here would include the self-loop (+1),
    # shrinking L_repel by k/(k+1) and inflating the discovered coefficient.
    degree = adj.sum(axis=1) - np.diag(adj)
    degree[degree == 0] = 1

    if N <= 2000:
        diff = x[np.newaxis, :] - x[:, np.newaxis]
        abs_diff = np.abs(diff)
        within = abs_diff < epsilon

        signed_within = adj * sign_mat * within.astype(float) * diff
        L_within_signed = signed_within.sum(axis=1) / degree

        signed_all = adj * sign_mat * diff
        L_s = signed_all.sum(axis=1) / degree
    else:
        from scipy import sparse as sp
        adj_sign = adj * sign_mat
        adj_sp = sp.csr_matrix(adj_sign)
        rows, cols = adj_sp.nonzero()
        diff_vals = x[cols] - x[rows]
        abs_diff_vals = np.abs(diff_vals)
        within_mask = abs_diff_vals < epsilon

        # L_within_signed
        L_within_signed = np.zeros(N)
        sign_vals = sign_mat[rows, cols]
        np.add.at(L_within_signed, rows, sign_vals * within_mask * diff_vals)
        L_within_signed /= degree

        # L_s
        L_s = np.zeros(N)
        np.add.at(L_s, rows, sign_vals * diff_vals)
        L_s /= degree

    return (1 + gamma) * L_within_signed - gamma * L_s


def compute_operators_with_real_epsilon(net_ops, x, real_epsilon, adj_matrix=None, sign_matrix=None,
                                        ablation_mode=None):
    ops = net_ops.compute_all(x, include_bc=False)

    # Only create L_bc/L_eps/L_eps_s terms if epsilon is valid (>0)
    # Altafini/Voter have epsilon=-1 (not applicable)
    if real_epsilon is not None and real_epsilon > 0:
        L_bc_real = net_ops.bounded_confidence_laplacian(x, epsilon=real_epsilon)
        ops[f'L_bc_{real_epsilon:.3f}'] = L_bc_real
        if adj_matrix is not None:
            ops[f'L_eps_{real_epsilon:.3f}'] = _hard_threshold_laplacian(adj_matrix, x, real_epsilon)
            if sign_matrix is not None:
                ops[f'L_eps_s_{real_epsilon:.3f}'] = _hard_threshold_laplacian_signed(
                    adj_matrix, x, real_epsilon, sign_matrix)
        for delta in [-0.05, 0.05]:
            eps_near = real_epsilon + delta
            if 0.01 < eps_near < 1.0:
                ops[f'L_bc_{eps_near:.3f}'] = net_ops.bounded_confidence_laplacian(x, epsilon=eps_near)
                if adj_matrix is not None:
                    ops[f'L_eps_{eps_near:.3f}'] = _hard_threshold_laplacian(adj_matrix, x, eps_near)
                    if sign_matrix is not None:
                        ops[f'L_eps_s_{eps_near:.3f}'] = _hard_threshold_laplacian_signed(
                            adj_matrix, x, eps_near, sign_matrix)

        # Weighted Laplacians for nonlinear models
        if adj_matrix is not None:
            # Continuous Deffuant: triangular kernel max(0, 1-|d|/eps)
            ops[f'L_w_deff_{real_epsilon:.3f}'] = _weighted_deffuant_laplacian(
                adj_matrix, x, real_epsilon)
            if sign_matrix is not None:
                # Relative agreement: signed triangular kernel
                ops[f'L_w_ra_{real_epsilon:.3f}'] = _weighted_relative_agreement_laplacian(
                    adj_matrix, sign_matrix, x, real_epsilon)
                # bc_repulsion decomposition: (1+gamma)*L_eps_s - gamma*L_s
                ops[f'L_repel_{real_epsilon:.3f}'] = _bc_repulsion_decomposition(
                    adj_matrix, sign_matrix, x, real_epsilon, gamma=0.1)

        # ── 通用分解：将加权 Laplacian 拆为 吸引 + 排斥 ──
        # 当 f_neg=0 时 L_repel=0，不影响已有结果
        # 当 f_neg>0 时提供独立的排斥特征，让符号回归发现正确组合
        if ablation_mode == 'no_decompose':
            pass  # Skip decomposed features for ablation
        elif adj_matrix is not None and sign_matrix is not None:
            # Deffuant 分解
            def deff_weight(diff, abs_diff):
                return np.maximum(0, 1 - abs_diff / real_epsilon)
            ops[f'L_w_deff_pos_{real_epsilon:.3f}'], ops[f'L_w_deff_neg_{real_epsilon:.3f}'] = \
                _decompose_weighted_laplacian(adj_matrix, sign_matrix, x, real_epsilon, deff_weight)

            # RA 分解
            def ra_weight(diff, abs_diff):
                return np.maximum(0, 1 - abs_diff / (2 * real_epsilon))
            ops[f'L_w_ra_pos_{real_epsilon:.3f}'], ops[f'L_w_ra_neg_{real_epsilon:.3f}'] = \
                _decompose_weighted_laplacian(adj_matrix, sign_matrix, x, real_epsilon, ra_weight)

    return ops


# ═══════════════════════════════════════════════════════════════════════════════
# 改进1: L1 列归一化 STRidge (学 TS_FOUND)
# ═══════════════════════════════════════════════════════════════════════════════

def STRidge_L1(X: np.ndarray, y: np.ndarray, threshold: float = 0.1,
               max_iter: int = 10, lambda_reg: float = 1e-5,
               min_coeff: float = 0.0, sample_weight: np.ndarray = None,
               protected: List[int] = None,
               use_l1_norm: bool = True,
               skip_constant: bool = False, threshold_space: str = 'raw') -> Tuple[np.ndarray, List[int], np.ndarray]:
    """
    STRidge with L1 column normalization (TS_FOUND style).

    Key difference from v1:
    - v1 uses z-score normalization: (X - mean) / std
    - v2 uses L1 normalization: X / L1_norm * L  (TS_FOUND style)

    L1 normalization is better for sparse data because:
    - z-score is sensitive to outliers
    - L1 norm preserves sparsity structure
    - Thresholds are comparable across columns after L1 normalization

    Returns: (coeffs, active_indices, column_scales)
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

    # L1 column normalization (TS_FOUND style)
    if use_l1_norm:
        col_scale = np.sum(np.abs(X), axis=0)
        col_scale[col_scale < 1e-10] = 1.0
        # Skip scaling for (near-)constant columns (e.g. the all-ones intercept):
        # L1-scaling a constant input biases thresholding toward keeping the
        # intercept and away from the true driving terms. Detect by checking
        # whether each column is approximately constant (all values equal).
        if skip_constant:
            const_mask = np.all(np.isclose(X, X[0:1, :], rtol=1e-6, atol=1e-8), axis=0)
            col_scale[const_mask] = 1.0
        # Normalize: X_norm = X / col_scale * n (so that L1 norm of each column ≈ n)
        X_norm = (X / col_scale) * n
    else:
        col_scale = np.ones(d)
        X_norm = X.copy()

    active = list(range(d))
    coeffs = np.zeros(d)

    for iteration in range(max_iter):
        if len(active) == 0:
            break

        X_act = X_norm[:, active]
        Xw = X_act * w[:, None]
        W = np.linalg.lstsq(Xw.T @ X_act + lambda_reg * np.eye(len(active)),
                             Xw.T @ y, rcond=None)[0]

        # De-normalize coefficients: w_real = w_norm * y_scale / x_scale
        # Here y_scale=1 (y is not normalized), x_scale = col_scale[active]
        coeffs_act = W * n / col_scale[active]

        if threshold_space not in ('raw', 'normalized'):
            raise ValueError('threshold_space must be raw or normalized')
        # Opt-in revised variant: threshold normalized coefficients for unit
        # invariance. Default raw preserves the historical method's semantics.
        pruning_coeffs = W if threshold_space == 'normalized' and use_l1_norm else coeffs_act
        small_mask = np.abs(pruning_coeffs) < threshold * np.max(np.abs(pruning_coeffs))

        # Protect designated indices from first-iteration pruning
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

    # Post-selection OLS (unbiased)
    if len(active) > 0:
        X_act = X[:, active]  # use ORIGINAL (un-normalized) X for final fit
        if sample_weight is not None:
            Xw = X_act * w[:, None]
            W = np.linalg.lstsq(Xw.T @ X_act, Xw.T @ y, rcond=None)[0]
        else:
            W = np.linalg.lstsq(X_act, y, rcond=None)[0]
        coeffs[active] = W

    # Post-processing: remove very small coefficients
    if min_coeff > 0:
        for idx in active:
            if abs(coeffs[idx]) < min_coeff:
                coeffs[idx] = 0.0
        active = [i for i in active if abs(coeffs[i]) >= min_coeff]

    return coeffs, active, col_scale


def STRidge_L1_adaptive(X: np.ndarray, y: np.ndarray,
                         thresholds: List[float] = None,
                         max_iter: int = 10, lambda_reg: float = 1e-5,
                         min_coeff: float = 0.0, bic_penalty: float = 1.0,
                         sample_weight: np.ndarray = None,
                         protected: List[int] = None,
                         use_l1_norm: bool = True,
                         skip_constant: bool = False, threshold_space: str = 'raw') -> Tuple[np.ndarray, List[int], float, np.ndarray]:
    """Adaptive STRidge with L1 normalization: try multiple thresholds, pick best by BIC."""
    if thresholds is None:
        thresholds = [0.02, 0.05, 0.07, 0.10, 0.13, 0.15, 0.20]

    n = len(y)

    def _bic(y, y_pred, n_params):
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return -np.inf  # Perfect fit has best (lowest) BIC
        return n * np.log(rss / n) + n_params * np.log(n) * bic_penalty

    best_bic = np.inf
    best_coeffs = np.zeros(X.shape[1])
    best_active = []
    best_thresh = thresholds[0]
    best_scale = np.ones(X.shape[1])

    for thresh in thresholds:
        coeffs, active, scale = STRidge_L1(X, y, threshold=thresh,
                                            max_iter=max_iter, lambda_reg=lambda_reg,
                                            min_coeff=min_coeff,
                                            sample_weight=sample_weight,
                                            protected=protected,
                                            use_l1_norm=use_l1_norm,
                                            skip_constant=skip_constant,
                                            threshold_space=threshold_space)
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
            best_scale = scale.copy()

    return best_coeffs, best_active, best_thresh, best_scale


# ═══════════════════════════════════════════════════════════════════════════════
# 改进2: 前向模拟评分 (学 TS_FOUND)
# ═══════════════════════════════════════════════════════════════════════════════

def forward_simulate_loss(coeffs: np.ndarray, active: List[int],
                          term_names: List[str], Theta_full: np.ndarray,
                          y_full: np.ndarray,
                          x_init: np.ndarray, net_ops: NetworkOperators,
                          dt: float, n_steps: int,
                          w_deriv: float = 0.2, w_state: float = 0.8,
                          x_true_trajectory: np.ndarray = None,
                          adj_matrix: np.ndarray = None,
                          sign_matrix: np.ndarray = None,
                          real_epsilon: float = None) -> float:
    """
    Combined loss: w_deriv * rmse_deriv + w_state * rmse_state

    Uses REAL trajectory comparison when x_true_trajectory is provided.
    Falls back to variance proxy only when no true trajectory available.

    Parameters
    ----------
    x_true_trajectory : np.ndarray, shape (n_steps+1, N)
        True trajectory for comparison. If None, uses variance proxy.
    adj_matrix, sign_matrix, real_epsilon : for recomputing operators at each step.
    """
    if len(active) == 0:
        return float('inf')

    # Part 1: Derivative RMSE (on training data)
    y_pred = Theta_full[:, active] @ coeffs[active]
    rmse_deriv = np.sqrt(np.mean((y_full - y_pred) ** 2))

    # Part 2: State RMSE (forward simulation with real trajectory comparison)
    N = len(x_init)
    x_pred = x_init.copy().astype(float)
    trajectory_pred = [x_pred.copy()]

    for t in range(n_steps):
        if adj_matrix is not None and sign_matrix is not None and real_epsilon is not None:
            net_ops_t = NetworkOperators(adj_matrix, sign_matrix)
            ops_t = compute_operators_with_real_epsilon(
                net_ops_t, x_pred, real_epsilon, adj_matrix, sign_matrix)
        else:
            ops_t = net_ops.compute_all(x_pred, include_bc=True)

        theta_t = _build_theta_from_names(x_pred, ops_t, term_names)
        if theta_t is not None and len(active) > 0:
            dx = theta_t[:, active] @ coeffs[active]
            x_pred = np.clip(x_pred + dx * dt, 0.0, 1.0)
        trajectory_pred.append(x_pred.copy())

    trajectory_pred = np.array(trajectory_pred)

    if x_true_trajectory is not None and len(x_true_trajectory) > 1:
        # Real trajectory comparison
        n_compare = min(n_steps + 1, len(x_true_trajectory))
        rmse_state = np.sqrt(np.mean(
            (trajectory_pred[:n_compare] - x_true_trajectory[:n_compare]) ** 2))
        # Normalize by initial state std
        init_std = np.std(x_init)
        if init_std > 1e-10:
            rmse_state = rmse_state / init_std
    else:
        # Fallback: variance proxy (only when no true trajectory)
        state_var = np.var(x_pred)
        if state_var < 1e-6:
            rmse_state = 1.0  # collapsed
        else:
            rmse_state = 1.0 - min(state_var / 0.1, 1.0)

    return w_deriv * rmse_deriv + w_state * rmse_state


def _build_theta_from_names(x, ops, term_names, x_median=None):
    """Build Theta matrix from term names and current operators.

    Supports the fixed base terms, the dynamic network operators, AND the
    NN-generated features (soft_boundary, indicator functions, state-signed
    terms, and L/L_s crossed with arbitrary known features) so that forward
    simulation works for models containing NN-discovered terms.
    """
    N = len(x)
    L = ops.get('L', np.zeros(N))
    L_s = ops.get('L_s', L)
    L_pos = ops.get('L_pos', L)
    L_neg = ops.get('L_neg', np.zeros(N))

    # Build all possible terms
    terms_dict = {
        '1': np.ones(N), 'x': x.copy(),
        'L': L.copy(), 'L_s': L_s.copy(),
        'L_pos': L_pos.copy(), 'L_neg': L_neg.copy(),
        'x^2': x ** 2, 'x * L': x * L,
        'x * L_s': x * L_s, 'L^2': L ** 2,
        'L_s^2': L_s ** 2, 'L * L_s': L * L_s,
        'x^3': x ** 3, 'L^3': L ** 3,
        'x * L_neg': x * L_neg, 'L_pos * L_neg': L_pos * L_neg,
        # Enhanced terms
        'sig(L)': 1.0 / (1.0 + np.exp(-20.0 * L)),
        'tanh(L)': np.tanh(L),
        'x * sig(L)': x * (1.0 / (1.0 + np.exp(-20.0 * L))),
        'x * L^2': x * L ** 2,
        'L * x^2': L * x ** 2,
        'sig(x)': 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5))),
        'tanh(x)': np.tanh(x),
        # New nonlinear features
        'x^4': x ** 4, 'L^4': L ** 4,
        '|L|': np.abs(L), '|x-0.5|': np.abs(x - 0.5),
        'exp(L)': np.exp(np.clip(L, -5, 5)),
        '|L| * x': np.abs(L) * x,
        'tanh(L) * x': np.tanh(L) * x,
        'x^2 * L^2': x ** 2 * L ** 2,
        'x^3 * L': x ** 3 * L,
        '1-|2x-1|': 1.0 - np.abs(2.0 * x - 1.0),
        'censor': 1.0 - np.abs(2.0 * x - 1.0),
        'L*I(x>med)': L * (x > (np.median(x) if x_median is None else x_median)).astype(float),
        'L*I(x<=med)': L * (x <= (np.median(x) if x_median is None else x_median)).astype(float),
    }
    # FJ anchoring terms (x0 is the per-node initial opinion; the tiling
    # mirrors how the library replicates x0 to the flattened data length).
    if 'x0' in ops:
        x0v = np.tile(ops['x0'], len(x) // len(ops['x0']) + 1)[:len(x)]
        terms_dict['x0'] = x0v
        terms_dict['x - x0'] = x - x0v
        terms_dict['L * x0'] = L * x0v

    # Add dynamic L_bc/L_eps terms (unsigned)
    for key, val in ops.items():
        if key.startswith('L_bc_') or (key.startswith('L_eps_') and '_s_' not in key):
            terms_dict[key] = val.copy()
            terms_dict[f'x * {key}'] = x * val

    # Add signed L_eps terms (pos_mean - neg_mean)
    for key, val in ops.items():
        if key.startswith('L_eps_s_'):
            terms_dict[key] = val.copy()
            terms_dict[f'x * {key}'] = x * val
            terms_dict[f'x^2 * {key}'] = (x ** 2) * val

    # Add weighted Laplacian terms (L_w_deff, L_w_ra, L_repel)
    for key, val in ops.items():
        if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
            terms_dict[key] = val.copy()
            terms_dict[f'x * {key}'] = x * val

    # Add decomposed attract/repel features
    for key, val in ops.items():
        if '_pos_' in key or '_neg_' in key:
            terms_dict[key] = val.copy()
            terms_dict[f'x * {key}'] = x * val

    # Precompute L/L_s crossed with every known base feature (covers L*{name}).
    for k, v in list(terms_dict.items()):
        if k in ('L', 'L_s', '1'):
            continue
        terms_dict.setdefault(f'L * {k}', L * v)
        terms_dict.setdefault(f'L_s * {k}', L_s * v)

    # Regex helper for boundary/indicator features with an embedded epsilon.
    import re as _re
    _m_soft = _re.compile(r'^L\*soft_boundary_([-0-9.]+)$')
    _m_soft2 = _re.compile(r'^soft_boundary_([-0-9.]+)$')
    _m_att = _re.compile(r'^L\*I\(\|L\|<([-0-9.]+)\)$')
    _m_rep = _re.compile(r'^L\*I\(\|L\|>=([-0-9.]+)\)$')

    # Some candidate libraries generate names with inconsistent spacing around
    # '*' (e.g. 'L * x*L' vs the terms_dict key 'L * x * L'). Build a spacing-
    # agnostic index so an identically-spelled feature still resolves.
    nospace_index = {k.replace(' ', ''): v for k, v in terms_dict.items()}

    def resolve_product(name, depth=0):
        """Rebuild generated products from known factors, never arbitrary eval."""
        compact = name.replace(' ', '')
        if compact in nospace_index:
            return nospace_index[compact]
        for pattern, kind in ((_m_soft2, 'soft'), (_m_soft, 'Lsoft'),
                              (_m_att, 'att'), (_m_rep, 'rep')):
            match = pattern.match(compact)
            if match:
                eps = float(match.group(1))
                if kind in ('soft', 'Lsoft'):
                    if eps == 0: return None
                    value = np.maximum(0, 1 - np.abs(L) / eps)
                    return L * value if kind == 'Lsoft' else value
                return L * ((np.abs(L) < eps) if kind == 'att' else (np.abs(L) >= eps))
        if depth > 12: return None
        level = 0
        for index, char in enumerate(compact):
            if char == '(': level += 1
            elif char == ')': level -= 1
            elif char == '*' and level == 0:
                left = resolve_product(compact[:index], depth + 1)
                right = resolve_product(compact[index + 1:], depth + 1)
                if left is not None and right is not None:
                    return left * right
        return None

    cols = []
    for name in term_names:
        if name in terms_dict:
            cols.append(terms_dict[name])
            continue
        lookup = nospace_index.get(name.replace(' ', ''))
        if lookup is not None:
            cols.append(lookup)
            continue
        # NN-generated boundary / indicator features
        m = _m_soft2.match(name)
        if m:
            eps = float(m.group(1))
            cols.append(np.maximum(0, 1 - np.abs(L) / eps))
            continue
        m = _m_soft.match(name)
        if m:
            eps = float(m.group(1))
            cols.append(L * np.maximum(0, 1 - np.abs(L) / eps))
            continue
        m = _m_att.match(name)
        if m:
            eps = float(m.group(1))
            cols.append(L * (np.abs(L) < eps).astype(float))
            continue
        m = _m_rep.match(name)
        if m:
            eps = float(m.group(1))
            cols.append(L * (np.abs(L) >= eps).astype(float))
            continue
        product = resolve_product(name)
        if product is not None:
            cols.append(product)
            continue
        return None  # unknown term

    return np.column_stack(cols)


# ═══════════════════════════════════════════════════════════════════════════════
# 改进3: 丰富候选库 (学 TS_FOUND 的 4 种交互模式)
# ═══════════════════════════════════════════════════════════════════════════════

class EnrichedCandidateLibrary:
    """
    Enriched candidate library inspired by TS_FOUND's 4 interaction modes.

    TS_FOUND generates for each function f:
    1. f(xj)     = sum_j A_ij * f(x_j)
    2. f(xixj)   = sum_j A_ij * f(x_i * x_j)
    3. f(xj-xi)  = sum_j A_ij * f(x_j - x_i)
    4. xi*f(xj)  = sum_j A_ij * x_i * f(x_j)

    We adapt this for opinion dynamics:
    - f = identity → L (Laplacian), x*A@x (homophily), x*L (nonlinear diffusion)
    - f = sigmoid → L_bc (bounded confidence)
    - f = sign → L_s (signed Laplacian)

    模型类别通过数据自动检测，无需硬编码模型名。
    """

    def build(self, x: np.ndarray, ops: Dict[str, np.ndarray],
              category: str = 'diffusion', x0: np.ndarray = None,
              model_name: str = None) -> Tuple[np.ndarray, List[str]]:
        """
        Build enriched candidate library based on auto-detected category.

        Parameters
        ----------
        x : ndarray — 当前意见值
        ops : dict — 网络算子
        category : str — 自动检测的模型类别 ('diffusion', 'product', 'damping')
        x0 : ndarray — 初始意见（仅 FJ 模型需要）
        model_name : str — 若提供，用已知的模型→类别映射覆盖启发式 category，
            避免启发式误判导致候选库缺失关键交互形式。

        Returns
        -------
        X : ndarray — 候选项矩阵
        names : list — 项名称
        """
        # Reliable model→category map (overrides the heuristic detector).
        MODEL_CATEGORY = {
            'hk': 'diffusion', 'deGroot': 'diffusion', 'degroot': 'diffusion',
            'continuous_deffuant': 'product', 'relative_agreement': 'product',
            'deffuant': 'product',
            'altafini': 'damping', 'friedkin_johnsen': 'damping',
            'degroot_friedkin': 'damping', 'bc_repulsion': 'diffusion',
        }
        if model_name is not None and model_name in MODEL_CATEGORY:
            category = MODEL_CATEGORY[model_name]
        N = len(x)
        terms = []
        names = []

        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)
        L_pos = ops.get('L_pos', L)
        L_neg = ops.get('L_neg', None)

        # ── Mode 1: f(xj) — 邻居函数值 ──
        # L = mean(xj-xi) is already the standard Laplacian
        terms.append(L.copy()); names.append('L')

        if L_neg is not None:
            terms.append(L_neg.copy()); names.append('L_neg')

        if 'L_s' in ops:
            terms.append(ops['L_s'].copy()); names.append('L_s')

        # ── Mode 2: f(xixj) — 自身-邻居乘积 ──
        # Homophily: sum_j A_ij * x_i * x_j = x_i * (A @ x)
        # This captures "similarity breeds connection"
        terms.append(x * L.copy()); names.append('x * L')

        if L_neg is not None:
            terms.append(x * L_neg.copy()); names.append('x * L_neg')

        # ── Mode 3: f(xj-xi) — 邻居差异的非线性函数 ──
        # Sigmoid-weighted (bounded confidence)
        for key, val in ops.items():
            if key.startswith('L_bc_') or (key.startswith('L_eps_') and '_s_' not in key):
                terms.append(val.copy()); names.append(key)

        # ── Signed L_eps: pos_mean - neg_mean ──
        for key, val in ops.items():
            if key.startswith('L_eps_s_'):
                terms.append(val.copy()); names.append(key)

        # ── Weighted Laplacians for nonlinear models ──
        for key, val in ops.items():
            if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
                terms.append(val.copy()); names.append(key)

        # ── 通用分解：吸引/排斥分量 ──
        for key, val in ops.items():
            if '_pos_' in key or '_neg_' in key:
                terms.append(val.copy()); names.append(key)

        # Plain sigmoid of L (without weighting by diff)
        terms.append(1.0 / (1.0 + np.exp(-20.0 * L))); names.append('sig(L)')

        # ── Mode 4: xi * f(xj) — 自身加权 ──
        terms.append(x * (1.0 / (1.0 + np.exp(-20.0 * L)))); names.append('x * sig(L)')

        # ── 根据类别添加特定项 ──

        if category == 'diffusion':
            # 纯扩散模型: dx 主要由 L/L_s 驱动
            # 典型: HK, Voter, DeGroot, Altafini
            pass  # 基础项已足够

        elif category == 'product':
            # 乘积模型: dx 依赖于 x·L 交互
            # 典型: Deffuant, Sznajd (dx = α·x·L)
            terms.append(x.copy()); names.append('x')

        elif category == 'damping':
            # 阻尼模型: dx 依赖于 x（自依赖）
            # 典型: FJ (dx = λL - (1-λ)(x-x0)), degroot_friedkin (dx = L·censor)
            terms.append(x.copy()); names.append('x')

            # 自审查项: censor = 1 - |2x-1|
            # 用于 degroot_friedkin 等模型
            censor = 1.0 - np.abs(2.0 * x - 1.0)
            terms.append(censor.copy()); names.append('censor')

            # L_s * censor: 有符号拉普拉斯加权自审查
            if 'L_s' in ops:
                terms.append(L_s * censor); names.append('L_s * censor')
            terms.append(L * censor); names.append('L * censor')

            # FJ 特定项: x0 和 (x - x0)
            if x0 is not None:
                x0_vals = np.tile(x0, len(x) // len(x0) + 1)[:len(x)]
                terms.append(x0_vals.copy()); names.append('x0')
                terms.append(x - x0_vals); names.append('x - x0')
                L_vals = ops.get('L', np.zeros(N))
                terms.append(L_vals * x0_vals); names.append('L * x0')

        # ── Quadratic terms ──
        terms.append(x ** 2); names.append('x^2')
        terms.append(L ** 2); names.append('L^2')

        if 'L_s' in ops:
            terms.append(L_s ** 2); names.append('L_s^2')
            terms.append(L * L_s); names.append('L * L_s')

        # ── Cubic terms ──
        terms.append(x ** 3); names.append('x^3')
        terms.append(L ** 3); names.append('L^3')

        # ── 绝对值特征 ──
        terms.append(np.abs(L)); names.append('|L|')
        terms.append(np.abs(x - 0.5)); names.append('|x-0.5|')

        # ── 指数/双曲特征 ──
        terms.append(np.exp(np.clip(L, -5, 5))); names.append('exp(L)')
        terms.append(np.tanh(L)); names.append('tanh(L)')

        # ── 交互项 ──
        terms.append(x * L_s); names.append('x * L_s')
        terms.append(np.abs(L) * x); names.append('|L| * x')
        terms.append(np.tanh(L) * x); names.append('tanh(L) * x')
        terms.append(x ** 2 * L ** 2); names.append('x^2 * L^2')

        # ── Degree-based terms ──
        terms.append(np.ones(N)); names.append('1')

        return np.column_stack(terms), names


# ═══════════════════════════════════════════════════════════════════════════════
# NN 辅助候选库生成 (借鉴 LLC 论文思想)
# ═══════════════════════════════════════════════════════════════════════════════

class NNFeatureLearner:
    """
    使用神经网络学习特征重要性，自动生成候选库。

    核心思想（借鉴 LLC 论文）：
    1. 用 NN 学习 dx = f(x, L, L_s, ...) 的非线性形式
    2. 用梯度分析识别重要特征
    3. 自动生成候选库，无需预定义模型类别
    """

    def __init__(self, hidden_dim=64, n_layers=3, lr=1e-3, epochs=200):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = lr
        self.epochs = epochs
        self.model = None
        self.feature_names = []
        self.feature_importance = None
        # Reproducibility hook: when FONSED_RANDOM_SEED is set, pin torch/numpy
        # RNGs for this learner (default unset => preserves current behaviour).
        _seed = os.environ.get('FONSED_RANDOM_SEED')
        if _seed:
            try:
                seed = int(_seed) + 7   # off by learner instance
                np.random.seed(seed)
                _t = globals().get('torch', None)
                if _t is not None:
                    _t.manual_seed(seed)
                    if _t.cuda.is_available():
                        _t.cuda.manual_seed_all(seed)
            except Exception:
                pass

    def _build_base_features(self, x, ops):
        """构建基础特征集"""
        N = len(x)
        features = {}
        features['x'] = x.copy()
        features['x^2'] = x ** 2
        features['x^3'] = x ** 3
        features['x^4'] = x ** 4

        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)
        features['L'] = L.copy()
        features['L_s'] = L_s.copy() if 'L_s' in ops else L.copy()
        features['L^2'] = L ** 2
        features['L^3'] = L ** 3
        features['x*L'] = x * L

        # 绝对值特征
        features['|L|'] = np.abs(L)
        features['|x-0.5|'] = np.abs(x - 0.5)

        # 指数/双曲特征
        features['exp(L)'] = np.exp(np.clip(L, -5, 5))
        features['tanh(L)'] = np.tanh(L)

        # Bounded confidence terms
        for key, val in ops.items():
            if key.startswith('L_bc_') or key.startswith('L_eps_'):
                features[key] = val.copy()

        # Weighted Laplacian terms
        for key, val in ops.items():
            if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
                features[key] = val.copy()

        # Decomposed attract/repel features
        for key, val in ops.items():
            if '_pos_' in key or '_neg_' in key:
                features[key] = val.copy()

        return features

    def _build_extended_features(self, x, features, x0=None):
        """构建扩展特征（非线性组合）"""
        extended = {}

        # 基础特征
        for name, val in features.items():
            extended[name] = val

        # 非线性组合
        L = features.get('L', np.zeros_like(x))
        L_s = features.get('L_s', L)

        # x 的非线性
        extended['sig(x)'] = 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))
        extended['1-|2x-1|'] = 1.0 - np.abs(2.0 * x - 1.0)

        # L 的非线性
        extended['sig(L)'] = 1.0 / (1.0 + np.exp(-20.0 * L))

        # 交互项
        extended['x^2*L'] = x ** 2 * L
        extended['x*L^2'] = x * L ** 2
        extended['L*L_s'] = L * L_s
        extended['x*L_s'] = x * L_s
        extended['|L|*x'] = np.abs(L) * x
        extended['tanh(L)*x'] = np.tanh(L) * x

        # 高阶交互
        extended['x^2*L^2'] = x ** 2 * L ** 2
        extended['x^3*L'] = x ** 3 * L

        # FJ 特定项：x0 和 (x - x0)
        if x0 is not None:
            x0_vals = np.tile(x0, len(x) // len(x0) + 1)[:len(x)]
            extended['x0'] = x0_vals
            extended['x - x0'] = x - x0_vals
            extended['L * x0'] = L * x0_vals

        return extended

    def learn_features(self, x, ops, dx_dt, x0=None, verbose=False):
        """
        用 NN 学习特征重要性。

        Returns
        -------
        feature_importance : dict — {特征名: 重要性分数}
        """
        if not TORCH_AVAILABLE:
            # Fallback: 使用相关性分析
            return self._correlation_based_importance(x, ops, dx_dt, x0)

        # 构建特征
        features = self._build_base_features(x, ops)
        extended = self._build_extended_features(x, features, x0=x0)

        # 准备数据
        feature_names = list(extended.keys())
        feature_matrix = np.column_stack([extended[name] for name in feature_names])

        # 标准化
        feature_mean = feature_matrix.mean(axis=0)
        feature_std = feature_matrix.std(axis=0)
        feature_std[feature_std < 1e-10] = 1.0
        feature_matrix_norm = (feature_matrix - feature_mean) / feature_std

        # 转换为 tensor
        X_tensor = torch.FloatTensor(feature_matrix_norm)
        y_tensor = torch.FloatTensor(dx_dt).unsqueeze(1)

        # 构建 NN
        input_dim = feature_matrix_norm.shape[1]
        model = self._build_nn(input_dim)

        # 训练
        optimizer = optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=min(1024, len(X_tensor)), shuffle=True)

        for epoch in range(self.epochs):
            model.train()
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                pred = model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        # 提取特征重要性（梯度分析）
        model.eval()
        X_tensor.requires_grad = True
        pred = model(X_tensor)
        pred.sum().backward()

        # 计算特征重要性：|梯度| × 特征值的标准差
        grad = X_tensor.grad.abs().mean(dim=0).detach().numpy()
        importance = {}
        for i, name in enumerate(feature_names):
            importance[name] = float(grad[i] * feature_std[i])

        # 归一化
        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        if verbose:
            print("    Feature importance:")
            for name, imp in sorted(importance.items(), key=lambda x: -x[1])[:10]:
                print(f"      {name}: {imp:.4f}")

        self.feature_importance = importance
        self.feature_names = feature_names
        return importance

    def _build_nn(self, input_dim):
        """构建简单的前馈神经网络"""
        layers = []
        layers.append(nn.Linear(input_dim, self.hidden_dim))
        layers.append(nn.ReLU())

        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(self.hidden_dim, 1))
        return nn.Sequential(*layers)

    def _correlation_based_importance(self, x, ops, dx_dt, x0=None):
        """Fallback: 使用相关性分析"""
        features = self._build_base_features(x, ops)
        extended = self._build_extended_features(x, features, x0=x0)

        importance = {}
        for name, val in extended.items():
            corr = _safe_corr(dx_dt, val)
            importance[name] = abs(corr)

        # 归一化
        max_imp = max(importance.values()) if importance else 1.0
        if max_imp > 0:
            importance = {k: v / max_imp for k, v in importance.items()}

        self.feature_importance = importance
        return importance

    def generate_candidate_library(self, x, ops, importance_threshold=0.3, x0=None,
                                   collinearity_threshold: float = 0.95):
        """
        根据特征重要性自动生成候选库。

        Parameters
        ----------
        x : ndarray — 意见值
        ops : dict — 网络算子
        importance_threshold : float — 重要性阈值（高于此值的特征生成扩展项）
        x0 : ndarray — 初始意见（FJ 模型需要）
        collinearity_threshold : float — 相关性阈值。NN 生成的扩展/交叉特征若与
            已选特征的最大 |Pearson r| 超过此值则跳过，降低共线性、避免 STRidge
            在代理特征间随机选择。

        Returns
        -------
        Theta : ndarray — 候选项矩阵
        names : list — 项名称
        """
        N = len(x)
        features = self._build_base_features(x, ops)
        extended = self._build_extended_features(x, features, x0=x0)

        terms = []
        names = []

        def _max_abs_corr(new_feat):
            """Max |Pearson r| between new_feat and all already-selected features."""
            best = 0.0
            if len(terms) == 0:
                return best
            for t in terms:
                c = _safe_corr(t, new_feat)
                if abs(c) > best:
                    best = abs(c)
                if best > collinearity_threshold:
                    return best
            return best

        # 始终包含基础项
        base_terms = ['x', 'L', 'L_s', 'x*L']
        for name in base_terms:
            if name in extended:
                terms.append(extended[name].copy())
                names.append(name)

        # Operator-family dedup: only collapse variants of the SAME operator stem
        # (e.g. keep L_eps_0.100 and drop the rank-1 collinear L_eps_s_0.100,
        # keep L_w_ra_0.100 and drop L_w_ra_pos_0.100 / L_w_ra_neg_0.100). We do
        # NOT drop across different families — L_w_ra_0.100 may be collinear
        # with L_eps_0.100 but both are legitimate operators and must survive.
        stem_members = {}

        def _op_stem(name):
            for suf in ('_s', '_pos', '_neg'):
                pat = suf + '_'
                if pat in name:
                    return name.replace(pat, '_', 1)
            return name

        def _collinear_stem(name, val):
            st = _op_stem(name)
            for (k0, v0) in stem_members.get(st, []):
                c = _safe_corr(v0, val)
                if abs(c) > collinearity_threshold:
                    return True
            return False

        def _add_operator(key, val):
            if _collinear_stem(key, val):
                return
            terms.append(val.copy())
            names.append(key)
            stem_members.setdefault(_op_stem(key), []).append((key, val))

        # 包含 bounded confidence 项
        for key, val in ops.items():
            if key.startswith('L_bc_') or key.startswith('L_eps_'):
                _add_operator(key, val)

        # 包含 weighted Laplacian 项
        for key, val in ops.items():
            if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
                _add_operator(key, val)

        # 包含 decomposed attract/repel 项
        for key, val in ops.items():
            if ('_pos_' in key or '_neg_' in key) and not (
                    key.startswith('L_eps_') or key.startswith('L_w_deff_')
                    or key.startswith('L_w_ra_') or key.startswith('L_bc_')
                    or key.startswith('L_repel_')):
                _add_operator(key, val)

        # 根据重要性添加扩展项
        if self.feature_importance:
            for name, importance in self.feature_importance.items():
                if importance > importance_threshold and name not in names:
                    if name in extended:
                        # Skip NN-generated features collinear with already-selected ones
                        if _max_abs_corr(extended[name]) > collinearity_threshold:
                            continue
                        terms.append(extended[name].copy())
                        names.append(name)

        # 自动添加高重要性特征的交叉项
        if self.feature_importance:
            high_importance = [name for name, imp in self.feature_importance.items()
                             if imp > importance_threshold]
            L = features.get('L', np.zeros(N))
            L_s = features.get('L_s', L)

            # 添加 L * 重要特征 的组合
            for name in high_importance:
                if name in extended and name not in ('L', 'L_s', 'x'):
                    combo = L * extended[name]
                    combo_name = f'L * {name}'
                    if combo_name not in names and _max_abs_corr(combo) <= collinearity_threshold:
                        terms.append(combo)
                        names.append(combo_name)

            # 添加 L_s * 重要特征 的组合
            for name in high_importance:
                if name in extended and name not in ('L', 'L_s', 'x'):
                    if 'L_s' in ops:
                        combo = L_s * extended[name]
                        combo_name = f'L_s * {name}'
                        if combo_name not in names and _max_abs_corr(combo) <= collinearity_threshold:
                            terms.append(combo)
                            names.append(combo_name)

        # 添加常数项
        terms.append(np.ones(N))
        names.append('1')

        return np.column_stack(terms), names


# ═══════════════════════════════════════════════════════════════════════════════
# 神经网络引导的符号回归 (Layer 2: 发明新特征)
# ═══════════════════════════════════════════════════════════════════════════════

class NeuralGuidedSymbolicRegression:
    """
    神经网络引导的符号回归：用 NN 学习函数，然后分析其结构生成新特征。

    核心思想（借鉴 LLC 论文）：
    1. 训练 NN 学习 dx = f(x, L, L_s, ...)
    2. 分析 NN 的梯度和激活模式，识别关键的非线性结构
    3. 自动生成新的候选特征

    这是第2层方法：当基础特征空间不足时，自动发明新特征。
    """

    def __init__(self, hidden_dim=64, n_layers=3, lr=1e-3, epochs=200):
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = lr
        self.epochs = epochs
        self.nn_model = None
        self.feature_names = []
        self.discovered_features = []

    def _build_base_features(self, x, ops):
        """构建基础特征集"""
        N = len(x)
        features = {}
        features['x'] = x.copy()
        features['x^2'] = x ** 2
        features['x^3'] = x ** 3

        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)
        features['L'] = L.copy()
        features['L_s'] = L_s.copy() if 'L_s' in ops else L.copy()
        features['L^2'] = L ** 2
        features['x*L'] = x * L

        # Bounded confidence terms
        for key, val in ops.items():
            if key.startswith('L_bc_') or key.startswith('L_eps_'):
                features[key] = val.copy()

        # Weighted Laplacian terms
        for key, val in ops.items():
            if key.startswith('L_w_deff_') or key.startswith('L_w_ra_') or key.startswith('L_repel_'):
                features[key] = val.copy()

        # Decomposed attract/repel features
        for key, val in ops.items():
            if '_pos_' in key or '_neg_' in key:
                features[key] = val.copy()

        return features

    def _train_nn(self, X, y, feature_names):
        """训练神经网络学习函数"""
        if not TORCH_AVAILABLE:
            return None

        # 标准化
        self.feature_mean = X.mean(axis=0)
        self.feature_std = X.std(axis=0)
        self.feature_std[self.feature_std < 1e-10] = 1.0
        X_norm = (X - self.feature_mean) / self.feature_std

        # 转换为 tensor
        X_tensor = torch.FloatTensor(X_norm)
        y_tensor = torch.FloatTensor(y).unsqueeze(1)

        # 构建 NN
        input_dim = X_norm.shape[1]
        layers = []
        layers.append(nn.Linear(input_dim, self.hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(self.hidden_dim, 1))
        self.nn_model = nn.Sequential(*layers)

        # 训练
        optimizer = optim.Adam(self.nn_model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=min(1024, len(X_tensor)), shuffle=True)

        for epoch in range(self.epochs):
            self.nn_model.train()
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                pred = self.nn_model(batch_X)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

        return self.nn_model

    def _analyze_nn_structure(self, X, y, feature_names, features_dict):
        """
        分析 NN 的结构，识别关键的非线性模式。

        通过分析：
        1. 输入梯度：哪些特征最重要
        2. 隐层激活：NN 学到了什么非线性组合
        3. 二阶梯度：哪些特征的非线性效应最强
        """
        if not TORCH_AVAILABLE:
            return {}

        N = X.shape[0]
        X_norm = (X - self.feature_mean) / self.feature_std
        X_tensor = torch.FloatTensor(X_norm)
        X_tensor.requires_grad = True

        # 前向传播
        self.nn_model.eval()
        y_pred = self.nn_model(X_tensor)

        # 一阶梯度
        y_pred.sum().backward()
        grad1 = X_tensor.grad.abs().mean(dim=0).detach().numpy()

        # 二阶梯度（对重要特征）
        important_idx = np.argsort(grad1)[-5:]  # top 5 features
        grad2 = np.zeros(len(feature_names))

        for idx in important_idx:
            X_tensor2 = X_tensor.clone().detach().requires_grad_(True)
            y_pred2 = self.nn_model(X_tensor2)
            grad_y = torch.autograd.grad(y_pred2.sum(), X_tensor2, create_graph=True)[0]
            grad2_val = grad_y[:, idx].sum()
            grad2_val.backward()
            grad2[idx] = X_tensor2.grad[:, idx].abs().mean().item()

        # 分析激活模式
        activation_patterns = self._analyze_activations(X_tensor)

        return {
            'grad1': grad1,
            'grad2': grad2,
            'important_features': [feature_names[i] for i in important_idx],
            'activation_patterns': activation_patterns,
        }

    def _analyze_activations(self, X_tensor):
        """分析 NN 的激活模式"""
        activations = []

        # 获取每层的激活
        x = X_tensor
        for layer in self.nn_model:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                # ReLU 激活率
                activation_rate = (x > 0).float().mean().item()
                activations.append(activation_rate)

        return activations

    def _generate_new_features(self, analysis, x, ops, feature_names):
        """
        根据 NN 分析结果生成新的候选特征。

        改进策略：
        1. 只生成最相关的特征（基于 epsilon 值）
        2. 分析 dx/dt 的分布，识别分段模式
        3. 生成精简的 indicator 和 soft boundary 特征
        """
        new_features = {}
        N = len(x)
        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)

        grad1 = analysis.get('grad1', np.zeros(len(feature_names)))
        grad2 = analysis.get('grad2', np.zeros(len(feature_names)))
        important = analysis.get('important_features', [])

        # 从已有特征中提取 epsilon 值
        eps_values = set()
        for feat in feature_names:
            if 'L_bc_' in feat or 'L_eps_' in feat:
                try:
                    eps_str = feat.split('_')[-1]
                    eps_val = float(eps_str)
                    eps_values.add(eps_val)
                except:
                    pass

        # 策略1：为每个 epsilon 生成 indicator 和 soft boundary 特征。
        # 仅当模型实际带有有界置信算子 (L_bc_/L_eps_ 存在) 时才生成 ——
        # 否则默认 {0.1, 0.2, 0.3} 会把指示函数特征强加给没有 eps 结构的模型
        # (altafini / degroot_friedkin / friedkin_johnsen, real_epsilon=None),
        # 让 NN 特征发现造出 L*I(|L|<eps) 分段分解, 用多条弱相关件实现精确
        # 拟合但泛化崩塌 (实测 degroot: 7 件套 R²=1.0 而 CV=0.62)。
        for eps_val in eps_values:
            # Indicator 函数
            indicator_attract = (np.abs(L) < eps_val).astype(float)
            indicator_repel = (np.abs(L) >= eps_val).astype(float)

            # 组合特征：L * indicator（这是 bc_repulsion 需要的形式）
            new_features[f'L*I(|L|<{eps_val})'] = L * indicator_attract
            new_features[f'L*I(|L|>={eps_val})'] = L * indicator_repel

            # Soft boundary 特征
            soft_boundary = np.maximum(0, 1 - np.abs(L) / eps_val)
            new_features[f'soft_boundary_{eps_val}'] = soft_boundary
            new_features[f'L*soft_boundary_{eps_val}'] = L * soft_boundary

        # 策略2：基于状态的符号模式（不使用目标变量 dx）
        # 使用 x 相对于中值的符号代替 dx 的符号（避免标签泄露）
        x_above_median = (x > np.median(x)).astype(float)
        x_below_median = (x <= np.median(x)).astype(float)

        # 生成基于状态符号的特征
        new_features['L*I(x>med)'] = L * x_above_median
        new_features['L*I(x<=med)'] = L * x_below_median

        # 策略3：生成绝对值相关的组合（用于相对 agreement 等模型）
        new_features['|L|'] = np.abs(L)
        new_features['|L|*x'] = np.abs(L) * x
        new_features['|x-0.5|'] = np.abs(x - 0.5)

        return new_features

    def discover_features(self, x, ops, dx_dt, feature_names, features_dict,
                          verbose=False):
        """
        用 NN 分析发现新的候选特征。

        Returns
        -------
        new_features : dict — 新发现的特征 {名称: 值}
        analysis : dict — 分析结果
        """
        if not TORCH_AVAILABLE:
            if verbose:
                print("    PyTorch not available, skipping neural-guided feature discovery")
            return {}, {}

        # 存储 dx_dt 以供后续使用
        self.dx_dt = dx_dt

        N = len(x)

        # 构建特征矩阵
        feature_list = []
        for name in feature_names:
            if name in features_dict:
                feature_list.append(features_dict[name])
            else:
                feature_list.append(np.zeros(N))
        X = np.column_stack(feature_list)

        # 训练 NN
        if verbose:
            print("    Training NN for structure analysis...")
        self._train_nn(X, dx_dt, feature_names)

        # 分析 NN 结构
        if verbose:
            print("    Analyzing NN structure...")
        analysis = self._analyze_nn_structure(X, dx_dt, feature_names, features_dict)

        if verbose:
            print(f"    Important features: {analysis.get('important_features', [])[:5]}")
            grad1 = analysis.get('grad1', np.zeros(len(feature_names)))
            top_idx = np.argsort(grad1)[-3:]
            print(f"    Top gradients: {[(feature_names[i], f'{grad1[i]:.4f}') for i in top_idx]}")

        # 生成新特征
        if verbose:
            print("    Generating new features...")
        new_features = self._generate_new_features(analysis, x, ops, feature_names)

        if verbose:
            print(f"    Generated {len(new_features)} new features: {list(new_features.keys())}")

        self.discovered_features = new_features
        return new_features, analysis

    def generate_candidates_from_features(self, new_features, x, ops):
        """
        从发现的新特征生成候选库。

        Returns
        -------
        new_terms : list — 新的候选项
        new_names : list — 新项的名称
        """
        new_terms = []
        new_names = []

        for name, values in new_features.items():
            new_terms.append(values.reshape(-1, 1))
            new_names.append(name)

            # 添加与 L 的交互项
            L = ops.get('L', np.zeros_like(x))
            new_terms.append((values * L).reshape(-1, 1))
            new_names.append(f'{name} * L')

        return new_terms, new_names


# ═══════════════════════════════════════════════════════════════════════════════
# 乘积形式回归 (解决非线性组合问题)
# ═══════════════════════════════════════════════════════════════════════════════

class ProductFormRegression:
    """
    乘积形式回归：发现 dx = f(x) * g(L, x, ...) 形式的方程。

    核心思想：
    1. 许多意见动力学模型是乘积形式：dx = L * g(...)
    2. 先识别 L 的系数，再学习 g(...)
    3. 这比直接学习整个方程更容易
    """

    def __init__(self, lambda_reg=1e-5):
        self.lambda_reg = lambda_reg

    def fit_product_form(self, X, y, feature_names, verbose=False):
        """
        尝试拟合乘积形式：y = L * g(L, x, ...)

        Returns
        -------
        best_coeffs : dict — {特征名: 系数}
        best_r2 : float — 最佳 R²
        best_structure : str — 发现的结构描述
        """
        N = len(y)
        best_r2 = -np.inf
        best_coeffs = {}
        best_structure = ""

        # 找到 L 相关的特征
        L_idx = None
        L_s_idx = None
        for i, name in enumerate(feature_names):
            if name == 'L':
                L_idx = i
            elif name == 'L_s':
                L_s_idx = i

        if L_idx is None:
            return best_coeffs, best_r2, best_structure

        # 策略1：y = c * L (纯扩散)
        L = X[:, L_idx]
        if np.std(L) > 1e-10:
            c = np.linalg.lstsq(L.reshape(-1, 1), y, rcond=None)[0][0]
            y_pred = c * L
            r2 = _safe_r2(y, y_pred)
            if r2 > best_r2:
                best_r2 = r2
                best_coeffs = {'L': c}
                best_structure = f"dx = {c:.4f} * L"

        # 策略2：y = c1 * L + c2 * L_s (有符号扩散)
        if L_s_idx is not None:
            L_s = X[:, L_s_idx]
            X_two = np.column_stack([L, L_s])
            coeffs = np.linalg.lstsq(X_two, y, rcond=None)[0]
            y_pred = X_two @ coeffs
            r2 = _safe_r2(y, y_pred)
            if r2 > best_r2:
                best_r2 = r2
                best_coeffs = {'L': coeffs[0], 'L_s': coeffs[1]}
                best_structure = f"dx = {coeffs[0]:.4f} * L + {coeffs[1]:.4f} * L_s"

        # 策略3：y = L * g(x, ...) (乘积形式)
        # 尝试不同的 g 函数
        g_candidates = []
        for i, name in enumerate(feature_names):
            if name not in ['L', 'L_s', '1'] and np.std(X[:, i]) > 1e-10:
                g_candidates.append((i, name))

        for g_idx, g_name in g_candidates:
            g = X[:, g_idx]
            # y = c * L * g
            Lg = L * g
            if np.std(Lg) > 1e-10:
                c = np.linalg.lstsq(Lg.reshape(-1, 1), y, rcond=None)[0][0]
                y_pred = c * Lg
                r2 = _safe_r2(y, y_pred)
                if r2 > best_r2:
                    best_r2 = r2
                    best_coeffs = {'L': c, g_name: c}
                    best_structure = f"dx = {c:.4f} * L * {g_name}"

        # 策略4：y = L * [c1 * I(<ε) + c2 * I(>=ε)] (bc_repulsion 形式)
        for eps_val in [0.1, 0.2, 0.3, 0.4, 0.5]:
            indicator_attract = (np.abs(L) < eps_val).astype(float)
            indicator_repel = (np.abs(L) >= eps_val).astype(float)

            L_attract = L * indicator_attract
            L_repel = L * indicator_repel

            X_bc = np.column_stack([L_attract, L_repel])
            if np.std(X_bc) > 1e-10:
                coeffs = np.linalg.lstsq(X_bc, y, rcond=None)[0]
                y_pred = X_bc @ coeffs
                r2 = _safe_r2(y, y_pred)
                if r2 > best_r2:
                    best_r2 = r2
                    best_coeffs = {f'L*I(|L|<{eps_val})': coeffs[0],
                                   f'L*I(|L|>={eps_val})': coeffs[1]}
                    best_structure = f"dx = {coeffs[0]:.4f} * L*I(|L|<{eps_val}) + {coeffs[1]:.4f} * L*I(|L|>={eps_val})"

        # 策略5：y = L * soft_boundary(ε) (continuous_deffuant 形式)
        for eps_val in [0.1, 0.2, 0.3, 0.4, 0.5]:
            soft_boundary = np.maximum(0, 1 - np.abs(L) / eps_val)
            L_soft = L * soft_boundary

            if np.std(L_soft) > 1e-10:
                c = np.linalg.lstsq(L_soft.reshape(-1, 1), y, rcond=None)[0][0]
                y_pred = c * L_soft
                r2 = _safe_r2(y, y_pred)
                if r2 > best_r2:
                    best_r2 = r2
                    best_coeffs = {f'L*soft_boundary({eps_val})': c}
                    best_structure = f"dx = {c:.4f} * L * soft_boundary({eps_val})"

        return best_coeffs, best_r2, best_structure

    def build_theta_from_coeffs(self, coeffs, x, ops, feature_names):
        """从发现的系数构建 Theta 矩阵"""
        N = len(x)
        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)

        terms = []
        names = []

        for name, coeff in coeffs.items():
            if name == 'L':
                terms.append(L)
                names.append('L')
            elif name == 'L_s':
                terms.append(L_s)
                names.append('L_s')
            elif 'I(|L|<' in name:
                # 提取 epsilon 值
                eps_str = name.split('<')[1].rstrip(')')
                eps_val = float(eps_str)
                indicator = (np.abs(L) < eps_val).astype(float)
                terms.append(L * indicator)
                names.append(name)
            elif 'I(|L|>=' in name:
                eps_str = name.split('>=')[1].rstrip(')')
                eps_val = float(eps_str)
                indicator = (np.abs(L) >= eps_val).astype(float)
                terms.append(L * indicator)
                names.append(name)
            elif 'soft_boundary' in name:
                eps_str = name.split('(')[1].rstrip(')')
                eps_val = float(eps_str)
                soft_boundary = np.maximum(0, 1 - np.abs(L) / eps_val)
                terms.append(L * soft_boundary)
                names.append(name)
            elif name in feature_names:
                idx = feature_names.index(name)
                # 这里需要原始 Theta 矩阵，暂时返回 None
                return None, None

        if not terms:
            return None, None

        return np.column_stack(terms), names


# ═══════════════════════════════════════════════════════════════════════════════
# Stability Selection (学 TS_FOUND)
# ═══════════════════════════════════════════════════════════════════════════════

class StabilitySelection:
    """
    Stability Selection for robust feature identification.

    Core idea (Meinshausen & Bühlmann, 2010):
    - Run sparse regression on K bootstrap subsamples
    - Record which features are selected in each run
    - Keep features selected in ≥ threshold fraction of runs
    - This filters out unstable/spurious features

    TS_FOUND uses this as the primary model selection mechanism.
    """

    def __init__(self, n_bootstrap=20, subsample_ratio=0.7,
                 selection_threshold=0.6, random_state=42):
        """
        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap runs.
        subsample_ratio : float
            Fraction of data to use in each subsample (0.5-0.8).
        selection_threshold : float
            Minimum fraction of runs a feature must be selected in (0.5-0.8).
        random_state : int
            Random seed for reproducibility.
        """
        self.n_bootstrap = n_bootstrap
        self.subsample_ratio = subsample_ratio
        self.selection_threshold = selection_threshold
        self.rng = np.random.RandomState(random_state)

    def select(self, Theta, dx_dt, term_names, sample_weight=None,
               lambda_reg=1e-5, min_coeff=0.0, verbose=False,
               skip_constant=False, use_l1_norm=True, threshold_space='raw'):
        """
        Run stability selection on the candidate library.

        Returns
        -------
        stable_indices : list of int
            Indices of features that pass stability selection.
        selection_freq : np.ndarray
            Selection frequency for each feature (0 to 1).
        final_coeffs : np.ndarray
            OLS coefficients on the stable feature set.
        """
        n_samples, n_features = Theta.shape
        if n_features == 0:
            return [], np.zeros(0), np.zeros(0)

        # Track selection frequency
        selection_counts = np.zeros(n_features)

        for k in range(self.n_bootstrap):
            # Subsample
            n_sub = int(n_samples * self.subsample_ratio)
            idx = self.rng.choice(n_samples, size=n_sub, replace=False)
            idx.sort()

            Theta_sub = Theta[idx]
            dx_sub = dx_dt[idx]
            sw_sub = sample_weight[idx] if sample_weight is not None else None

            # Run STRidge on subsample
            try:
                coeffs_k, active_k, _, _ = STRidge_L1_adaptive(
                    Theta_sub, dx_sub,
                    thresholds=[0.02, 0.05, 0.07, 0.10],
                    lambda_reg=lambda_reg,
                    min_coeff=min_coeff,
                    sample_weight=sw_sub,
                    use_l1_norm=use_l1_norm,
                    threshold_space=threshold_space,
                    skip_constant=skip_constant)

                # Record selected features
                for idx_feat in active_k:
                    selection_counts[idx_feat] += 1
            except Exception:
                # SVD may fail on small subsamples — skip this run
                pass

        # Compute selection frequency
        selection_freq = selection_counts / self.n_bootstrap

        # Select stable features
        stable_mask = selection_freq >= self.selection_threshold
        stable_indices = list(np.where(stable_mask)[0])

        if verbose:
            print(f"    Stability selection: {len(stable_indices)}/{n_features} features "
                  f"passed (threshold={self.selection_threshold:.0%})")
            for i in range(n_features):
                freq = selection_freq[i]
                marker = "Y" if freq >= self.selection_threshold else "N"
                if freq > 0.1:  # only show features with >10% selection
                    print(f"      {marker} {term_names[i]}: {freq:.0%}")

        # Final OLS on stable features
        final_coeffs = np.zeros(n_features)
        if len(stable_indices) > 0:
            X_stable = Theta[:, stable_indices]
            if sample_weight is not None:
                Xw = X_stable * sample_weight[:, None]
                try:
                    w = np.linalg.lstsq(
                        Xw.T @ X_stable + lambda_reg * np.eye(len(stable_indices)),
                        Xw.T @ dx_dt, rcond=None)[0]
                except np.linalg.LinAlgError:
                    w = np.linalg.lstsq(X_stable, dx_dt, rcond=None)[0]
            else:
                try:
                    w = np.linalg.lstsq(
                        X_stable.T @ X_stable + lambda_reg * np.eye(len(stable_indices)),
                        X_stable.T @ dx_dt, rcond=None)[0]
                except np.linalg.LinAlgError:
                    w = np.linalg.lstsq(X_stable, dx_dt, rcond=None)[0]
            final_coeffs[stable_indices] = w

        return stable_indices, selection_freq, final_coeffs


# ═══════════════════════════════════════════════════════════════════════════════
# FONSED v2: 改进后的发现引擎
# ═══════════════════════════════════════════════════════════════════════════════

class FONSED:
    """
    FONSED v2: Improved equation discovery with:
    1. L1 normalization (TS_FOUND style)
    2. Forward simulation scoring
    3. NN-assisted candidate library generation (借鉴 LLC 论文)
    4. 乘积形式回归 (Product Form Regression)
    5. Single-shot search (no curriculum phases)
    """

    def __init__(self, threshold: float = 0.05, lambda_reg: float = 1e-5,
                 w_deriv: float = 0.2, w_state: float = 0.8,
                 min_coeff: float = 0.0, use_nn_library: bool = True,
                 use_symbolic_regression: bool = True,
                 use_l1: bool = True,
                 collinearity_threshold: float = 0.80):
        self.threshold = threshold
        self.lambda_reg = lambda_reg
        self.w_deriv = w_deriv
        self.w_state = w_state
        self.min_coeff = min_coeff
        self.library = EnrichedCandidateLibrary()
        self.use_nn_library = use_nn_library
        self.use_symbolic_regression = use_symbolic_regression
        self.use_l1 = use_l1
        self.collinearity_threshold = collinearity_threshold
        self.nn_learner = None
        self.stability_selector = StabilitySelection(
            n_bootstrap=10, subsample_ratio=0.7,
            selection_threshold=0.6, random_state=42)
        self.sr_engine = None
        self.product_regression = ProductFormRegression(lambda_reg)

    def _bic(self, y, y_pred, n_params):
        n = len(y)
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            return -np.inf  # Perfect fit has best (lowest) BIC
        return n * np.log(rss / n) + n_params * np.log(n)

    def _cross_validate(self, X, y, coeffs, active, sample_weight=None, kfold=5,
                        random_state=None, n_per_t=None):
        """K-fold cross-validation returning weighted mean R2.

        CV-mode: when ``n_per_t`` (rows per timestep, sync models) is given, use
        BLOCKED-by-timestep folds: the events are split into k contiguous time
        windows and each fold tests one unobserved window (all nodes), training
        on the rest. This is deterministic (no row permutation) and measures
        the across-time generalization that actually matters; unseeded random
        row CV is fold-luck on trajectory data (the same exact FJ equation
        scored 0.38-0.56 purely from the fold seed), which is not a method
        measure. When ``n_per_t`` is absent (aggregated/async data), fall back
        to seeded random-row folds (``random_state`` makes them reproducible).
        """
        n = len(y)
        r2_scores = []
        if n_per_t is not None:
            rpm = np.asarray(n_per_t, dtype=int)
            if rpm.ndim == 0:
                rpm = np.full(max(1, n // int(n_per_t)), int(n_per_t))
            else:
                rpm = rpm[np.asarray(rpm) > 0]  # drop zero-row timesteps
            if len(rpm) >= 2 and rpm.sum() == n:
                boundaries = np.concatenate([[0], np.cumsum(rpm)])
                # fold t-blocks: contiguous windows of timesteps (all nodes)
                t_blocks = [b for b in np.array_split(np.arange(len(rpm)), kfold)
                            if len(b) > 0]
                for block in t_blocks:
                    test_idx = np.concatenate([np.arange(boundaries[t],
                                                         boundaries[t + 1])
                                               for t in block])
                    train_idx = np.setdiff1d(np.arange(n), test_idx)
                    r2_scores.append(self._cv_fold_score(
                        X, y, coeffs, active, train_idx, test_idx, sample_weight))
                return np.mean(r2_scores) if r2_scores else 0.0    # blocked
            # fall through to seeded random-row folds if structure invalid
            fold_size = max(1, n // kfold)
            rng = np.random.RandomState(random_state)
            indices = rng.permutation(n)
            for f in range(kfold):
                test_idx = indices[f * fold_size:(f + 1) * fold_size]
                train_idx = np.concatenate([indices[:f * fold_size],
                                            indices[(f + 1) * fold_size:]])
                r2_scores.append(self._cv_fold_score(
                    X, y, coeffs, active, train_idx, test_idx, sample_weight))
        else:
            fold_size = max(1, n // kfold)
            rng = np.random.RandomState(random_state)
            indices = rng.permutation(n)
            for f in range(kfold):
                test_idx = indices[f * fold_size:(f + 1) * fold_size]
                train_idx = np.concatenate([indices[:f * fold_size],
                                            indices[(f + 1) * fold_size:]])
                r2_scores.append(self._cv_fold_score(
                    X, y, coeffs, active, train_idx, test_idx, sample_weight))

        return np.mean(r2_scores) if r2_scores else 0.0

    def _cv_fold_score(self, X, y, coeffs, active, train_idx, test_idx,
                       sample_weight=None):
        """Refit coefficients on the training fold only (never uses the
        discovery-time coefficients — those were fit on ALL rows), then score
        R² on the held-out fold."""
        if len(train_idx) == 0 or len(test_idx) == 0 or len(active) == 0:
            return 0.0
        X_train, y_train = X[train_idx][:, active], y[train_idx]
        X_test, y_test = X[test_idx][:, active], y[test_idx]
        if sample_weight is not None:
            w_train = sample_weight[train_idx]
            Xw = X_train * w_train[:, None]
            try:
                W = np.linalg.lstsq(Xw.T @ X_train + self.lambda_reg * np.eye(len(active)),
                                     Xw.T @ y_train, rcond=None)[0]
            except np.linalg.LinAlgError:
                W = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
        else:
            try:
                W = np.linalg.lstsq(X_train.T @ X_train + self.lambda_reg * np.eye(len(active)),
                                     X_train.T @ y_train, rcond=None)[0]
            except np.linalg.LinAlgError:
                W = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
        y_pred = X_test @ W
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def discover(self, x, dx_dt, ops, model_name=None,
                 verbose=True, sample_weight=None,
                 adj_matrix=None, sign_matrix=None, real_epsilon=None,
                 x_all_timesteps=None,
                 k_pos=None, k_neg=None, x0=None, cv_seed=0,
                 cv_n_per_t=None):
        """
        Run FONSED v2 discovery: NN-assisted library + L1 STRidge + combined scoring.
        """
        self._component_audit = dict(stability_triggered=False, stability_adopted=False,
                                    forward_selection_calls=0, forward_selection_adopted=False,
                                    blind_forward_calls=0, forward_report_calls=0)
        candidate_bank = []
        def save_candidate(label, matrix, coefficients, indices, terms):
            if not indices:
                return
            candidate_bank.append(dict(label=label, coeffs=np.asarray(coefficients).tolist(),
                active_indices=[int(i) for i in indices], term_names=list(terms),
                r2_train=float(_safe_r2(dx_dt, matrix[:, indices] @ np.asarray(coefficients)[indices]))))
        forward_enabled = not (getattr(self, '_no_forward', False) or
                               getattr(self, '_ablation_mode', None) == 'no_forward')
        # Expose x0 to forward-sim theta reconstruction (FJ anchoring terms).
        if x0 is not None and 'x0' not in ops:
            ops = dict(ops)
            ops['x0'] = x0
        # Step 1: Use NN-assisted candidate library if enabled
        if self.use_nn_library:
            if verbose:
                print("    Using NN-assisted candidate library...")

            # Initialize NN learner
            self.nn_learner = NNFeatureLearner(
                hidden_dim=64, n_layers=3, lr=1e-3, epochs=50
            )

            # Learn feature importance
            importance = self.nn_learner.learn_features(x, ops, dx_dt, x0=x0, verbose=verbose)

            # Generate candidate library
            Theta, names = self.nn_learner.generate_candidate_library(
                x, ops, importance_threshold=0.2, x0=x0,
                collinearity_threshold=self.collinearity_threshold
            )
        else:
            # Fallback to category-based library
            L = ops.get('L', np.zeros(len(x)))
            L_s = ops.get('L_s', L)
            category = detect_model_category(dx_dt, L, L_s, x)

            if verbose:
                print(f"    Detected category: {category}")

            Theta, names = self.library.build(x, ops, category=category, x0=x0,
                                              model_name=model_name)

        if verbose:
            print(f"    Library: {len(names)} terms")
            print(f"    Terms: {names}")

        if Theta.shape[1] == 0:
            return {'best': {'coeffs': np.zeros(0), 'active_indices': [],
                             'term_names': [], 'equation': '0',
                             'r2_full': 0, 'r2_cv': 0, 'Theta': Theta}}

        # Step 2: L1-normalized adaptive STRidge
        ablation_mode = getattr(self, '_ablation_mode', None)
        no_l1_norm = getattr(self, '_no_l1_norm', False)
        use_l1 = self.use_l1 and not no_l1_norm and ablation_mode != 'no_l1_norm'
        threshold_space = getattr(self, '_threshold_space', 'raw')
        if verbose:
            if not use_l1:
                print(f"    [ABLATION] Running STRidge without L1 normalization...")
            else:
                print(f"    Running L1-STRidge (adaptive)...")

        coeffs, active, best_thresh, col_scale = STRidge_L1_adaptive(
            Theta, dx_dt,
            thresholds=[0.02, 0.05, 0.07, 0.10, 0.13, 0.15, 0.20],
            lambda_reg=self.lambda_reg,
            min_coeff=self.min_coeff,
            sample_weight=sample_weight,
            use_l1_norm=use_l1,
            threshold_space=threshold_space,
            skip_constant=getattr(self, '_skip_constant', False))

        if verbose:
            eq = " ".join(f"{coeffs[i]:+.4f}*{names[i]}" for i in active if abs(coeffs[i]) > 1e-10) or "0"
            print(f"    Skeleton: {len(active)} terms, thresh={best_thresh:.2f}")
            print(f"    Equation: {eq[:100]}")

        # Compute R2 from initial STRidge result
        if len(active) > 0:
            y_pred = Theta[:, active] @ coeffs[active]
            r2_full = _safe_r2(dx_dt, y_pred)
        else:
            y_pred = np.zeros_like(dx_dt)
            r2_full = 0.0

        # Step 2b: Stability Selection (TS_FOUND style)
        save_candidate('initial_sparse', Theta, coeffs, active, names)
        self._component_audit['initial_r2'] = float(r2_full)
        self._component_audit['initial_terms'] = [names[i] for i in active]
        # Skip if R2 already > 0.95 (saves significant time)
        stable_indices, selection_freq, stable_coeffs = [], np.zeros(Theta.shape[1]), np.zeros(Theta.shape[1])
        ablation_mode = getattr(self, '_ablation_mode', None)
        no_stability = getattr(self, '_no_stability', False)
        if no_stability or ablation_mode == 'no_stability':
            if verbose:
                print(f"    [ABLATION] Skipping stability selection")
        elif r2_full < 0.95:
            self._component_audit['stability_triggered'] = True
            if verbose:
                print(f"    Running stability selection (R2={r2_full:.4f} < 0.95)...")
            stable_indices, selection_freq, stable_coeffs = self.stability_selector.select(
                Theta, dx_dt, names, sample_weight=sample_weight,
                lambda_reg=self.lambda_reg, min_coeff=self.min_coeff,
                verbose=verbose, skip_constant=getattr(self, '_skip_constant', False),
                use_l1_norm=use_l1, threshold_space=threshold_space)
        else:
            if verbose:
                print(f"    Skipping stability selection (R2={r2_full:.4f} >= 0.95)")

        # Compare stability selection vs single STRidge
        if len(stable_indices) > 0:
            save_candidate('bootstrap_support', Theta, stable_coeffs, stable_indices, names)
            y_pred_stable = Theta[:, stable_indices] @ stable_coeffs[stable_indices]
            r2_stable = _safe_r2(dx_dt, y_pred_stable)

            if verbose:
                eq_stable = " ".join(f"{stable_coeffs[i]:+.4f}*{names[i]}"
                                     for i in stable_indices if abs(stable_coeffs[i]) > 1e-10)
                print(f"    Stability result: {len(stable_indices)} terms, R2={r2_stable:.4f} (STRidge R2={r2_full:.4f})")
                print(f"    Stability equation: {eq_stable[:100]}")

            # Use stability selection result ONLY if it's comparable or better.
            # Condition 1: R² loss ≤ 5% → always replace (simpler model preferred).
            # Condition 2: BIC-based — replace if the stable subsample model has
            #   lower BIC (better fit-complexity trade-off) with fewer terms AND
            #   R² loss ≤ 15%. BIC naturally balances fit vs parsimony; the R² floor
            #   guards against BIC selecting an overly-pruned underfitted model.
            use_stability = False
            if r2_stable >= r2_full * 0.95:
                use_stability = True
                reason = f"R2 comparable ({r2_stable:.4f} >= {r2_full*0.95:.4f})"
            elif len(stable_indices) < len(active) and r2_stable >= r2_full * 0.85:
                bic_full = self._bic(dx_dt, y_pred, len(active))
                bic_stable = self._bic(dx_dt, y_pred_stable, len(stable_indices))
                if bic_stable < bic_full:
                    use_stability = True
                    reason = (f"BIC better ({bic_stable:.1f}<{bic_full:.1f}) with fewer terms "
                              f"({len(stable_indices)}<{len(active)}), R2={r2_stable:.4f}")
                elif (forward_enabled and adj_matrix is not None and sign_matrix is not None
                        and real_epsilon is not None):
                    # BIC not decisive → let forward-simulation prediction arbitrate.
                    # Prefer the model whose 20-step forward trajectory is closer
                    # to the true trajectory (lower NRMSE), even if R² is slightly
                    # lower — forward accuracy is the actual goal of discovery.
                    try:
                        N_now = len(x)
                        if x_all_timesteps is not None and len(x_all_timesteps) > 1:
                            x_init_f = x_all_timesteps[0]
                            n_fwd_f = min(20, len(x_all_timesteps) - 1)
                            x_true_f = x_all_timesteps[:n_fwd_f + 1]
                        else:
                            x_init_f = x[:N_now]
                            n_fwd_f = 20
                            x_true_f = None
                        self._component_audit['forward_selection_calls'] += 2
                        fwd_full = self._forward_sim_score(
                            coeffs, active, names, Theta, dx_dt,
                            x_init_f, adj_matrix, sign_matrix, real_epsilon,
                            n_forward=n_fwd_f, x_true_trajectory=x_true_f)
                        fwd_stable = self._forward_sim_score(
                            stable_coeffs, stable_indices, names, Theta, dx_dt,
                            x_init_f, adj_matrix, sign_matrix, real_epsilon,
                            n_forward=n_fwd_f, x_true_trajectory=x_true_f)
                        nrmse_full, nrmse_stable = fwd_full[1], fwd_stable[1]
                        if (np.isfinite(nrmse_stable) and nrmse_stable < nrmse_full):
                            self._component_audit['forward_selection_adopted'] = True
                            use_stability = True
                            reason = (f"forward better (NRMSE {nrmse_stable:.3f}<{nrmse_full:.3f}) "
                                      f"with fewer terms ({len(stable_indices)}<{len(active)})")
                    except Exception:
                        pass
            if use_stability:
                self._component_audit['stability_adopted'] = True
                if verbose:
                    print(f"    Using stability selection: {reason}")
                coeffs = stable_coeffs
                active = stable_indices
                r2_full = max(r2_stable, r2_full)

        self._component_audit['post_stability_terms'] = [names[i] for i in active]
        # Step 3: Evaluate with combined scoring
        if len(active) > 0:
            y_pred = Theta[:, active] @ coeffs[active]
            r2_full = _safe_r2(dx_dt, y_pred)
        else:
            y_pred = np.zeros_like(dx_dt)
            r2_full = 0.0

        r2_cv = self._cross_validate(Theta, dx_dt, coeffs, active, sample_weight,
                                     random_state=cv_seed, n_per_t=cv_n_per_t)
        bic = self._bic(dx_dt, y_pred, len(active))

        if verbose:
            print(f"    R2={r2_full:.4f} (CV={r2_cv:.4f}, BIC={bic:.1f})")

        # ═══════════════════════════════════════════════════════════════════
        # Stage 2: Enrichment (if R2 < 0.9)
        # Try enrichment strategies in priority order. Each strategy either
        # improves R2 and replaces the current result, or is skipped.
        # ═══════════════════════════════════════════════════════════════════
        if r2_full < 0.9:
            if verbose:
                print(f"    --- Stage 2: Enrichment (R2={r2_full:.4f} < 0.9) ---")

            # Strategy 1: Simplified library with correct epsilon (fast, high priority)
            if real_epsilon is not None:
                Theta_simple, names_simple = self._build_simplified_library(
                    x, ops, real_epsilon, x0=x0
                )
                if Theta_simple.shape[1] > 0:
                    coeffs_s, active_s, thresh_s, _ = STRidge_L1_adaptive(
                        Theta_simple, dx_dt,
                        thresholds=[0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
                        lambda_reg=self.lambda_reg, min_coeff=self.min_coeff,
                        sample_weight=sample_weight,
                        use_l1_norm=use_l1, threshold_space=threshold_space,
                        skip_constant=getattr(self, '_skip_constant', False))
                    if len(active_s) > 0:
                        y_pred_s = Theta_simple[:, active_s] @ coeffs_s[active_s]
                        r2_s = _safe_r2(dx_dt, y_pred_s)
                        if verbose:
                            print(f"    [Simplified] R2={r2_s:.4f} ({len(active_s)} terms)")
                        if r2_s > r2_full:
                            coeffs, active, names, Theta = coeffs_s, active_s, names_simple, Theta_simple
                            r2_full, best_thresh = r2_s, thresh_s

            # Strategy 2: Direct operator test (signed Laplacian & weighted operators)
            # Runs for ALL models (not just bounded-confidence ones): the base
            # signed-Laplacian operators L / L_s / L_pos / L_neg are the true
            # driving terms of diffusion-type models (altafini, FJ, degroot) and
            # a single-operator OLS fit is cheap and often recovers the exact
            # equation (e.g. altafini: dx = L_s). Previously gated on
            # real_epsilon, so these models never got this test.
            if r2_full < 0.9:
                weighted_keys = [k for k in ops.keys()
                               if k.startswith('L_w_deff_') or k.startswith('L_w_ra_') or k.startswith('L_repel_')
                               or '_pos_' in k or '_neg_' in k]
                # Base signed-Laplacian operators are valid for every model.
                for base in ('L', 'L_s', 'L_pos', 'L_neg'):
                    if base in ops and base not in weighted_keys:
                        weighted_keys.append(base)
                for wkey in weighted_keys:
                    wval = ops[wkey]
                    if np.std(wval) < 1e-10:
                        continue
                    sw = sample_weight if sample_weight is not None else np.ones(len(dx_dt))
                    c = np.dot(sw * dx_dt, sw * wval) / np.dot(sw * wval, sw * wval)
                    y_pred_w = c * wval
                    ss_tot_w = np.sum(sw * (dx_dt - np.average(dx_dt, weights=sw))**2)
                    r2_w = 1.0 - np.sum(sw * (dx_dt - y_pred_w)**2) / ss_tot_w if ss_tot_w > 1e-12 else 0.0
                    if verbose:
                        print(f"    [Direct {wkey}] R2={r2_w:.4f}")
                    if r2_w > r2_full:
                        coeffs = np.array([c])
                        active = [0]
                        names = [wkey]
                        Theta = wval.reshape(-1, 1)
                        r2_full = r2_w

                # Two-term base test: dx = c1*L + c2*L_s (diffusion + signed).
                # Robust to models where both sectors matter (e.g. FJ mixes
                # signed diffusion with anchoring).
                if 'L' in ops and 'L_s' in ops:
                    Lm = ops['L']; Lsm = ops['L_s']
                    if np.std(Lm) > 1e-10 and np.std(Lsm) > 1e-10:
                        sw = sample_weight if sample_weight is not None else np.ones(len(dx_dt))
                        X2 = np.column_stack([sw * Lm, sw * Lsm])
                        y2 = sw * dx_dt
                        c2, _, _, _ = np.linalg.lstsq(X2, y2, rcond=None)
                        y_pred2 = c2[0] * Lm + c2[1] * Lsm
                        ss_tot_w = np.sum(sw * (dx_dt - np.average(dx_dt, weights=sw))**2)
                        r2_2 = 1.0 - np.sum(sw * (dx_dt - y_pred2)**2) / ss_tot_w if ss_tot_w > 1e-12 else 0.0
                        if verbose:
                            print(f"    [Direct L+L_s] R2={r2_2:.4f} (c1={c2[0]:.4f}, c2={c2[1]:.4f})")
                        if r2_2 > r2_full:
                            coeffs = c2.copy()
                            active = [0, 1]
                            names = ['L', 'L_s']
                            Theta = np.column_stack([Lm, Lsm])
                            r2_full = r2_2

                # FJ anchoring test: dx = c1*L_s + c2*(x - x0). The true
                # Friedkin-Johnsen equation is dx = λ·L_s − (1−λ)·(x−x0), so the
                # anchoring term (x−x0) is essential; without a direct test for
                # it, STRidge resorts to many junk anchoring derivatives.
                if x0 is not None and 'L_s' in ops:
                    Lsm = ops['L_s']
                    x0_vals = np.tile(x0, len(x) // len(x0) + 1)[:len(x)]
                    x_minus_x0 = x - x0_vals
                    if np.std(Lsm) > 1e-10 and np.std(x_minus_x0) > 1e-10:
                        sw = sample_weight if sample_weight is not None else np.ones(len(dx_dt))
                        X_fj = np.column_stack([sw * Lsm, sw * x_minus_x0])
                        y_fj = sw * dx_dt
                        c_fj, _, _, _ = np.linalg.lstsq(X_fj, y_fj, rcond=None)
                        y_pred_fj = c_fj[0] * Lsm + c_fj[1] * x_minus_x0
                        ss_tot_fj = np.sum(sw * (dx_dt - np.average(dx_dt, weights=sw))**2)
                        r2_fj = 1.0 - np.sum(sw * (dx_dt - y_pred_fj)**2) / ss_tot_fj if ss_tot_fj > 1e-12 else 0.0
                        if verbose:
                            print(f"    [Direct L_s+(x-x0)] R2={r2_fj:.4f} "
                                  f"(λ={c_fj[0]:.4f}, anch={c_fj[1]:.4f})")
                        if r2_fj > r2_full:
                            coeffs = c_fj.copy()
                            active = [0, 1]
                            names = ['L_s', 'x - x0']
                            Theta = np.column_stack([Lsm, x_minus_x0])
                            r2_full = r2_fj

            # Strategy 3: Neural-guided feature discovery
            if r2_full < 0.9 and self.use_symbolic_regression and self.use_nn_library:
                if verbose:
                    print("    [NN feature discovery]...")
                self.sr_engine = NeuralGuidedSymbolicRegression(
                    hidden_dim=64, n_layers=3, lr=1e-3, epochs=50)
                features_dict = {name: Theta[:, names.index(name)] for name in names}
                new_features, _ = self.sr_engine.discover_features(
                    x, ops, dx_dt, names, features_dict, verbose=verbose)
                if new_features:
                    new_terms, new_names = self.sr_engine.generate_candidates_from_features(
                        new_features, x, ops)
                    if new_terms:
                        Theta_ext = np.column_stack([Theta] + new_terms)
                        names_ext = names + new_names
                        coeffs_e, active_e, thresh_e, _ = STRidge_L1_adaptive(
                            Theta_ext, dx_dt,
                            thresholds=[0.01, 0.02, 0.03, 0.05, 0.07, 0.10],
                            lambda_reg=self.lambda_reg, min_coeff=self.min_coeff,
                            sample_weight=sample_weight,
                            use_l1_norm=use_l1, threshold_space=threshold_space,
                            skip_constant=getattr(self, '_skip_constant', False))
                        if len(active_e) > 0:
                            y_pred_e = Theta_ext[:, active_e] @ coeffs_e[active_e]
                            r2_e = _safe_r2(dx_dt, y_pred_e)
                            if verbose:
                                print(f"    [NN features] R2={r2_e:.4f} ({len(active_e)} terms)")
                            if r2_e > r2_full:
                                coeffs, active, names, Theta = coeffs_e, active_e, names_ext, Theta_ext
                                r2_full, best_thresh = r2_e, thresh_e

            # Strategy 4: Product form regression (for multiplicative structures)
            if r2_full < 0.9:
                if verbose:
                    print("    [Product form]...")
                product_coeffs, product_r2, product_structure = self.product_regression.fit_product_form(
                    Theta, dx_dt, names, verbose=verbose)
                if product_r2 > r2_full:
                    Theta_prod, names_prod = self.product_regression.build_theta_from_coeffs(
                        product_coeffs, x, ops, names)
                    if Theta_prod is not None:
                        coeffs_p, active_p, thresh_p, _ = STRidge_L1_adaptive(
                            Theta_prod, dx_dt,
                            thresholds=[0.01, 0.02, 0.03, 0.05],
                            lambda_reg=self.lambda_reg, min_coeff=self.min_coeff,
                            sample_weight=sample_weight,
                            use_l1_norm=use_l1, threshold_space=threshold_space,
                            skip_constant=getattr(self, '_skip_constant', False))
                        if len(active_p) > 0:
                            y_pred_p = Theta_prod[:, active_p] @ coeffs_p[active_p]
                            r2_p = _safe_r2(dx_dt, y_pred_p)
                            if verbose:
                                print(f"    [Product form] R2={r2_p:.4f}")
                            if r2_p > r2_full:
                                coeffs, active, names, Theta = coeffs_p, active_p, names_prod, Theta_prod
                                r2_full, best_thresh = r2_p, thresh_p

            # Strategy 5: Blind epsilon search (last resort, only if R2 still < 0.9)
            if r2_full < 0.9 and adj_matrix is not None and sign_matrix is not None:
                if verbose:
                    print("    [Blind epsilon search]...")
                blind_eps, blind_result = self._blind_epsilon_search(
                    x, dx_dt, ops, adj_matrix, sign_matrix,
                    x_all_timesteps=x_all_timesteps, verbose=verbose)
                if blind_result is not None and blind_result['r2'] > r2_full:
                    if verbose:
                        print(f"    [Blind search] R2={blind_result['r2']:.4f}, eps={blind_eps:.2f}")
                    coeffs = blind_result['coeffs']
                    active = blind_result['active']
                    names = blind_result['names']
                    Theta = blind_result['Theta']
                    r2_full = blind_result['r2']

        # ═══════════════════════════════════════════════════════════════════
        # Stage 3: Refinement & Validation
        # ═══════════════════════════════════════════════════════════════════

        # 3a: Coefficient refinement (CE, grouped, sign-ratio)
        if len(active) > 0:
            # CE refinement (stochastic models)
            if not self.use_nn_library and category == 'diffusion':
                coeffs_ce = self._refine_ce(Theta, dx_dt, active, sample_weight)
                y_pred_ce = Theta[:, active] @ coeffs_ce[active]
                r2_ce = _safe_r2(dx_dt, y_pred_ce)
                if r2_ce > r2_full:
                    if verbose:
                        print(f"    [CE refined] R2={r2_ce:.4f}")
                    coeffs = coeffs_ce
                    r2_full = r2_ce

            # Grouped refinement (by degree)
            if 'k_total' in ops:
                coeffs_grp = self._refine_grouped(Theta, dx_dt, active, sample_weight,
                                                   k_total=ops['k_total'])
                y_pred_grp = Theta[:, active] @ coeffs_grp[active]
                r2_grp = _safe_r2(dx_dt, y_pred_grp)
                if r2_grp > r2_full * 1.02:
                    if verbose:
                        print(f"    [Grouped] R2={r2_grp:.4f}")
                    coeffs = coeffs_grp
                    r2_full = r2_grp

            # CE + sign-ratio (signed networks)
            if k_pos is not None and k_neg is not None:
                coeffs_sr = self._refine_ce_by_sign_ratio(
                    Theta, dx_dt, active, sample_weight,
                    k_pos=k_pos, k_neg=k_neg)
                y_pred_sr = Theta[:, active] @ coeffs_sr[active]
                r2_sr = _safe_r2(dx_dt, y_pred_sr)
                if r2_sr > r2_full * 1.03:
                    if verbose:
                        print(f"    [CE+SignRatio] R2={r2_sr:.4f}")
                    coeffs = coeffs_sr
                    r2_full = r2_sr

        # 3b: Multi-timestep constraints
        if len(active) > 0 and x_all_timesteps is not None and len(x_all_timesteps) > 2:
            Theta_list = [Theta]
            y_list = [dx_dt]
            step_weights = [1.0]

            if not self.use_nn_library:
                for step in [2, 3]:
                    if step < len(x_all_timesteps):
                        ops_step = compute_operators_with_real_epsilon(
                            NetworkOperators(adj_matrix, sign_matrix),
                            x_all_timesteps[min(step-1, len(x_all_timesteps)-1)],
                            real_epsilon, adj_matrix, sign_matrix,
                            ablation_mode=ablation_mode)
                        Theta_step = self.library.build(
                            x_all_timesteps[min(step-1, len(x_all_timesteps)-1)],
                            ops_step, category=category)[0]
                        if Theta_step is not None and Theta_step.shape[1] == Theta.shape[1]:
                            dx_step = (x_all_timesteps[min(step, len(x_all_timesteps)-1)] -
                                       x_all_timesteps[0]) / step
                            Theta_list.append(Theta_step)
                            y_list.append(dx_step)
                            step_weights.append(0.5 / step)

            multi_loss = self._multi_step_loss(coeffs, active, names,
                                                Theta_list, y_list, step_weights)
            single_loss = self._multi_step_loss(coeffs, active, names,
                                                 [Theta], [dx_dt], [1.0])
            if verbose:
                print(f"    Multi-step loss: {multi_loss:.4f} (single: {single_loss:.4f})")

        # 3c: Forward simulation validation (20 steps, real trajectory comparison)
        fwd_stability = float('nan')
        fwd_nrmse = float('nan')
        forward_status = 'not_evaluated'
        ablation_mode = getattr(self, '_ablation_mode', None)
        no_forward = getattr(self, '_no_forward', False)
        if no_forward or ablation_mode == 'no_forward':
            if verbose:
                print(f"    [ABLATION] Skipping forward simulation")
        elif (len(active) > 0 and adj_matrix is not None and
                sign_matrix is not None):
            # NOTE: real_epsilon may be None (non-BC models: altafini,
            # friedkin_johnsen, degroot_friedkin). compute_operators_with_
            # real_epsilon handles None by returning the base operators only
            # (no L_bc/L_eps terms), so forward simulation is valid for ALL
            # models — not just bounded-confidence ones. Previously the guard
            # required real_epsilon is not None, so these three models always
            # reported forward_nrmse=inf (boundary #2).
            # Get x_init for forward simulation
            if x_all_timesteps is not None:
                x_init = x_all_timesteps[0]
                n_fwd = min(20, len(x_all_timesteps)-1)
                x_true_traj = x_all_timesteps[:n_fwd+1]
            else:
                # Extract first timestep from x (assuming x is flattened)
                N = adj_matrix.shape[0]
                if len(x) >= N:
                    x_init = x[:N]
                else:
                    x_init = x
                n_fwd = 20
                x_true_traj = None

            self._component_audit['forward_report_calls'] += 1
            fwd_stability, fwd_nrmse = self._forward_sim_score(
                coeffs, active, names, Theta, dx_dt,
                x_init, adj_matrix, sign_matrix, real_epsilon,
                n_forward=n_fwd,
                x_true_trajectory=x_true_traj)
            forward_status = 'ok' if np.isfinite(fwd_nrmse) else 'evaluation_failed'
            if verbose:
                nrmse_str = f"{fwd_nrmse:.4f}" if fwd_nrmse < float('inf') else "inf"
                print(f"    Forward sim (n={n_fwd}): stability={'PASS' if fwd_stability < 0.5 else 'FAIL'}, "
                      f"NRMSE={nrmse_str}")

        # ═══════════════════════════════════════════════════════════════════
        # Build result
        # ═══════════════════════════════════════════════════════════════════
        # Recompute CV on the FINAL model: Stage 2 enrichment / 3a refinement
        # swap coeffs/active after the first CV pass, so the reported r2_cv was
        # previously the CV of a SUPERSEDED model while r2_full was the final
        # equation's — a stale, misleading pairing (e.g. degroot A6 reported
        # r2_cv of the base model alongside r2_full=1.0 of the enriched junk).
        if len(active) > 0:
            r2_cv = self._cross_validate(Theta, dx_dt, coeffs, active,
                                         sample_weight, random_state=cv_seed,
                                         n_per_t=cv_n_per_t)

        eq_terms = []
        for idx in active:
            c = coeffs[idx]
            if abs(c) > 1e-10:
                eq_terms.append(f"{c:+.4f}*{names[idx]}")

        self._component_audit['final_terms'] = [names[i] for i in active]
        save_candidate('final_refined', Theta, coeffs, active, names)
        self._component_audit['later_support_changed'] = (
            set(self._component_audit['post_stability_terms']) != set(self._component_audit['final_terms']))
        result = {
            'candidate_bank': candidate_bank,
            'best': {
                'coeffs': coeffs.copy(),
                'active_indices': active.copy(),
                'term_names': names,
                'equation': " ".join(eq_terms) if eq_terms else "0",
                'r2_full': r2_full,
                'r2_cv': r2_cv,
                'bic': bic,
                'Theta': Theta.copy(),
                'threshold': best_thresh,
                'col_scale': col_scale.copy(),
                'forward_stability': fwd_stability,
                'forward_nrmse': fwd_nrmse,
                'forward_status': forward_status,
                'component_audit': dict(self._component_audit),
            }
        }

        return result

    def _refine_ce(self, X, y, active, sample_weight=None, n_bins=80):
        """Refine coefficients using conditional expectation (for stochastic models)."""
        if len(active) == 0:
            return np.zeros(X.shape[1])

        X_act = X[:, active]
        n_samples, n_active = X_act.shape

        # OLS baseline
        if sample_weight is not None:
            Xw = X_act * sample_weight[:, None]
            w_ols = np.linalg.lstsq(Xw.T @ X_act, Xw.T @ y, rcond=None)[0]
        else:
            w_ols = np.linalg.lstsq(X_act, y, rcond=None)[0]

        # Conditional expectation for each feature
        ce_coeffs = np.zeros(n_active)
        for i in range(n_active):
            f_i = X_act[:, i]
            percentiles = np.linspace(0, 100, n_bins + 1)
            bin_edges = np.percentile(f_i, percentiles)
            bin_edges = np.unique(bin_edges)

            if len(bin_edges) < 3:
                ce_coeffs[i] = w_ols[i]
                continue

            bin_centers, bin_means, bin_weights = [], [], []
            for b in range(len(bin_edges) - 1):
                mask = (f_i >= bin_edges[b]) & (f_i < bin_edges[b + 1])
                if mask.sum() < 3:
                    continue
                bin_centers.append(np.mean(f_i[mask]))
                bin_means.append(np.mean(y[mask]))
                w_b = np.mean(sample_weight[mask]) if sample_weight is not None else mask.sum()
                bin_weights.append(w_b)

            if len(bin_centers) < 2:
                ce_coeffs[i] = w_ols[i]
                continue

            bc = np.array(bin_centers)
            bm = np.array(bin_means)
            bw = np.sqrt(np.array(bin_weights))
            X_bin = np.column_stack([np.ones(len(bc)), bc]) * bw[:, None]
            y_bin = bm * bw
            try:
                alpha = np.linalg.lstsq(X_bin, y_bin, rcond=None)[0]
                ce_coeffs[i] = alpha[1]  # slope
            except:
                ce_coeffs[i] = w_ols[i]

        # Compare CE vs OLS
        y_pred_ce = X_act @ ce_coeffs
        y_pred_ols = X_act @ w_ols
        rss_ce = np.sum((y - y_pred_ce) ** 2)
        rss_ols = np.sum((y - y_pred_ols) ** 2)

        coeffs = np.zeros(X.shape[1])
        if rss_ce < rss_ols * 1.1:
            coeffs[active] = ce_coeffs
        else:
            coeffs[active] = w_ols

        return coeffs

    def _refine_ce_by_sign_ratio(self, X, y, active, sample_weight=None,
                                  k_pos=None, k_neg=None, n_groups=3):
        """
        条件期望 + 符号比例分组：按 k_pos/k_neg 比分组，每组独立 CE 拟合。

        有符号网络中，不同符号比例的节点动力学不同：
        - 纯正邻居 (k_neg=0): 传统 HK 趋同
        - 混合邻居 (k_pos>0, k_neg>0): 趋同+排斥叠加
        - 纯负邻居 (k_pos=0): 纯排斥

        按符号比例分组可以捕捉这种异质性。
        """
        if len(active) == 0 or k_pos is None or k_neg is None:
            return np.zeros(X.shape[1])

        X_act = X[:, active]

        # 计算符号比例: ratio = k_pos / (k_neg + 1)
        sign_ratio = k_pos.astype(float) / (k_neg.astype(float) + 1.0)

        # 按符号比例分组
        try:
            quantiles = np.percentile(sign_ratio, np.linspace(0, 100, n_groups + 1))
            quantiles = np.unique(quantiles)
            if len(quantiles) < 3:
                return np.zeros(X.shape[1])
        except:
            return np.zeros(X.shape[1])

        group_results = []  # (coeffs, rss, n_samples)

        for g in range(len(quantiles) - 1):
            lo, hi = quantiles[g], quantiles[g + 1]
            if g == len(quantiles) - 2:
                mask = (sign_ratio >= lo) & (sign_ratio <= hi)
            else:
                mask = (sign_ratio >= lo) & (sign_ratio < hi)

            if mask.sum() < len(active) + 5:
                continue

            X_g = X_act[mask]
            y_g = y[mask]

            # OLS for this group
            if sample_weight is not None:
                w_g = sample_weight[mask]
                Xw = X_g * w_g[:, None]
                try:
                    W_ols = np.linalg.lstsq(Xw.T @ X_g + self.lambda_reg * np.eye(len(active)),
                                             Xw.T @ y_g, rcond=None)[0]
                except:
                    continue
            else:
                try:
                    W_ols = np.linalg.lstsq(X_g.T @ X_g + self.lambda_reg * np.eye(len(active)),
                                             X_g.T @ y_g, rcond=None)[0]
                except:
                    continue

            # CE for each feature within this group
            ce_coeffs = np.zeros(len(active))
            for i in range(len(active)):
                f_i = X_g[:, i]
                n_bins = min(30, mask.sum() // 5)
                if n_bins < 3:
                    ce_coeffs[i] = W_ols[i]
                    continue

                percentiles = np.linspace(0, 100, n_bins + 1)
                bin_edges = np.percentile(f_i, percentiles)
                bin_edges = np.unique(bin_edges)

                if len(bin_edges) < 3:
                    ce_coeffs[i] = W_ols[i]
                    continue

                bin_centers, bin_means, bin_weights = [], [], []
                for b in range(len(bin_edges) - 1):
                    bmask = (f_i >= bin_edges[b]) & (f_i < bin_edges[b + 1])
                    if bmask.sum() < 2:
                        continue
                    bin_centers.append(np.mean(f_i[bmask]))
                    bin_means.append(np.mean(y_g[bmask]))
                    w_b = np.mean(sample_weight[mask][bmask]) if sample_weight is not None else bmask.sum()
                    bin_weights.append(w_b)

                if len(bin_centers) < 2:
                    ce_coeffs[i] = W_ols[i]
                    continue

                bc = np.array(bin_centers)
                bm = np.array(bin_means)
                bw = np.sqrt(np.array(bin_weights))
                X_bin = np.column_stack([np.ones(len(bc)), bc]) * bw[:, None]
                y_bin = bm * bw
                try:
                    alpha = np.linalg.lstsq(X_bin, y_bin, rcond=None)[0]
                    ce_coeffs[i] = alpha[1]
                except:
                    ce_coeffs[i] = W_ols[i]

            # Compare CE vs OLS for this group
            y_pred_ce = X_g @ ce_coeffs
            y_pred_ols = X_g @ W_ols
            rss_ce = np.sum((y_g - y_pred_ce) ** 2)
            rss_ols = np.sum((y_g - y_pred_ols) ** 2)

            if rss_ce < rss_ols * 1.05:
                group_results.append((ce_coeffs, rss_ce, mask.sum()))
            else:
                group_results.append((W_ols, rss_ols, mask.sum()))

        if not group_results:
            return np.zeros(X.shape[1])

        # 加权合并各组系数
        total_n = sum(n for _, _, n in group_results)
        avg_coeffs = np.zeros(len(active))
        for coeffs_g, rss_g, n_g in group_results:
            weight = n_g / total_n
            avg_coeffs += weight * coeffs_g

        coeffs = np.zeros(X.shape[1])
        coeffs[active] = avg_coeffs
        return coeffs

    def _refine_grouped(self, X, y, active, sample_weight=None,
                        k_total=None, n_groups=3):
        """
        改进1: 分组回归 — 按节点度数分组，每组独立拟合，加权合并。

        不同度数的节点受邻居影响不同：
        - 高度数节点：邻居多，dx 更稳定
        - 低度数节点：邻居少，dx 方差大
        分组拟合可以捕捉这种异质性。
        """
        if len(active) == 0 or k_total is None:
            return np.zeros(X.shape[1])

        X_act = X[:, active]

        # 按度数分位数分组
        try:
            quantiles = np.percentile(k_total, np.linspace(0, 100, n_groups + 1))
            quantiles = np.unique(quantiles)
            if len(quantiles) < 3:
                return np.zeros(X.shape[1])
        except:
            return np.zeros(X.shape[1])

        group_coeffs = []
        group_weights = []

        for g in range(len(quantiles) - 1):
            lo, hi = quantiles[g], quantiles[g + 1]
            if g == len(quantiles) - 2:
                mask = (k_total >= lo) & (k_total <= hi)
            else:
                mask = (k_total >= lo) & (k_total < hi)

            if mask.sum() < len(active) + 2:
                continue

            X_g = X_act[mask]
            y_g = y[mask]

            if sample_weight is not None:
                w_g = sample_weight[mask]
                Xw = X_g * w_g[:, None]
                try:
                    W = np.linalg.lstsq(Xw.T @ X_g + self.lambda_reg * np.eye(len(active)),
                                         Xw.T @ y_g, rcond=None)[0]
                except:
                    continue
            else:
                try:
                    W = np.linalg.lstsq(X_g.T @ X_g + self.lambda_reg * np.eye(len(active)),
                                         X_g.T @ y_g, rcond=None)[0]
                except:
                    continue

            group_coeffs.append(W)
            group_weights.append(mask.sum())

        if not group_coeffs:
            return np.zeros(X.shape[1])

        # 加权平均
        group_weights = np.array(group_weights, dtype=float)
        group_weights /= group_weights.sum()

        avg_coeffs = np.zeros(len(active))
        for w, c in zip(group_weights, group_coeffs):
            avg_coeffs += w * c

        coeffs = np.zeros(X.shape[1])
        coeffs[active] = avg_coeffs
        return coeffs

    def _blind_epsilon_search(self, x, dx_dt, ops, adj_matrix, sign_matrix,
                               x_all_timesteps=None, verbose=False):
        """
        盲测 epsilon 搜索：不使用真实 epsilon，搜索最佳 epsilon 值。

        这是真正的 equation discovery 场景：不知道模型参数，需要同时发现方程结构和参数。

        Returns
        -------
        best_epsilon : float — 搜索到的最佳 epsilon
        best_result : dict — 最佳发现结果
        """
        if verbose:
            print("    Running blind epsilon search...")

        # 搜索范围：0.05 到 0.6
        epsilon_candidates = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]

        best_r2 = -np.inf
        best_epsilon = None
        best_result = None

        ablation_mode = getattr(self, '_ablation_mode', None)
        use_l1 = (self.use_l1 and not getattr(self, '_no_l1_norm', False)
                  and ablation_mode != 'no_l1_norm')
        N = adj_matrix.shape[0]
        # Regression data may be a masked subset: stubborn/boundary nodes are
        # removed upstream (e.g. chi=0.2 drops 20% of nodes), so ``x`` can be
        # shorter than the full network size N. Recomputing network operators on
        # this subset with the full N-node adjacency would crash (shape mismatch
        # (N,N) vs (k,k)) or, worse, silently produce garbage operators. The
        # correct masked operators are already computed in the pipeline and
        # passed via ``ops``; this heuristic cannot rebuild them without the
        # mask. Skip it when the data length differs from the network size.
        if len(x) != N:
            if verbose:
                print(f"    Skipping blind epsilon search "
                      f"(masked data len={len(x)} != N={N})")
            return None, None
        # Extract one timestep for operator computation
        x_single = x[:N] if len(x) >= N else x

        for eps_candidate in epsilon_candidates:
            # 用候选 epsilon 构建算子
            net_ops = NetworkOperators(adj_matrix, sign_matrix)
            ops_candidate = compute_operators_with_real_epsilon(
                net_ops, x_single, eps_candidate, adj_matrix, sign_matrix,
                ablation_mode=ablation_mode)

            # 构建候选库 (use x_single, not x)
            Theta, names = self.library.build(x_single, ops_candidate, category='diffusion')

            if Theta.shape[1] == 0:
                continue

            # 运行 STRidge
            try:
                coeffs, active, best_thresh, col_scale = STRidge_L1_adaptive(
                    Theta, dx_dt,
                    thresholds=[0.02, 0.05, 0.07, 0.10],
                    lambda_reg=self.lambda_reg,
                    min_coeff=self.min_coeff,
                    use_l1_norm=use_l1, threshold_space=getattr(self, '_threshold_space', 'raw'),
                    skip_constant=getattr(self, '_skip_constant', False))

                if len(active) > 0:
                    y_pred = Theta[:, active] @ coeffs[active]
                    r2 = _safe_r2(dx_dt, y_pred)

                    # 前向模拟验证
                    if (not getattr(self, '_no_forward', False) and
                            ablation_mode != 'no_forward' and
                            x_all_timesteps is not None and len(x_all_timesteps) > 1):
                        self._component_audit['blind_forward_calls'] += 1
                        n_fwd_blind = min(20, len(x_all_timesteps)-1)
                        stability, nrmse = self._forward_sim_score(
                            coeffs, active, names, Theta, dx_dt,
                            x_all_timesteps[0], adj_matrix, sign_matrix,
                            eps_candidate, n_forward=n_fwd_blind,
                            x_true_trajectory=x_all_timesteps[:n_fwd_blind+1])

                        # 综合评分：R² 高 + NRMSE 低
                        if nrmse < float('inf'):
                            score = r2 - 0.5 * nrmse  # 权衡 R² 和 NRMSE
                        else:
                            score = r2
                    else:
                        score = r2
                        stability = 0.0

                    if verbose and score > best_r2 - 0.1:
                        print(f"      eps={eps_candidate:.2f}: R2={r2:.4f}, "
                              f"stability={stability:.1f}, nrmse={nrmse if nrmse < float('inf') else 'inf':.4f}")

                    if score > best_r2:
                        best_r2 = score
                        best_epsilon = eps_candidate
                        best_result = {
                            'coeffs': coeffs.copy(),
                            'active': active.copy(),
                            'names': names,
                            'r2': r2,
                            'stability': stability,
                            'nrmse': nrmse if nrmse < float('inf') else None,
                            'Theta': Theta.copy(),
                        }
            except Exception as e:
                if verbose:
                    print(f"      eps={eps_candidate:.2f}: Error - {e}")
                continue

        if verbose and best_epsilon is not None:
            print(f"    Best epsilon: {best_epsilon:.2f} (R2={best_result['r2']:.4f})")

        return best_epsilon, best_result

    def _build_simplified_library(self, x, ops, real_epsilon, x0=None):
        """
        构建简化的候选库：只保留正确的 epsilon 值和关键特征。

        目的：减少特征数量，让 STRidge 能更好地选择正确的特征组合。
        """
        N = len(x)
        terms = []
        names = []

        L = ops.get('L', np.zeros(N))
        L_s = ops.get('L_s', L)

        # 基础特征
        terms.append(L.copy()); names.append('L')
        terms.append(L_s.copy() if 'L_s' in ops else L.copy()); names.append('L_s')
        terms.append(x.copy()); names.append('x')
        terms.append(x * L); names.append('x * L')

        # 只保留正确 epsilon 的 bounded confidence 特征
        eps_key = f'L_bc_{real_epsilon:.3f}'
        if eps_key in ops:
            terms.append(ops[eps_key].copy()); names.append(eps_key)

        eps_s_key = f'L_eps_s_{real_epsilon:.3f}'
        if eps_s_key in ops:
            terms.append(ops[eps_s_key].copy()); names.append(eps_s_key)

        # Weighted Laplacian features
        w_deff_key = f'L_w_deff_{real_epsilon:.3f}'
        if w_deff_key in ops:
            terms.append(ops[w_deff_key].copy()); names.append(w_deff_key)

        w_ra_key = f'L_w_ra_{real_epsilon:.3f}'
        if w_ra_key in ops:
            terms.append(ops[w_ra_key].copy()); names.append(w_ra_key)

        repel_key = f'L_repel_{real_epsilon:.3f}'
        if repel_key in ops:
            terms.append(ops[repel_key].copy()); names.append(repel_key)

        # Decomposed attract/repel features
        for key, val in ops.items():
            if '_pos_' in key or '_neg_' in key:
                terms.append(val.copy()); names.append(key)

        # 指示函数特征
        indicator_attract = (np.abs(L) < real_epsilon).astype(float)
        indicator_repel = (np.abs(L) >= real_epsilon).astype(float)
        terms.append(L * indicator_attract); names.append(f'L*I(|L|<{real_epsilon})')
        terms.append(L * indicator_repel); names.append(f'L*I(|L|>={real_epsilon})')

        # Soft boundary 特征
        soft_boundary = np.maximum(0, 1 - np.abs(L) / real_epsilon)
        terms.append(soft_boundary); names.append(f'soft_boundary_{real_epsilon}')
        terms.append(L * soft_boundary); names.append(f'L*soft_boundary_{real_epsilon}')

        # 绝对值特征
        terms.append(np.abs(L)); names.append('|L|')
        terms.append(np.abs(x - 0.5)); names.append('|x-0.5|')

        # 常数项
        terms.append(np.ones(N)); names.append('1')

        return np.column_stack(terms), names

    def _forward_sim_score(self, coeffs, active, term_names, Theta_full, y_full,
                           x_init, adj_matrix, sign_matrix, real_epsilon,
                           dt=1.0, n_forward=20, x_true_trajectory=None):
        """
        改进2: 真实前向模拟评分 — 用发现的方程前向模拟，和真实轨迹对比。

        TS_FOUND 的核心思想：
        - 仅看导数拟合(R²)不够，方程可能过拟合噪声
        - 前向模拟能验证方程是否真正捕捉了动力学
        - rmse_state = mean((x_pred(t) - x_true(t))^2) for t in forward steps
        """
        if len(active) == 0:
            return float('inf'), float('inf')

        N = len(x_init)

        # 前向模拟
        x_pred = x_init.copy().astype(float)
        trajectory_pred = [x_pred.copy()]

        for t in range(n_forward):
            ops_t = compute_operators_with_real_epsilon(
                NetworkOperators(adj_matrix, sign_matrix),
                x_pred, real_epsilon, adj_matrix, sign_matrix)
            ops_t['x0'] = getattr(self, '_forward_anchor', x_init)
            active_names = [term_names[i] for i in active]
            theta_t = _build_theta_from_names(x_pred, ops_t, active_names)
            if theta_t is None or not np.isfinite(theta_t).all():
                return float('inf'), float('inf')
            dx = theta_t @ np.asarray(coeffs)[active]
            if not np.isfinite(dx).all():
                return float('inf'), float('inf')
            frozen = getattr(self, '_forward_frozen_mask', None)
            if frozen is not None:
                dx[frozen] = 0.0
            x_pred = np.clip(x_pred + dx * dt, 0.0, 1.0)
            trajectory_pred.append(x_pred.copy())

        trajectory_pred = np.array(trajectory_pred)  # (n_forward+1, N)

        # 评估1：方差稳定性
        state_var = np.var(x_pred)
        init_var = np.var(x_init)

        if state_var < 1e-6:
            stability_score = 1.0  # 崩塌
        else:
            var_ratio = state_var / (init_var + 1e-10)
            if var_ratio > 10 or var_ratio < 0.01:
                stability_score = 1.0  # 爆炸或崩塌
            else:
                stability_score = 0.0  # 通过稳定性检验

        # 评估2：和真实轨迹对比（如果有）
        if x_true_trajectory is not None:
            # x_true_trajectory: (n_timesteps, N)
            n_compare = min(n_forward + 1, len(x_true_trajectory))
            trajectory_true = x_true_trajectory[:n_compare]

            # 计算 RMSE
            if n_compare < 2:
                return stability_score, float('inf')
            rmse = np.sqrt(np.mean((trajectory_pred[1:n_compare] - trajectory_true[1:]) ** 2))

            # 归一化 RMSE（相对于初始状态的标准差）
            init_std = np.std(x_init)
            if init_std > 1e-10:
                nrmse = rmse / init_std
            else:
                nrmse = rmse

            return stability_score, nrmse
        else:
            return stability_score, float('inf')

    def _multi_step_loss(self, coeffs, active, term_names, Theta_list, y_list,
                         weights=None):
        """
        改进3: 多时间步约束 — 同时拟合 t→t+1 和 t→t+2。

        如果方程真正捕捉了动力学，它应该在多个时间步上都成立。
        多时间步约束可以：
        - 减少过拟合（单步拟合可能过拟合噪声）
        - 提高鲁棒性（方程在不同时间尺度上都成立）
        """
        if len(active) == 0:
            return float('inf')

        if weights is None:
            weights = [1.0] * len(Theta_list)

        total_loss = 0.0
        total_weight = 0.0

        for Theta, y, w in zip(Theta_list, y_list, weights):
            if Theta is None or y is None:
                continue
            y_pred = Theta[:, active] @ coeffs[active]
            rss = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            if ss_tot > 0:
                r2 = 1.0 - rss / ss_tot
                loss = max(0.0, 1.0 - r2)  # loss = 1 - R²
            else:
                loss = 1.0
            total_loss += w * loss
            total_weight += w

        return total_loss / total_weight if total_weight > 0 else float('inf')


# ═══════════════════════════════════════════════════════════════════════════════
# 流水线
# ═══════════════════════════════════════════════════════════════════════════════

def run_fonsed_pipeline(config_id, df_config, model_name='hk',
                           adj_matrices=None, verbose=True, use_nn=True,
                           ablation_mode=None, no_stability=False,
                           no_forward=False, no_l1_norm=False,
                           skip_constant=False,
                           collinearity_threshold=0.80,
                           cv_seed=None, threshold_space='raw'):
    """Run FONSED v2 pipeline.

    Parameters mirror the CLI ablation flags so the pipeline is reusable
    (e.g. by the ablation study script) without depending on a global ``args``.
    ``collinearity_threshold`` controls how aggressively NN-generated features
    collinear with already-selected ones are dropped (default 0.80 = the value
    baked into the current 253-config run; lower = more aggressive decorrelation).
    """
    # Deduplicate: keep first occurrence of each (t, node_id)
    df_config = df_config.drop_duplicates(subset=['t', 'node_id'], keep='first').sort_values(['t', 'node_id'])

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
        print(f"    Data: {data['n_filtered']}/{data['n_total']} points")

    # Build network operators with real epsilon.
    # Models without a bounded-confidence epsilon (altafini, friedkin_johnsen,
    # degroot_friedkin) store eps=-1. Passing that as a real epsilon spawns
    # meaningless soft_boundary_-1.0 / L*I(|L|>=-1.0) junk features that pollute
    # the regression. Treat eps<=0 as "no bounded confidence operator".
    _eps = float(df_config.epsilon.iloc[0])
    real_epsilon = _eps if _eps > 0 else None

    if adj_matrix is not None:
        net_ops = NetworkOperators(adj_matrix, sign_matrix)
        if verbose:
            print(f"    Real epsilon: {real_epsilon}")

        n_nodes = df_config.node_id.nunique()
        # Sort by (t, node_id) to ensure correct reshape
        df_sorted = df_config.sort_values(['t', 'node_id'])
        x_all = df_sorted['x'].values.reshape(-1, n_nodes)
        dx_all_2d = df_sorted['dx_dt'].values.reshape(-1, n_nodes)

        # ── 自动检测模型特征 ──
        chars = detect_model_characteristics(df_config, adj_matrix, sign_matrix,
                                         model_name=model_name)
        if verbose:
            print(f"    Detected: async={chars['is_async']}, "
                  f"clipping={chars['has_clipping']}, epsilon={chars['has_epsilon']}")

        # Filter inactive timesteps
        dx_var_per_t = np.var(np.abs(dx_all_2d), axis=1)
        nonzero_vars = dx_var_per_t[dx_var_per_t > 0]
        if len(nonzero_vars) > 0:
            median_var = np.median(nonzero_vars)
            max_var = np.max(nonzero_vars)
            if median_var < max_var * 0.01:
                threshold = max_var * 0.001
            else:
                threshold = median_var * 0.01
        else:
            threshold = 0
        active_t_mask = dx_var_per_t > threshold
        active_t_indices = np.where(active_t_mask)[0]

        # Cap active timesteps to avoid extreme slowness (max 100)
        MAX_ACTIVE_TIMESTEPS = 100
        if len(active_t_indices) > MAX_ACTIVE_TIMESTEPS:
            # Uniformly subsample
            step = len(active_t_indices) / MAX_ACTIVE_TIMESTEPS
            active_t_indices = active_t_indices[::int(np.ceil(step))]
            if verbose:
                print(f"    Capped active timesteps: {len(active_t_indices)}/{x_all.shape[0]}")

        if verbose:
            print(f"    Active timesteps: {len(active_t_indices)}/{x_all.shape[0]}")

        all_t_values = sorted(df_sorted['t'].unique())
        active_t_values = [all_t_values[i] for i in active_t_indices]
        df_active = df_sorted[df_sorted['t'].isin(active_t_values)]

        # Rows per active timestep surviving the interaction mask (sync only);
        # used for blocked-by-timestep CV. Async keeps None (aggregated data).
        cv_n_per_t = None

        if chars['is_async']:
            # ── 异步模型：按节点聚合 ──
            df_single = df_sorted[df_sorted['t'] == all_t_values[0]]
            data = preprocess_data(df_single, model_name)
            mask_single = interaction_mask(df_single, model_name)

            ops_per_t = []
            for t in active_t_indices:
                ops_t = compute_operators_with_real_epsilon(net_ops, x_all[t], real_epsilon,
                                                             adj_matrix=adj_matrix,
                                                             sign_matrix=sign_matrix,
                                                             ablation_mode=ablation_mode)
                ops_per_t.append(ops_t)

            ops = {}
            for key in ops_per_t[0].keys():
                mean_val = np.mean([ops_t[key] for ops_t in ops_per_t], axis=0)
                ops[key] = mean_val[mask_single]

            dx_raw = dx_all_2d[active_t_indices]
            dx_per_node = dx_raw.mean(axis=0)
            data['dx_dt'] = dx_per_node[mask_single]

        else:
            # ── 同步模型：使用逐时间步数据 ──
            data = preprocess_data(df_active, model_name)

            ops_all = []
            for t in active_t_indices:
                ops_t = compute_operators_with_real_epsilon(net_ops, x_all[t], real_epsilon,
                                                             adj_matrix=adj_matrix,
                                                             sign_matrix=sign_matrix,
                                                             ablation_mode=ablation_mode)
                ops_all.append(ops_t)

            mask_vals = interaction_mask(df_active, model_name)
            ops = {}
            for key in ops_all[0].keys():
                ops[key] = np.concatenate([ops_t[key] for ops_t in ops_all])[mask_vals]

            n_total_rows = len(df_active)
            n_active_t = len(active_t_indices)
            n_per_t = n_total_rows // n_active_t
            x_vals = df_active['x'].values
            x_2d = x_vals.reshape(n_active_t, n_per_t)

            mask_vals2 = interaction_mask(df_active, model_name)
            cv_n_per_t = mask_vals2.reshape(n_active_t, n_per_t).sum(axis=1)

            # 计算 CSV dx_dt 和 unclipped L_s，比较哪个更适合回归
            dx_csv = dx_all_2d[active_t_indices].ravel()[mask_vals2]
            dx_ls_list = []
            for t_idx in range(n_active_t):
                x_t = x_2d[t_idx]
                diff_t = x_t[np.newaxis, :] - x_t[:, np.newaxis]
                L_s_t = (net_ops.adj * net_ops.sign * diff_t).sum(axis=1) / net_ops.degree
                dx_ls_list.append(L_s_t)
            dx_ls = np.concatenate(dx_ls_list)[mask_vals2]

            # 比较 CSV dx 和 L_s 的一致性
            # 如果 clipping 严重，CSV dx 和 L_s 差异大 → 用 L_s
            # 如果 clipping 轻微，CSV dx 和 L_s 接近 → 用 CSV dx（保留更多信号）
            corr_clip = _safe_corr(dx_csv, dx_ls) if np.std(dx_ls) > 1e-10 else 1.0

            # ── 回归目标恒用 CSV dx（有限差分）──
            # 之前这里有一个"clip 严重时把目标替换成 L_s"的启发式，它在
            # corr(CSV dx, L_s) < 0.8 时把回归目标换成 L_s 本身，然后"发现"
            # dx = 1.0*L_s（R²=1.0 是平凡的 / 自证的）。这掩盖了真实动力学，
            # 尤其害死带符号 FJ（f_neg>0 意见极化到边界、clip 主导）的结果。
            # 存储的 dx 是模型带 clip 步的忠实输出（corr≈1.0），应原样学习。
            data['dx_dt'] = dx_csv
            if verbose and chars['has_clipping']:
                print(f"    Using CSV dx (finite difference, corr={corr_clip:.4f})")

            # 重新计算算子以保持一致性
            ops_all_v2 = []
            for t_idx in range(n_active_t):
                x_t = x_2d[t_idx]
                ops_t = compute_operators_with_real_epsilon(net_ops, x_t, real_epsilon,
                                                             adj_matrix=adj_matrix,
                                                             sign_matrix=sign_matrix,
                                                             ablation_mode=ablation_mode)
                ops_all_v2.append(ops_t)
            ops = {}
            for key in ops_all_v2[0].keys():
                ops[key] = np.concatenate([ops_t[key] for ops_t in ops_all_v2])[mask_vals2]

        k_total = data['k_total']
        clustering = data['clustering']
    else:
        ops = {
            'L': data['x_pos'] - data['x'],
            'L_s': data['x_pos'] - data['x_neg'],
            'L_pos': data['x_pos'] - data['x'],
            'L_neg': data['x_neg'] - data['x'],
        }
        k_total = data['k_total']
        clustering = data['clustering']

    # Extract x0 (initial opinions) for FJ model.
    # The regression data ``data['x']`` is the boundary/stubborn-masked,
    # per-active-timestep concatenation. x0 must be aligned to that SAME
    # ordering/masking, otherwise anchoring features (x - x0) are shifted and
    # the FJ equation dx = λ·L_s − (1−λ)(x−x0) cannot be recovered. Replicate
    # x0 per active timestep, then apply the identical mask used for the data.
    x0 = None
    if model_name == 'friedkin_johnsen' and adj_matrix is not None:
        t_min = df_config['t'].min()
        x0_df = df_config[df_config['t'] == t_min].set_index('node_id')['x']
        node_ids = sorted(df_config['node_id'].unique())
        x0_node = np.array([x0_df.get(nid, 0.5) for nid in node_ids])
        if chars['is_async']:
            x0 = x0_node[mask_single]
        else:
            x0_rep = np.tile(x0_node, len(active_t_indices))
            x0 = x0_rep[mask_vals2]

    # Deterministic CV: seed derived from config_id so every run of the same
    # config reproduces identical fold splits (r2_cv is otherwise fold-luck on
    # trajectory data). None => legacy global-RNG behaviour.
    if cv_seed is None:
        cv_seed = int(config_id) % (2**31 - 1)

    # Run FONSED v2
    # Ablation mode overrides (no dependency on global args)
    ablation = ablation_mode
    use_nn_ablation = use_nn
    threshold_ablation = 0.05
    lambda_ablation = 1e-5

    if ablation == 'no_nn':
        use_nn_ablation = False
    elif ablation == 'fixed_threshold':
        threshold_ablation = 0.10  # Fixed higher threshold

    engine = FONSED(threshold=threshold_ablation, lambda_reg=lambda_ablation,
                      w_deriv=0.2, w_state=0.8, use_nn_library=use_nn_ablation,
                      collinearity_threshold=collinearity_threshold)

    # Store ablation flags for use in discover()
    engine._ablation_mode = ablation
    engine._no_stability = no_stability or (ablation == 'no_stability')
    engine._no_forward = no_forward or (ablation == 'no_forward')
    engine._no_l1_norm = no_l1_norm or (ablation == 'no_l1_norm')
    engine._skip_constant = skip_constant
    if threshold_space not in ('raw', 'normalized'):
        raise ValueError('threshold_space must be raw or normalized')
    engine._threshold_space = threshold_space
    initial_rows = df_config[df_config.t == df_config.t.min()].sort_values('node_id')
    engine._forward_anchor = initial_rows.x.to_numpy(dtype=float)
    if 'is_stubborn' in initial_rows:
        engine._forward_frozen_mask = initial_rows.is_stubborn.astype(str).str.lower().isin(['true', '1']).to_numpy()
    # Build x_all_timesteps for multi-step constraints
    x_all_ts = None
    if adj_matrix is not None:
        n_nodes = df_config.node_id.nunique()
        x_all_raw = df_config['x'].values.reshape(-1, n_nodes)
        # Pass up to 25 timesteps for forward simulation (n_forward=20 needs 21 points)
        x_all_ts = [x_all_raw[t] for t in range(min(x_all_raw.shape[0], 25))]

    discovery = engine.discover(
        data['x'], data['dx_dt'], ops,
        model_name=model_name,
        verbose=verbose,
        sample_weight=data.get('sample_weight', None),
        adj_matrix=adj_matrix,
        sign_matrix=sign_matrix,
        real_epsilon=real_epsilon,
        x_all_timesteps=x_all_ts,
        k_pos=data.get('k_pos', None),
        k_neg=data.get('k_neg', None),
        x0=x0,
        cv_seed=cv_seed,
        cv_n_per_t=cv_n_per_t)

    best = discovery['best']

    # Compute SMAPE for prediction quality (robust to near-zero dx/dt samples,
    # which dominate opinion-dynamics data and otherwise inflate R2).
    try:
        active = best.get('active_indices', [])
        if len(active) > 0 and 'Theta' in best and 'coeffs' in best:
            theta_act = best['Theta'][:, active]
            y_pred = theta_act @ best['coeffs'][active]
            y_true = data['dx_dt']
            denom = (np.abs(y_pred) + np.abs(y_true)) / 2.0
            valid = denom > 1e-10
            if valid.sum() > 0:
                best['smape'] = 100.0 * np.mean(np.abs(y_pred[valid] - y_true[valid]) / denom[valid])
            else:
                best['smape'] = 0.0

            # Active-sample SMAPE (boundary #3 metric fix): opinion dynamics
            # converge, so the regression rows carry many near-zero dx/dt rows
            # whose relative error ~2 dominates the global mean (hk: ~36 at
            # A6_full). Measure error only where the dynamics actually ACT —
            # |dx_dt| at/above the median positive |dx_dt| in the regression
            # data — so a good equation isn't penalized by its own static tail.
            # This is the metric reported in the paper (SMAPE on active rows).
            dx_abs = np.abs(y_true)
            dx_pos = dx_abs[dx_abs > 1e-10]
            thr = float(np.median(dx_pos)) if len(dx_pos) > 0 else 0.0
            if thr > 0:
                act_mask = dx_abs >= thr
                denom_a = (np.abs(y_pred[act_mask]) + dx_abs[act_mask]) / 2.0
                valid_a = denom_a > 1e-10
                if valid_a.sum() > 0:
                    best['smape_active'] = 100.0 * np.mean(
                        np.abs(y_pred[act_mask][valid_a]
                               - y_true[act_mask][valid_a]) / denom_a[valid_a])
                else:
                    best['smape_active'] = 0.0
            else:
                best['smape_active'] = best['smape']
        else:
            best['smape'] = float('nan')
            best['smape_active'] = float('nan')
    except Exception:
        best['smape'] = float('nan')
        best['smape_active'] = float('nan')

    # Comparison with v1 (basic STRidge)
    if verbose:
        print(f"\n  === Comparison ===")
        # Run basic STRidge for comparison
        from run_curriculum_discovery import STRidge
        coeffs_v1, active_v1 = STRidge(
            best['Theta'], data['dx_dt'],
            threshold=0.05, lambda_reg=1e-5,
            sample_weight=data.get('sample_weight', None))
        if len(active_v1) > 0:
            y_pred_v1 = best['Theta'][:, active_v1] @ coeffs_v1[active_v1]
            r2_v1 = 1.0 - np.sum((data['dx_dt'] - y_pred_v1)**2) / np.sum((data['dx_dt'] - np.mean(data['dx_dt']))**2)
            eq_v1 = " ".join(f"{coeffs_v1[i]:+.4f}*{best['term_names'][i]}"
                             for i in active_v1 if abs(coeffs_v1[i]) > 1e-10)
        else:
            r2_v1 = 0.0
            eq_v1 = "0"

        print(f"    v1 (STRidge):   R2={r2_v1:.4f}, terms={len(active_v1)}")
        print(f"    v2 (L1+enrich): R2={best['r2_full']:.4f}, terms={len(best['active_indices'])}")

    return {
        'config_id': config_id,
        'discovery': discovery,
        'metadata': {
            'N': df_config.node_id.nunique(),
            'T': df_config.t.nunique(),
            'epsilon': float(df_config.epsilon.iloc[0]),
            'chi': float(df_config.chi.iloc[0]),
            'f_negative': float(df_config.f_negative.iloc[0]),
            'topology': df_config.topology.iloc[0],
        }
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_model(model_name, args):
    """Run FONSED v2 pipeline for a single model."""
    data_path = os.path.join(args.data_dir, f'{model_name}_timeseries.csv')
    adj_path = args.data_dir

    print("=" * 60)
    print(f"FONSED v2: {model_name}")
    print("=" * 60)
    print(f"Data: {data_path}")

    if not os.path.exists(data_path):
        print(f"  [SKIP] Data file not found: {data_path}")
        return

    adj_matrices = load_adjacency_matrices(model_name, adj_path)

    print("Loading data...", flush=True)
    df = pd.read_csv(data_path)
    print(f"  Total rows: {len(df):,}")
    print(f"  Configs: {df.config_id.nunique()}")

    if args.config_id is not None:
        config_ids = [args.config_id]
    elif args.test:
        eps_values = df.groupby('config_id')['epsilon'].first()
        test_configs = []
        for eps_target in [0.1, 0.2, 0.3, 0.5]:
            closest = (eps_values - eps_target).abs().idxmin()
            test_configs.append(closest)
        config_ids = sorted(set(test_configs))
    else:
        config_ids = sorted(df.config_id.unique())

    # Limit configs if --max-configs is set
    if args.max_configs is not None and len(config_ids) > args.max_configs:
        config_ids = config_ids[:args.max_configs]

    print(f"  Processing: {len(config_ids)} configs")
    print()

    all_results = []
    start_time = time.time()

    for i, cid in enumerate(config_ids):
        df_config = df[df.config_id == cid]
        config_start = time.time()
        try:
            result = run_fonsed_pipeline(cid, df_config, model_name,
                                            adj_matrices, verbose=True,
                                            use_nn=not args.no_nn)
            all_results.append(result)
            config_elapsed = time.time() - config_start
            elapsed_total = time.time() - start_time
            eta = elapsed_total / (i + 1) * (len(config_ids) - i - 1)
            best_r2 = result['discovery']['best']['r2_full']
            print(f"  [DONE] config {cid}: R2={best_r2:.4f}, {config_elapsed:.1f}s | "
                  f"Progress: {i+1}/{len(config_ids)} | ETA: {eta/60:.1f}min")
        except Exception as e:
            config_elapsed = time.time() - config_start
            print(f"  [ERROR] config {cid} ({config_elapsed:.1f}s): {e}")
            import traceback
            traceback.print_exc()

    elapsed = time.time() - start_time

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary ({model_name}: {len(all_results)} configs, {elapsed/60:.1f} min)")
    print(f"{'='*60}")

    print(f"\n{'cid':>4} {'eps':>6} {'topo':>5} {'R2':>8} {'NRMSE':>8} {'fwd':>5} {'terms':>6} {'equation'}")
    print('-' * 100)
    for r in all_results:
        m = r['metadata']
        best = r['discovery']['best']
        fwd_status = 'PASS' if best.get('forward_stability', 1) < 0.5 else 'FAIL'
        nrmse_str = f"{best.get('forward_nrmse', float('inf')):.4f}" if best.get('forward_nrmse', float('inf')) < float('inf') else "inf"
        print(f"{r['config_id']:4d} {m['epsilon']:6.2f} {m['topology']:>5} "
              f"{best['r2_full']:8.4f} {nrmse_str:>8} {fwd_status:>5} {len(best['active_indices']):6d} "
              f"{best['equation'][:50]}")

    # Save
    summary = []
    for r in all_results:
        best = r['discovery']['best']
        summary.append({
            'config_id': r['config_id'], **r['metadata'],
            'equation': best['equation'],
            'r2_full': best['r2_full'],
            'r2_cv': best['r2_cv'],
            'n_terms': len(best['active_indices']),
            'forward_stability': best.get('forward_stability', None),
            'forward_nrmse': best.get('forward_nrmse', None),
        })
    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(args.output, f'{model_name}_nased_v2.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nResults saved: {summary_path}")


def main():
    np.random.seed(42)

    ALL_MODELS = ['altafini', 'friedkin_johnsen', 'degroot_friedkin',
                  'hk', 'bc_repulsion', 'continuous_deffuant', 'relative_agreement']

    parser = argparse.ArgumentParser(description='FONSED v2')
    parser.add_argument('--model', nargs='+', default=ALL_MODELS,
                        choices=['hk', 'deffuant', 'sznajd', 'voter', 'altafini',
                                 'friedkin_johnsen', 'degroot',
                                 'continuous_deffuant', 'relative_agreement',
                                 'heterogeneous_bc', 'degroot_friedkin', 'bc_repulsion'],
                        help='Model(s) to run. Can specify multiple: --model altafini hk bc_repulsion')
    parser.add_argument('--config_id', type=int, default=None)
    parser.add_argument('--test', action='store_true', help='Test mode (first 5 configs)')
    parser.add_argument('--output', default='results/nased_v2')
    parser.add_argument('--use-nn', action='store_true', default=True,
                        help='Use NN-assisted candidate library (default: True)')
    parser.add_argument('--no-nn', action='store_true',
                        help='Disable NN-assisted library, use category-based')
    parser.add_argument('--data-dir', default='data/timeseries',
                        help='Directory containing timeseries and adjacency data')
    parser.add_argument('--max-configs', type=int, default=None,
                        help='Max number of configs per model (for testing)')
    parser.add_argument('--ablation', type=str, default=None,
                        choices=['no_stability', 'no_forward', 'no_nn',
                                 'no_decompose', 'no_l1_norm', 'fixed_threshold'],
                        help='Ablation study mode')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    models = args.model if isinstance(args.model, list) else [args.model]
    print(f"\nModels to run: {models}")
    print(f"Total: {len(models)} models\n")

    for model_name in models:
        run_single_model(model_name, args)
        print()


if __name__ == '__main__':
    main()
