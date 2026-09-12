#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Forward Simulation Evaluator
=============================

Compute Forward-NRMSE for any equation discovery method.

Forward-NRMSE measures prediction stability:
- Uses discovered equation to simulate future states
- Compares with expected behavior (convergence, stability)
- Normalized by initial state standard deviation

Usage:
    from evaluator import ForwardSimEvaluator
    evaluator = ForwardSimEvaluator(adj_matrix, sign_matrix, real_epsilon)
    nrmse = evaluator.compute(method_result, x_init)
"""

import numpy as np
from typing import Dict, Optional


class ForwardSimEvaluator:
    """Forward simulation evaluator for equation discovery methods."""

    def __init__(self, adj_matrix: np.ndarray,
                 sign_matrix: np.ndarray,
                 real_epsilon: float = None,
                 n_forward: int = 20,
                 dt: float = 1.0):
        """
        Parameters
        ----------
        adj_matrix : np.ndarray
            Adjacency matrix (N x N)
        sign_matrix : np.ndarray
            Sign matrix for signed networks
        real_epsilon : float
            Epsilon value for bounded confidence models (None for non-BC models)
        n_forward : int
            Number of forward simulation steps (default: 20)
        dt : float
            Time step size (default: 1.0)
        """
        self.adj_matrix = adj_matrix
        self.sign_matrix = sign_matrix
        self.real_epsilon = real_epsilon
        self.n_forward = n_forward
        self.dt = dt
        self._x0 = None   # set by compute(); FJ ground-truth x0 = initial state

        # Import FONSED operators
        try:
            from run_fonsed import compute_operators_with_real_epsilon, NetworkOperators, _build_theta_from_names
            self.compute_ops = compute_operators_with_real_epsilon
            self.NetworkOperators = NetworkOperators
            self._theta_from_names = _build_theta_from_names
            self.available = True
        except ImportError:
            self.available = False
            self._theta_from_names = None
            print("Warning: run_fonsed not available. Forward simulation disabled.")

    def compute(self, method_result: Dict, x_init: np.ndarray,
                x_true_trajectory: np.ndarray = None) -> float:
        """
        Compute Forward-NRMSE for a method's result.

        Parameters
        ----------
        method_result : dict
            Result from any method. Must contain:
            - 'coeffs': np.ndarray of coefficients
            - 'active_indices': list of active term indices
            - 'term_names': list of term names
        x_init : np.ndarray
            Initial state vector (N,)
        x_true_trajectory : np.ndarray, optional
            True trajectory for comparison (n_timesteps, N)
            If provided, NRMSE is computed against this trajectory.

        Returns
        -------
        float
            Forward-NRMSE (lower is better, inf if computation fails)
        """
        if not self.available:
            return float('inf')

        try:
            coeffs = method_result.get('coeffs', np.array([]))
            active = method_result.get('active_indices', [])
            term_names = method_result.get('term_names', [])

            if len(active) == 0 or len(term_names) == 0:
                return float('inf')

            if self.adj_matrix is None or self.sign_matrix is None:
                return float('inf')

            N = len(x_init)
            if N == 0:
                return float('inf')

            # Ground-truth x0 (initial opinions) for FJ-style 'x - x0' terms;
            # the network SINDy family and FONSED may select it, and the FJ
            # anchor is constant over time, so the true initial state is right.
            self._x0 = np.asarray(x_init, dtype=float).copy()

            # Forward simulation
            x_pred = x_init.copy().astype(float)
            trajectory_pred = [x_pred.copy()]

            for t in range(self.n_forward):
                # Compute operators for current state
                if self.real_epsilon is not None and self.real_epsilon > 0:
                    ops_t = self.compute_ops(
                        self.NetworkOperators(self.adj_matrix, self.sign_matrix),
                        x_pred, self.real_epsilon,
                        self.adj_matrix, self.sign_matrix)
                else:
                    net_ops = self.NetworkOperators(self.adj_matrix, self.sign_matrix)
                    ops_t = net_ops.compute_all(x_pred, include_bc=False)

                # Build feature vector
                features = self._build_features(x_pred, ops_t, N)

                # Build Theta matrix. The inline builder recognizes the base
                # vocabulary but NOT the NN-generated features FONSED discovers
                # (soft_boundary_eps, L*I(|L|<eps), L*I(|L|>=eps), x0 anchors):
                # unknown columns are silently zeroed, which would erase the
                # predicted dynamics. Overlay with FONSED's own constructor
                # (run_fonsed._build_theta_from_names, the one FONSED trains
                # with) column-wise: keep the inline column where it is
                # non-zero, otherwise pull the FONSED column.
                Theta = self._build_theta(features, term_names, N)
                try:
                    if self._theta_from_names is not None and Theta is not None:
                        ops_full = dict(ops_t)
                        if self._x0 is not None:
                            ops_full['x0'] = self._x0
                        theta_nased = self._theta_from_names(
                            x_pred, ops_full, term_names)
                        if (theta_nased is not None
                                and theta_nased.shape == Theta.shape):
                            for j in range(Theta.shape[1]):
                                if (not np.any(Theta[:, j])
                                        and np.any(theta_nased[:, j])):
                                    Theta[:, j] = theta_nased[:, j]
                except Exception:
                    pass

                if Theta is not None:
                    # Compute dx
                    dx = Theta[:, active] @ coeffs[active]
                    x_pred = np.clip(x_pred + dx * self.dt, 0.0, 1.0)
                    trajectory_pred.append(x_pred.copy())
                else:
                    return float('inf')

            trajectory_pred = np.array(trajectory_pred)

            # Compute NRMSE against true trajectory if provided
            if x_true_trajectory is not None:
                nrmse = self._compute_nrmse_vs_true(trajectory_pred, x_true_trajectory)
            else:
                nrmse = self._compute_nrmse(trajectory_pred, x_init)

            return nrmse

        except Exception as e:
            return float('inf')

    def _build_features(self, x: np.ndarray, ops: Dict, N: int) -> Dict:
        """Build feature dictionary from state and operators."""
        features = {}

        # Basic features
        features['x'] = x.copy()
        features['1'] = np.ones(N)

        # Generic neighborhood features (used by TP-SINDy, which receives only
        # the adjacency matrix and derives neighbor sums itself).
        try:
            A = np.asarray(self.adj_matrix, dtype=float)
            if A.shape == (N, N):
                deg = A.sum(axis=1)
                deg_safe = np.where(deg < 1e-12, 1.0, deg)
                neighbor = A @ x
                features['neighbor_sum'] = neighbor
                features['x * neighbor_sum'] = x * neighbor
                features['x / degree'] = x / deg_safe
        except Exception:
            pass
        features['constant'] = np.ones(N)

        # Add all operators
        for key, val in ops.items():
            if isinstance(val, np.ndarray) and len(val) == N:
                features[key] = val.copy()

        # Add common derived features
        if 'L' in features:
            features['|L|'] = np.abs(features['L'])
            features['L^2'] = features['L'] ** 2
            features['L^3'] = features['L'] ** 3
            features['tanh(L)'] = np.tanh(features['L'])
            features['exp(L)'] = np.exp(np.clip(features['L'], -10, 10))
            features['sig(L)'] = 1 / (1 + np.exp(-np.clip(features['L'], -10, 10)))

        if 'L_s' in features:
            features['|L_s|'] = np.abs(features['L_s'])

        # Interaction terms
        if 'x' in features and 'L' in features:
            features['x * L'] = features['x'] * features['L']
            features['x * L_s'] = features['x'] * features.get('L_s', features['L'])
            features['x^2'] = features['x'] ** 2
            features['x^3'] = features['x'] ** 3
            features['|x-0.5|'] = np.abs(features['x'] - 0.5)

        if 'L' in features and 'L_s' in features:
            features['L * L_s'] = features['L'] * features['L_s']

        # Censor (degroot_friedkin) and FJ anchor features used by the
        # network-library methods (SINDy_net / E-SINDy_net / TP-SINDy+net).
        # Build from the current state; 'x - x0' uses the fixed true x0.
        try:
            xf = features.get('x')
            if xf is not None:
                features['censor'] = 1.0 - np.abs(2.0 * xf - 1.0)
                Lf = features.get('L_s', features.get('L'))
                if Lf is not None:
                    features['L_s * censor'] = Lf * features['censor']
                if self._x0 is not None:
                    x0v = np.tile(self._x0, len(xf) // len(self._x0) + 1)[:len(xf)]
                    features['x - x0'] = xf - x0v
        except Exception:
            pass

        return features

    def _build_theta(self, features: Dict, term_names: list, N: int) -> Optional[np.ndarray]:
        """Build Theta matrix from features and term names."""
        try:
            Theta = np.zeros((N, len(term_names)))

            for j, name in enumerate(term_names):
                # Direct match
                if name in features:
                    Theta[:, j] = features[name]
                    continue

                # Handle interaction terms
                if '*' in name:
                    parts = [p.strip() for p in name.split('*')]
                    if len(parts) == 2:
                        p0, p1 = parts
                        if p0 in features and p1 in features:
                            Theta[:, j] = features[p0] * features[p1]
                            continue

                # Handle absolute value terms
                if name.startswith('|') and name.endswith('|'):
                    inner = name[1:-1]
                    if inner in features:
                        Theta[:, j] = np.abs(features[inner])
                        continue

                # Handle power terms
                if '^' in name:
                    parts = name.split('^')
                    if len(parts) == 2 and parts[0] in features:
                        try:
                            power = int(parts[1])
                            Theta[:, j] = features[parts[0]] ** power
                            continue
                        except ValueError:
                            pass

                # If no match found, leave as zeros
                # This term won't contribute to the prediction

            return Theta

        except Exception:
            return None

    def _compute_nrmse(self, trajectory: np.ndarray, x_init: np.ndarray) -> float:
        """
        Compute NRMSE from trajectory (without true trajectory).

        The NRMSE measures how well the discovered equation predicts future states.
        For stable opinion dynamics models, the trajectory should converge.

        We compute:
        1. Check for stability (no explosion/collapse)
        2. Compute RMSE between consecutive states
        3. Normalize by trajectory std to handle concentrated states
        """
        try:
            N = trajectory.shape[1]
            x_final = trajectory[-1]

            # Check for explosion or collapse
            init_std = np.std(x_init)
            if init_std < 1e-10:
                # Use overall trajectory std as fallback
                overall_std = np.std(trajectory)
                if overall_std < 1e-10:
                    return float('inf')
                init_std = overall_std

            # Check variance ratio (stability)
            final_var = np.var(x_final)
            init_var = np.var(x_init)
            var_ratio = final_var / (init_var + 1e-10)

            # If variance explodes or collapses, return high NRMSE
            if var_ratio > 100 or var_ratio < 0.001:
                return 10.0

            # Compute RMSE between consecutive states (should decrease for converging systems)
            # For stable systems, the change should decrease over time
            diffs = np.diff(trajectory, axis=0)  # (n_forward, N)
            rmse_per_step = np.sqrt(np.mean(diffs ** 2, axis=1))  # (n_forward,)

            # Normalize by std
            nrmse_per_step = rmse_per_step / init_std

            # Use the final NRMSE (should be small for converging systems)
            final_nrmse = nrmse_per_step[-1]

            # Cap at reasonable value
            return min(float(final_nrmse), 10.0)

        except Exception:
            return float('inf')

    def _compute_nrmse_vs_true(self, trajectory_pred: np.ndarray,
                                trajectory_true: np.ndarray) -> float:
        """
        Compute NRMSE against true trajectory.

        This is the CORRECT way to compute Forward-NRMSE:
        - Compare predicted trajectory point-by-point with true trajectory
        - Normalize by overall trajectory std to handle concentrated initial states

        Parameters
        ----------
        trajectory_pred : np.ndarray
            Predicted trajectory (n_timesteps, N)
        trajectory_true : np.ndarray
            True trajectory (n_timesteps, N)

        Returns
        -------
        float
            NRMSE (lower is better)
        """
        try:
            # Ensure same length
            n_compare = min(len(trajectory_pred), len(trajectory_true))
            if n_compare < 2:
                return float('inf')

            pred = trajectory_pred[:n_compare]
            true = trajectory_true[:n_compare]

            # Compute RMSE for each timestep
            rmse_per_step = np.sqrt(np.mean((pred - true) ** 2, axis=1))

            # Normalize by overall trajectory std (not just initial state)
            # This handles the case where initial state is highly concentrated
            overall_std = np.std(true)
            if overall_std < 1e-10:
                # Fallback: use mean of true trajectory as normalization
                overall_mean = np.mean(np.abs(true))
                if overall_mean < 1e-10:
                    return float('inf')
                nrmse_per_step = rmse_per_step / overall_mean
            else:
                nrmse_per_step = rmse_per_step / overall_std

            # Return mean NRMSE across all timesteps
            mean_nrmse = np.mean(nrmse_per_step)

            # Cap at reasonable value
            return min(float(mean_nrmse), 10.0)

        except Exception:
            return float('inf')


def compute_forward_nrmse_batch(results: Dict[str, Dict],
                                 x_init: np.ndarray,
                                 adj_matrix: np.ndarray,
                                 sign_matrix: np.ndarray,
                                 real_epsilon: float = None,
                                 n_forward: int = 20) -> Dict[str, float]:
    """
    Compute Forward-NRMSE for multiple methods.

    Parameters
    ----------
    results : dict
        Dictionary of {method_name: method_result}
    x_init : np.ndarray
        Initial state vector
    adj_matrix : np.ndarray
        Adjacency matrix
    sign_matrix : np.ndarray
        Sign matrix
    real_epsilon : float
        Epsilon value
    n_forward : int
        Number of forward steps

    Returns
    -------
    dict
        Dictionary of {method_name: forward_nrmse}
    """
    evaluator = ForwardSimEvaluator(
        adj_matrix, sign_matrix, real_epsilon, n_forward)

    nrmse_results = {}
    for method_name, method_result in results.items():
        nrmse_results[method_name] = evaluator.compute(method_result, x_init)

    return nrmse_results


# ═══════════════════════════════════════════════════════════════════════════════
# Utility Functions
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_equation_quality(method_result: Dict,
                               x_init: np.ndarray,
                               adj_matrix: np.ndarray = None,
                               sign_matrix: np.ndarray = None,
                               real_epsilon: float = None) -> Dict:
    """
    Comprehensive evaluation of a discovered equation.

    Parameters
    ----------
    method_result : dict
        Result from any method
    x_init : np.ndarray
        Initial state vector
    adj_matrix : np.ndarray
        Adjacency matrix (optional)
    sign_matrix : np.ndarray
        Sign matrix (optional)
    real_epsilon : float
        Epsilon value (optional)

    Returns
    -------
    dict
        Evaluation metrics including:
        - r2: R-squared (fitting quality)
        - n_terms: Number of terms (complexity)
        - forward_nrmse: Forward simulation NRMSE (prediction stability)
        - equation: Discovered equation string
    """
    metrics = {
        'r2': method_result.get('r2', 0.0),
        'n_terms': method_result.get('n_terms', 0),
        'equation': method_result.get('equation', '0'),
    }

    # Compute forward NRMSE if adjacency matrix is provided
    if adj_matrix is not None and sign_matrix is not None:
        evaluator = ForwardSimEvaluator(adj_matrix, sign_matrix, real_epsilon)
        metrics['forward_nrmse'] = evaluator.compute(method_result, x_init)
    else:
        metrics['forward_nrmse'] = float('inf')

    return metrics


if __name__ == '__main__':
    # Quick test
    print("Testing Forward Simulation Evaluator...")

    # Create dummy data
    N = 50
    np.random.seed(42)
    adj_matrix = np.random.rand(N, N) > 0.7
    adj_matrix = adj_matrix.astype(float)
    sign_matrix = np.ones((N, N))

    x_init = np.random.rand(N)
    real_epsilon = 0.3

    # Create a simple method result
    method_result = {
        'coeffs': np.array([0.5, -0.3]),
        'active_indices': [0, 1],
        'term_names': ['L', 'x'],
        'equation': '+0.5000*L -0.3000*x',
        'r2': 0.95,
        'n_terms': 2,
    }

    # Test evaluator
    evaluator = ForwardSimEvaluator(adj_matrix, sign_matrix, real_epsilon)
    nrmse = evaluator.compute(method_result, x_init)

    print(f"Forward-NRMSE: {nrmse:.4f}")
    print(f"R2: {method_result['r2']:.4f}")
    print(f"n_terms: {method_result['n_terms']}")
    print(f"Equation: {method_result['equation']}")
    print("\nTest completed!")
