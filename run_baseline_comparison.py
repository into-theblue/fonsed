#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Baseline Comparison: FONSED vs SINDy, E-SINDy, TP-SINDy (Fair Version)
=====================================================================

Compare FONSED with the SINDy-family baselines on opinion dynamics models.
ALL methods are compared against ground-truth analytical equations.

Final baseline set (PySR/gplearn removed, SINDyMiO/MiOSR dropped — Gurobi):
  - SINDy (Brunton et al. 2016)          [polynomial + network libraries]
  - E-SINDy (ensembled SINDy)            [polynomial + network libraries]
  - TP-SINDy (Gao & Yan 2022)            [generic elementary functions]

Fair comparison design (方案B):
- Experiment 1: Polynomial library (all methods use same polynomial features)
- Experiment 2: Network library (all methods use same network-aware features)

Usage:
    python run_baseline_comparison.py --model altafini --n_configs 10
    python run_baseline_comparison.py --all --n_configs 50
"""

import argparse
import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

# Import from run_fonsed (new engine)
from run_fonsed import (
    FONSED, NetworkOperators, compute_operators_with_real_epsilon,
    load_adjacency_matrices, preprocess_data, interaction_mask
)

# Import baselines
from baselines.sindy import SINDyBaseline
from baselines.esindy import ESINDyBaseline
from baselines.tpsindy_baseline import TPSindyBaseline

# Import evaluator
from evaluator import ForwardSimEvaluator, compute_forward_nrmse_batch


# ═══════════════════════════════════════════════════════════════════════════════
# Ground Truth Equations
# ═══════════════════════════════════════════════════════════════════════════════

# Ground-truth operator FAMILIES per model. Each value is the operator-family
# prefix that the true dynamics are driven by (the eps / suffix is appended at
# discovery time, e.g. hk's true drive is L_eps -> discovered as L_eps_0.100).
# Matching is token/prefix-based (see _term_matches) so a family like 'L_eps'
# matches both 'L_eps_0.100' and 'L_eps_s_0.100' (identical for all-positive
# edges), and 'censor' matches inside 'L_s * censor'.
TRUE_EQUATIONS_SIMPLE = {
    'altafini':              {'L_s': 1.0},
    'friedkin_johnsen':      {'L_s': 0.7, 'x - x0': -0.3},
    'degroot_friedkin':      {'censor': 1.0},
    'hk':                    {'L_eps_s': 1.0},
    'continuous_deffuant':   {'L_w_deff': 0.5, 'L_w_deff_neg': -1.0},
    'relative_agreement':    {'L_w_ra': 0.5},
    'bc_repulsion':          {'L_repel': 0.5},
}

TRUE_EQUATIONS_STRUCTURAL = {
    'altafini':              {'L': 1.0, 'L_s': 1.0},
    'friedkin_johnsen':      {'L': 0.7, 'L_s': 0.7, 'x': -0.3},
    'degroot_friedkin':      {'L': 1.0, 'L_s': 1.0},
    'hk':                    {'L': 1.0, 'L_s': 1.0, 'L_eps': 1.0},
    'continuous_deffuant':   {'L_w_deff': 0.5},
    'relative_agreement':    {'L_w_ra': 0.5},
    'bc_repulsion':          {'L_repel': 0.5},
}

# The censor term is spelled 'censor' in the category library and
# '1-|2x-1|' in the NN-assisted library; treat them as one operator
# (matched by factor anywhere in the feature name).
_CENSOR_ALIAS = {'censor', '1-|2x-1|'}


def ground_truth_terms(model: str, eps: float) -> Dict[str, float]:
    """Exact ground-truth operator names (eps-aware) for a model.

    The candidate library emits eps-suffixed operators (e.g. 'L_eps_0.100',
    'L_w_deff_pos_0.100'), and only the operator at the TRUE confidence bound
    eps is the real driver. Using the exact eps'd name means a collinear decoy
    at a near eps (0.050 / 0.150) is NOT credited, and an extra collinear
    duplicate (L_eps_s alongside L_eps) dilutes Jaccard SC — so the metric
    rewards collapsing collinear terms into one.
    """
    if model == 'altafini':
        return {'L_s': 1.0}
    if model == 'friedkin_johnsen':
        # recovered as the composite feature 'x - x0' (spaces) with coeff -0.3,
        # i.e. 0.3*(x0 - x); token-matched so the exact emitted spelling counts
        return {'L_s': 0.7, 'x - x0': -0.3}
    if model == 'degroot_friedkin':
        return {'censor': 1.0}
    if model == 'hk':
        # signed hard-threshold Laplacian (data identity, verified corr=1.0)
        return {f'L_eps_s_{eps:.3f}': 1.0}
    if model == 'continuous_deffuant':
        # full triangular-weight Laplacian MINUS the negative-weight part;
        # both must be recovered for f_negative>0 configs
        return {f'L_w_deff_{eps:.3f}': 0.5, f'L_w_deff_neg_{eps:.3f}': -1.0}
    if model == 'relative_agreement':
        return {f'L_w_ra_{eps:.3f}': 0.5}
    if model == 'bc_repulsion':
        return {f'L_repel_{eps:.3f}': 0.5}
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# FONSED Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

class FONSEDBaseline:
    """FONSED v2 method (current implementation) - FULL VERSION."""

    def __init__(self, threshold: float = 0.05, lambda_reg: float = 1e-5,
                 use_nn: bool = True, w_deriv: float = 0.2, w_state: float = 0.8):
        self.threshold = threshold
        self.lambda_reg = lambda_reg
        self.use_nn = use_nn
        self.w_deriv = w_deriv
        self.w_state = w_state

    def discover(self, x: np.ndarray, dx_dt: np.ndarray,
                 ops: Dict[str, np.ndarray],
                 model_name: str = None,
                 sample_weight: np.ndarray = None,
                 adj_matrix: np.ndarray = None,
                 sign_matrix: np.ndarray = None,
                 real_epsilon: float = None,
                 x0: np.ndarray = None,
                 x_all_timesteps: np.ndarray = None) -> Dict:
        """Run FONSED v2 discovery with full parameters."""
        engine = FONSED(
            threshold=self.threshold,
            lambda_reg=self.lambda_reg,
            w_deriv=self.w_deriv,
            w_state=self.w_state,
            use_nn_library=self.use_nn,
            # Final method (A7_skip_const): L1 normalization ON, but the
            # constant/intercept column is NOT L1-scaled (avoids the intercept
            # bias that previously hurt bc_repulsion/hk).
            use_l1=True,
            collinearity_threshold=0.80,
        )
        engine._skip_constant = True

        result = engine.discover(
            x, dx_dt, ops,
            model_name=model_name,
            verbose=False,
            sample_weight=sample_weight,
            adj_matrix=adj_matrix,
            sign_matrix=sign_matrix,
            real_epsilon=real_epsilon,
            x_all_timesteps=x_all_timesteps,
            x0=x0
        )

        best = result.get('best', result)
        active_indices = best.get('active_indices', [])
        return {
            'coeffs': best.get('coeffs', np.array([])),
            'active_indices': active_indices,
            'term_names': best.get('term_names', []),
            'equation': best.get('equation', '0'),
            'r2': best.get('r2_full', 0.0),
            'r2_cv': best.get('r2_cv', 0.0),
            'n_terms': len(active_indices),
            'forward_stability': best.get('forward_stability', float('inf')),
            'forward_nrmse': best.get('forward_nrmse', float('inf')),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Forward Simulation for All Methods
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation Functions
# ═══════════════════════════════════════════════════════════════════════════════

def _term_matches(feature_name: str, family: str) -> bool:
    """Match a discovered feature name against a ground-truth term.

    For a plain operator (e.g. 'L_w_ra_0.100') we require EXACT whole-name
    equality — a cross term like 'L * L_w_ra_0.100' is a product, not the
    operator itself, so it must NOT count as recovering the operator (else
    Jaccard SC is diluted by decoy cross matches).

    The one exception is the censor family, whose true form IS a product
    (degroot_friedkin dx = L_s * (1 - |2x-1|)) and which is spelled differently
    across libraries ('censor' in the category library, '1-|2x-1|' in the NN
    library). For this family only, we match the censor factor anywhere.
    """
    if family in _CENSOR_ALIAS:
        for token in feature_name.split():
            # NOTE: do not strip '|' — the censor spelling '1-|2x-1|' legitimately
            # contains pipes, and stripping them would break the match.
            if token in _CENSOR_ALIAS:
                return True
        return False
    if ' - ' in family:
        # compound operator (e.g. FJ's 'x - x0'): EXACT match after whitespace
        # normalization only — never a token-superset, otherwise cross products
        # like 'L * x - x0' or 'L_s * x - x0' would be credited as recovering
        # the operator (they are composite decoys, not the operator itself).
        return ' '.join(feature_name.split()) == ' '.join(family.split())
    return feature_name == family


def build_ground_truth_vector(true_eq: Dict[str, float],
                              feature_names: List[str]) -> Tuple[np.ndarray, List[int]]:
    """Build ground truth coefficient vector aligned with feature names."""
    true_coeffs = np.zeros(len(feature_names))
    true_active = []

    for i, name in enumerate(feature_names):
        for true_term, true_coeff in true_eq.items():
            if _term_matches(name, true_term):
                true_coeffs[i] = true_coeff
                true_active.append(i)
                break

    # Compound operators (e.g. FJ's 'x - x0' = +1*x -1*x0): when the candidate
    # library lacks the composite feature, the SAME operator is recovered as a
    # pair of separate features — credit that equivalent spelling too, with the
    # coefficient split accordingly (c*(x - x0) -> c on 'x', -c on 'x0').
    # Only applied when the composite itself did NOT match (else the true set
    # would double-count the operator in both spellings).
    matched = set(true_active)
    for true_term, true_coeff in true_eq.items():
        if ' - ' not in true_term:
            continue
        if any(' '.join(fn.split()) == ' '.join(true_term.split()) for fn in feature_names):
            continue  # composite spelling present and already credited
        parts = [p for p in true_term.split(' - ')]
        if len(parts) != 2:
            continue
        idxs = []
        for j, part in enumerate(parts):
            want = part.strip()
            for i, name in enumerate(feature_names):
                if name == want:
                    idxs.append((i, true_coeff if j == 0 else -true_coeff))
                    break
        if len(idxs) == 2:
            for i, c in idxs:
                if i not in matched:
                    true_coeffs[i] = c
                    true_active.append(i)
                    matched.add(i)

    return true_coeffs, sorted(set(true_active))


def compute_structural_consistency(discovered_indices: List[int],
                                   true_indices: List[int]) -> float:
    """Compute structural consistency (Jaccard similarity)."""
    if len(true_indices) == 0 and len(discovered_indices) == 0:
        return 1.0
    if len(true_indices) == 0 or len(discovered_indices) == 0:
        return 0.0

    discovered_set = set(discovered_indices)
    true_set = set(true_indices)

    intersection = len(discovered_set & true_set)
    union = len(discovered_set | true_set)

    return intersection / union if union > 0 else 0.0


def compute_coefficient_correlation(discovered_coeffs: np.ndarray,
                                    true_coeffs: np.ndarray,
                                    common_indices: List[int]) -> float:
    """Compute coefficient correlation on common terms.

    Requires >= 2 common terms (a correlation over 1 point is undefined).
    Returns NaN (not 0) when there is no meaningful correlation: for
    1-operator ground truths (the norm in this suite) the coefficient is still
    recovered exactly (coefficient_error/smape capture that), and reporting 0
    here wrongly implies poor coefficient recovery and drags the weighted SC.
    Downstream consumers must treat NaN as "not applicable", not as 0.
    """
    if len(common_indices) < 2:
        return float('nan')

    d = discovered_coeffs[common_indices]
    t = true_coeffs[common_indices]

    if np.std(d) < 1e-10 or np.std(t) < 1e-10:
        # constant coefficient across terms: no spread to correlate (e.g. a
        # single common operator); NaN instead of a misleading 0.
        return float('nan')

    return float(np.corrcoef(d, t)[0, 1])


def compute_term_overlap(discovered_indices: List[int],
                         true_indices: List[int],
                         discovered_coeffs: np.ndarray,
                         true_coeffs: np.ndarray) -> float:
    """Compute term overlap (precision-weighted)."""
    if len(true_indices) == 0:
        return 1.0 if len(discovered_indices) == 0 else 0.0

    discovered_set = set(discovered_indices)
    true_set = set(true_indices)

    common = discovered_set & true_set
    if len(common) == 0:
        return 0.0

    precision = len(common) / len(discovered_set) if len(discovered_set) > 0 else 0.0
    recall = len(common) / len(true_set)

    if precision + recall < 1e-10:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def compute_coefficient_error(discovered_coeffs: np.ndarray,
                              true_coeffs: np.ndarray,
                              true_indices: List[int]) -> float:
    """Compute coefficient error (relative MAE on true terms)."""
    if len(true_indices) == 0:
        return 0.0

    errors = []
    for i in true_indices:
        if abs(true_coeffs[i]) > 1e-10:
            errors.append(abs(discovered_coeffs[i] - true_coeffs[i]) / abs(true_coeffs[i]))

    return np.mean(errors) if errors else 0.0


def evaluate_against_ground_truth(method_result: Dict,
                                  model_name: str, eps: float) -> Dict:
    """Evaluate a method's discovered equation against ground truth."""
    feature_names = method_result['term_names']
    discovered_coeffs = method_result['coeffs']
    discovered_active = method_result['active_indices']

    true_eq = ground_truth_terms(model_name, float(eps))
    true_coeffs, true_active = build_ground_truth_vector(true_eq, feature_names)

    sc = compute_structural_consistency(discovered_active, true_active)
    common = sorted(set(discovered_active) & set(true_active))
    cc = compute_coefficient_correlation(discovered_coeffs, true_coeffs, common)
    to = compute_term_overlap(discovered_active, true_active, discovered_coeffs, true_coeffs)
    ce = compute_coefficient_error(discovered_coeffs, true_coeffs, true_active)

    sign_agreement = 0.0
    if len(common) > 0:
        matches = sum(1 for i in common
                      if np.sign(discovered_coeffs[i]) == np.sign(true_coeffs[i]))
        sign_agreement = matches / len(common)

    discovered_set = set(discovered_active)
    reference_set = set(true_active)
    if len(reference_set) == 0:
        success_rate = 1.0 if len(discovered_set) == 0 else 0.0
    else:
        success_rate = len(discovered_set & reference_set) / len(reference_set)

    # sMAPE
    smape = 0.0
    if len(common) > 0:
        errors = []
        for i in common:
            d, r = discovered_coeffs[i], true_coeffs[i]
            if abs(d) + abs(r) > 1e-10:
                errors.append(abs(d - r) / (abs(d) + abs(r)))
        smape = np.mean(errors) if errors else 0.0

    # Weighted structural consistency: blends operator recovery (Jaccard),
    # coefficient sign agreement, and coefficient magnitude correlation.
    # Emphasizes operator presence (the core goal of equation discovery) while
    # rewarding correct sign/magnitude. Clamp negative correlation to 0 so a
    # globally-flipped sign is penalized by sign_agreement, not double-counted.
    # When coefficient correlation is undefined (NaN: <2 common terms, or a
    # constant coefficient vector), redistribute its weight to sign agreement
    # so the weighted metric stays comparable across models whose true
    # equation is a single operator.
    if np.isfinite(cc) and cc > 0:
        weighted_sc = 0.6 * sc + 0.2 * sign_agreement + 0.2 * cc
    else:
        weighted_sc = 0.6 * sc + 0.4 * sign_agreement

    return {
        'structural_consistency': sc,
        'weighted_structural_consistency': weighted_sc,
        'coefficient_correlation': cc,
        'term_overlap': to,
        'coefficient_error': ce,
        'sign_agreement': sign_agreement,
        'success_rate': success_rate,
        'smape': smape,
        'r2': method_result['r2'],
        'n_terms': method_result['n_terms'],
        'n_true_terms': len(true_active),
        'forward_nrmse': method_result.get('forward_nrmse', float('inf')),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_config_baseline(config_id: int, df_config: pd.DataFrame,
                                model_name: str, adj_matrices: Dict = None,
                                verbose: bool = True) -> Dict:
    """Run baseline comparison on a single configuration."""

    eps = df_config.epsilon.iloc[0]
    chi = df_config.chi.iloc[0]
    f_neg = df_config.f_negative.iloc[0]
    topo = df_config.topology.iloc[0]
    N = df_config.node_id.nunique()

    if verbose:
        print(f"\n  Config {config_id}: N={N}, eps={eps}, chi={chi}, "
              f"f_neg={f_neg}, topo={topo}")

    # Get adjacency matrix
    adj_matrix = None
    sign_matrix = None
    if adj_matrices is not None and config_id in adj_matrices:
        matrices = adj_matrices[config_id]
        adj_matrix = matrices[0]
        sign_matrix = matrices[1]

    # Preprocess data
    data = preprocess_data(df_config, model_name)

    # Build network operators
    if adj_matrix is not None:
        net_ops = NetworkOperators(adj_matrix, sign_matrix)
        n_nodes = N
        x_all = df_config['x'].values.reshape(-1, n_nodes)
        mask_vals = interaction_mask(df_config, model_name)

        real_epsilon = eps if eps > 0 else None
        ops_all = []
        for t in range(x_all.shape[0]):
            if real_epsilon is not None:
                ops_t = compute_operators_with_real_epsilon(
                    net_ops, x_all[t], real_epsilon, adj_matrix, sign_matrix)
            else:
                ops_t = net_ops.compute_all(x_all[t], include_bc=False)
            ops_all.append(ops_t)

        ops = {}
        for key in ops_all[0].keys():
            ops[key] = np.concatenate([ops_t[key] for ops_t in ops_all])[mask_vals]

        x = data['x']
        dx_dt = data['dx_dt']
        sample_weight = data.get('sample_weight', None)
    else:
        x = data['x']
        dx_dt = data['dx_dt']
        ops = {'L': np.zeros(len(x)), 'L_s': np.zeros(len(x))}
        real_epsilon = None
        sample_weight = data.get('sample_weight', None)

    # Get x0 for FJ model. Mirror FONSED pipeline's construction: x0 is the
    # per-node initial opinion (x at t_min), aligned to the masked flattened
    # data (replicate per timestep, then apply the SAME interaction mask used
    # for x/dx_dt/ops). This is the fair x0 handed to EVERY method.
    x0 = None
    if model_name == 'friedkin_johnsen' and adj_matrix is not None:
        t_min = df_config['t'].min()
        x0_df = df_config[df_config['t'] == t_min].set_index('node_id')['x']
        node_ids = sorted(df_config['node_id'].unique())
        x0_node = np.array([x0_df.get(nid, 0.5) for nid in node_ids])
        # n_rows = number of data rows pre-mask; x_all reshaped to (T, N)
        n_t = x_all.shape[0]
        x0_rep = np.tile(x0_node, n_t)
        x0 = x0_rep[mask_vals]

    # Ground truth
    true_eq = TRUE_EQUATIONS_SIMPLE.get(model_name, {})

    # Build x_all_timesteps for FONSED forward simulation
    N_nodes = df_config.node_id.nunique()
    df_sorted = df_config.sort_values(['t', 'node_id'])
    x_all = df_sorted['x'].values.reshape(-1, N_nodes)
    # Use n_forward + 1 timesteps to match evaluator's default
    n_forward = 20
    x_all_timesteps = [x_all[t] for t in range(min(x_all.shape[0], n_forward + 1))]

    # Run all methods
    results = {}
    errors = {}

    # 1. FONSED (FULL VERSION with all parameters)
    if verbose:
        print("    Running FONSED (full)...", end=" ", flush=True)
    try:
        nased = FONSEDBaseline(w_deriv=0.2, w_state=0.8)
        results['FONSED'] = nased.discover(x, dx_dt, ops, model_name,
                                           sample_weight, adj_matrix, sign_matrix,
                                           real_epsilon, x0, x_all_timesteps)
        if verbose:
            print(f"R2={results['FONSED']['r2']:.4f}, {results['FONSED']['n_terms']} terms")
    except Exception as e:
        errors['FONSED'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # === Experiment 1: Polynomial Library ===
    if verbose:
        print("    [Experiment 1: Polynomial Library]")

    # 2. SINDy-poly
    if verbose:
        print("    Running SINDy-poly...", end=" ", flush=True)
    try:
        sindy_poly = SINDyBaseline(library_type='polynomial')
        results['SINDy_poly'] = sindy_poly.discover(x, dx_dt, ops, adj_matrix, sign_matrix,
                                                    real_epsilon, sample_weight)
        if verbose:
            print(f"R2={results['SINDy_poly']['r2']:.4f}, {results['SINDy_poly']['n_terms']} terms")
    except Exception as e:
        errors['SINDy_poly'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # 3. E-SINDy-poly
    if verbose:
        print("    Running E-SINDy-poly...", end=" ", flush=True)
    try:
        esindy_poly = ESINDyBaseline(library_type='polynomial', n_ensemble=50)
        results['E-SINDy_poly'] = esindy_poly.discover(x, dx_dt, ops, adj_matrix, sign_matrix,
                                                       real_epsilon, sample_weight)
        if verbose:
            print(f"R2={results['E-SINDy_poly']['r2']:.4f}, {results['E-SINDy_poly']['n_terms']} terms")
    except Exception as e:
        errors['E-SINDy_poly'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # === Experiment 2: Network Library ===
    if verbose:
        print("    [Experiment 2: Network Library]")

    # 6. SINDy-net
    if verbose:
        print("    Running SINDy-net...", end=" ", flush=True)
    try:
        sindy_net = SINDyBaseline(library_type='network')
        results['SINDy_net'] = sindy_net.discover(x, dx_dt, ops, adj_matrix, sign_matrix,
                                                  real_epsilon, sample_weight)
        if verbose:
            print(f"R2={results['SINDy_net']['r2']:.4f}, {results['SINDy_net']['n_terms']} terms")
    except Exception as e:
        errors['SINDy_net'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # 7. E-SINDy-net
    if verbose:
        print("    Running E-SINDy-net...", end=" ", flush=True)
    try:
        esindy_net = ESINDyBaseline(library_type='network', n_ensemble=50)
        results['E-SINDy_net'] = esindy_net.discover(x, dx_dt, ops, adj_matrix, sign_matrix,
                                                     real_epsilon, sample_weight)
        if verbose:
            print(f"R2={results['E-SINDy_net']['r2']:.4f}, {results['E-SINDy_net']['n_terms']} terms")
    except Exception as e:
        errors['E-SINDy_net'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # 10. TP-SINDy (Gao & Yan 2022, Nature Computational Science) — generic
    #     two-phase sparse regression. Receives ONLY raw trajectories + the
    #     adjacency matrix (it builds its own elementary-function library:
    #     x, x^2, x^3, neighbor sum, x*neighbor sum, Laplacian, x/degree).
    #     No network operators are handed to it, so it is the operator-blind
    #     SINDy-family reference.
    if verbose:
        print("    Running TP-SINDy...", end=" ", flush=True)
    try:
        tpsindy_impl = TPSindyBaseline(sample_times=20, batchsize=10,
                                       random_state=42)
        results['TP-SINDy'] = tpsindy_impl.discover(df_config, adj_matrix,
                                                    model_name)
        if verbose:
            print(f"R2={results['TP-SINDy']['r2']:.4f}, "
                  f"{results['TP-SINDy']['n_terms']} terms")
    except Exception as e:
        errors['TP-SINDy'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # 11. TP-SINDy+net — the SAME two-phase algorithm but handed the SAME
    #     network-operator library as SINDy_net / E-SINDy_net / FONSED
    #     (L, L_s, bounded-confidence / weighted / repulsion Laplacians,
    #     censor, x - x0). This closes the information asymmetry: the delta
    #     vs TP-SINDy (generic) isolates the value of the library, the delta
    #     vs SINDy_net isolates the algorithm given the same library.
    if verbose:
        print("    Running TP-SINDy+net...", end=" ", flush=True)
    try:
        tpsindy_net = TPSindyBaseline(sample_times=20, batchsize=10,
                                      random_state=42, library_type='network')
        results['TP-SINDy_net'] = tpsindy_net.discover(
            df_config, adj_matrix, model_name,
            sign_matrix=sign_matrix, real_epsilon=real_epsilon, x0=x0)
        if verbose:
            print(f"R2={results['TP-SINDy_net']['r2']:.4f}, "
                  f"{results['TP-SINDy_net']['n_terms']} terms")
    except Exception as e:
        errors['TP-SINDy_net'] = str(e)
        if verbose:
            print(f"ERROR: {e}")

    # Get initial state for forward simulation
    x_init = df_config[df_config['t'] == df_config['t'].min()]['x'].values[:N_nodes]

    # Compute forward NRMSE for ALL methods using evaluator with true trajectory
    if verbose:
        print("    Computing forward simulation NRMSE...", end=" ", flush=True)
    evaluator = ForwardSimEvaluator(adj_matrix, sign_matrix, real_epsilon)
    for method_name, method_result in results.items():
        fwd_nrmse = evaluator.compute(method_result, x_init, x_true_trajectory=x_all_timesteps)
        method_result['forward_nrmse'] = fwd_nrmse
    if verbose:
        print("done")

    # Evaluate ALL methods against ground truth
    comparison = {}
    for method_name, method_result in results.items():
        metrics = evaluate_against_ground_truth(method_result, model_name, eps)
        metrics['passed'] = (metrics['structural_consistency'] >= 0.5 and
                             metrics['sign_agreement'] >= 0.5)
        metrics['passed_relaxed'] = (metrics['sign_agreement'] > 0.7 or
                                     metrics['r2'] > 0.5)
        comparison[method_name] = metrics

    return {
        'config_id': config_id,
        'model': model_name,
        'N': N,
        'epsilon': eps,
        'chi': chi,
        'f_negative': f_neg,
        'topology': topo,
        'results': results,
        'comparison': comparison,
        'true_equation': true_eq,
        'errors': errors,
    }


def run_model_baseline(model_name: str, data_path: str,
                       config_ids: List[int] = None,
                       data_dir: str = 'data/timeseries',
                       quick: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Run baseline comparison for specified configs of a model."""

    print(f"\n{'='*70}")
    print(f"  Baseline Comparison: {model_name.upper()}")
    print(f"{'='*70}")

    true_eq = TRUE_EQUATIONS_SIMPLE.get(model_name, {})
    true_str = " + ".join(f"{c:+.1f}*{t}" for t, c in true_eq.items())
    print(f"  Ground truth: dx/dt = {true_str}")

    if not os.path.exists(data_path):
        print(f"  Error: {data_path} not found")
        return pd.DataFrame()

    df = pd.read_csv(data_path)
    print(f"  Loaded {len(df)} rows, {df.config_id.nunique()} configs")

    adj_matrices = load_adjacency_matrices(model_name, data_dir)

    if quick:
        config_ids = [df.config_id.unique()[0]]
    elif config_ids is None:
        config_ids = sorted(df.config_id.unique())

    # Filter to only include configs that exist in the data
    valid_config_ids = [c for c in config_ids if c in df.config_id.unique()]
    print(f"  Testing {len(valid_config_ids)} configs")

    all_results = []
    all_errors = []

    for i, config_id in enumerate(valid_config_ids):
        df_config = df[df.config_id == config_id].copy()
        if len(df_config) == 0:
            continue

        try:
            result = run_single_config_baseline(
                config_id, df_config, model_name, adj_matrices, verbose)

            # Log errors for failed methods
            if result.get('errors'):
                for method_name, error_msg in result['errors'].items():
                    all_errors.append({
                        'config_id': config_id,
                        'model': model_name,
                        'method': method_name,
                        'error': error_msg,
                    })

            for method_name, comp in result['comparison'].items():
                # Check if this method had an error
                has_error = method_name in result.get('errors', {})
                error_msg = result.get('errors', {}).get(method_name, '')

                all_results.append({
                    'config_id': config_id,
                    'model': model_name,
                    'N': result['N'],
                    'epsilon': result['epsilon'],
                    'chi': result['chi'],
                    'f_negative': result['f_negative'],
                    'topology': result['topology'],
                    'method': method_name,
                    'n_terms': comp['n_terms'],
                    'n_true_terms': comp['n_true_terms'],
                    'structural_consistency': comp['structural_consistency'],
                    'weighted_structural_consistency': comp.get('weighted_structural_consistency', float('nan')),
                    'coefficient_correlation': comp['coefficient_correlation'],
                    'term_overlap': comp['term_overlap'],
                    'coefficient_error': comp['coefficient_error'],
                    'sign_agreement': comp['sign_agreement'],
                    'success_rate': comp['success_rate'],
                    'smape': comp['smape'],
                    'r2': comp['r2'],
                    'forward_nrmse': comp['forward_nrmse'],
                    'passed': comp['passed'],
                    'passed_relaxed': comp['passed_relaxed'],
                    'has_error': has_error,
                    'error': error_msg,
                })

            if verbose:
                print(f"  [{i+1}/{len(valid_config_ids)}] Config {config_id} done")

        except Exception as e:
            print(f"  Error on config {config_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Save error log if there are errors
    if all_errors:
        error_df = pd.DataFrame(all_errors)
        error_path = f'results/validation/{model_name}_errors.csv'
        error_df.to_csv(error_path, index=False)
        print(f"\n  Warning: {len(all_errors)} method errors logged to {error_path}")

    results_df = pd.DataFrame(all_results)

    if len(results_df) > 0:
        print(f"\n  {'='*70}")
        print(f"  Summary: {model_name.upper()}")
        print(f"  {'='*70}")

        for method in ['FONSED', 'SINDy_poly', 'E-SINDy_poly',
                       'SINDy_net', 'E-SINDy_net', 'TP-SINDy',
                       'TP-SINDy_net']:
            method_df = results_df[results_df['method'] == method]
            if len(method_df) > 0:
                pass_rate = 100 * method_df['passed'].mean()
                avg_r2 = method_df['r2'].mean()
                fwd_nrmse = method_df['forward_nrmse'].mean()
                n_terms = method_df['n_terms'].mean()
                avg_sc = method_df['structural_consistency'].mean()
                print(f"  {method:15s}: R2={avg_r2:.3f}  Fwd-NRMSE={fwd_nrmse:.3f}  n_terms={n_terms:.1f}  SC={avg_sc:.3f}  Pass={pass_rate:5.1f}%")

    return results_df


def print_summary_table(combined_df: pd.DataFrame):
    """Print a nice summary table like the user requested."""

    print(f"\n{'='*110}")
    print(f"  BASELINE COMPARISON RESULTS")
    print(f"{'='*110}")

    # Define method groups
    poly_methods = ['SINDy_poly', 'E-SINDy_poly']
    net_methods = ['SINDy_net', 'E-SINDy_net']
    nased_method = 'FONSED'

    # Print header
    print(f"\n  {'Method':<20s} {'Library':<10s} {'R2 (mean+/-std)':<18s} {'Forward-NRMSE':<15s} {'n_terms':<10s} {'Structure Rec.':<15s}")
    print(f"  {'-'*88}")

    # Print FONSED first
    nased_df = combined_df[combined_df['method'] == nased_method]
    if len(nased_df) > 0:
        r2_mean = nased_df['r2'].mean()
        r2_std = nased_df['r2'].std()
        fwd_nrmse = nased_df['forward_nrmse'].mean()
        n_terms = nased_df['n_terms'].mean()
        sc = nased_df['structural_consistency'].mean() * 100

        print(f"  {'Ours (FONSED v2)':<20s} {'Network':<10s} {r2_mean:.2f}+/-{r2_std:.2f}{'':>6s} {fwd_nrmse:.2f}{'':>10s} {n_terms:.1f}{'':>6s} {sc:.0f}%")

    # Print polynomial methods
    for method in poly_methods:
        method_df = combined_df[combined_df['method'] == method]
        if len(method_df) > 0:
            r2_mean = method_df['r2'].mean()
            r2_std = method_df['r2'].std()
            fwd_nrmse = method_df['forward_nrmse'].mean()
            n_terms = method_df['n_terms'].mean()
            sc = method_df['structural_consistency'].mean() * 100
            sc_str = f"{sc:.0f}%"

            method_short = method.replace('_poly', '')
            print(f"  {method_short:<20s} {'Poly':<10s} {r2_mean:.2f}+/-{r2_std:.2f}{'':>6s} {fwd_nrmse:.2f}{'':>10s} {n_terms:.1f}{'':>6s} {sc_str}")

    # Print network methods
    for method in net_methods:
        method_df = combined_df[combined_df['method'] == method]
        if len(method_df) > 0:
            r2_mean = method_df['r2'].mean()
            r2_std = method_df['r2'].std()
            fwd_nrmse = method_df['forward_nrmse'].mean()
            n_terms = method_df['n_terms'].mean()
            sc = method_df['structural_consistency'].mean() * 100
            sc_str = f"{sc:.0f}%"

            method_short = method.replace('_net', '')
            print(f"  {method_short:<20s} {'Network':<10s} {r2_mean:.2f}+/-{r2_std:.2f}{'':>6s} {fwd_nrmse:.2f}{'':>10s} {n_terms:.1f}{'':>6s} {sc_str}")

    # Print TP-SINDy (generic elementary-function library, operator-blind)
    tp_df = combined_df[combined_df['method'] == 'TP-SINDy']
    if len(tp_df) > 0:
        r2_mean = tp_df['r2'].mean()
        r2_std = tp_df['r2'].std()
        fwd_nrmse = tp_df['forward_nrmse'].mean()
        n_terms = tp_df['n_terms'].mean()
        sc = tp_df['structural_consistency'].mean() * 100
        print(f"  {'TP-SINDy (generic)':<20s} {'Elem. funcs':<10s} {r2_mean:.2f}+/-{r2_std:.2f}{'':>6s} {fwd_nrmse:.2f}{'':>10s} {n_terms:.1f}{'':>6s} {sc:.0f}%")

    # Print TP-SINDy+net (same algorithm, network-operator library)
    tpnet_df = combined_df[combined_df['method'] == 'TP-SINDy_net']
    if len(tpnet_df) > 0:
        r2_mean = tpnet_df['r2'].mean()
        r2_std = tpnet_df['r2'].std()
        fwd_nrmse = tpnet_df['forward_nrmse'].mean()
        n_terms = tpnet_df['n_terms'].mean()
        sc = tpnet_df['structural_consistency'].mean() * 100
        print(f"  {'TP-SINDy+net':<20s} {'Network':<10s} {r2_mean:.2f}+/-{r2_std:.2f}{'':>6s} {fwd_nrmse:.2f}{'':>10s} {n_terms:.1f}{'':>6s} {sc:.0f}%")
        print(f"  {'':<30s} (same algorithm as above, handed the network-operator library)")

    print(f"\n  {'='*110}")
    print(f"  Metrics:")
    print(f"    R2 (mean+/-std)  : Coefficient of determination (fitting quality)")
    print(f"    Forward-NRMSE    : Forward simulation normalized RMSE (prediction stability)")
    print(f"    n_terms          : Number of terms in discovered equation (complexity)")
    print(f"    Structure Rec.   : Structure recognition rate (equation structure accuracy)")
    print(f"")
    print(f"  Note: TP-SINDy (generic) is the operator-blind reference (gets only raw")
    print(f"  trajectories + adjacency, builds its own elementary-function library);")
    print(f"  TP-SINDy+net is the same two-phase algorithm handed the identical")
    print(f"  network-operator library as SINDy/E-SINDy (shows library access matters");
    print(f"  as much as the algorithm); SINDy/E-SINDy receive that same library;")
    print(f"  FONSED learns the operators with its NN-assisted candidate generator.")


def main():
    parser = argparse.ArgumentParser(description='Baseline comparison experiments')
    parser.add_argument('--model', default='hk', nargs='+',
                        choices=['altafini', 'friedkin_johnsen', 'degroot_friedkin',
                                 'hk', 'continuous_deffuant', 'relative_agreement',
                                 'bc_repulsion'],
                        help='Model name(s)')
    parser.add_argument('--all', action='store_true',
                        help='Run all models')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test with 1 config')
    parser.add_argument('--config-file', type=str,
                        default='results/representative_configs.csv',
                        help='Path to representative configs file')
    parser.add_argument('--n_configs', type=int, default=None,
                        help='Number of configs to test per model (overrides config-file)')
    parser.add_argument('--data-dir', default='D:/Opinion Polarization/timeseries',
                        help='Data directory')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='Verbose output')
    parser.add_argument('--out', type=str, default=None,
                        help='Output CSV path (default: results/validation/'
                             'baseline_comparison.csv). Use a distinct name for '
                             'smoke/partial runs so they never clobber the full '
                             'comparison results.')

    args = parser.parse_args()

    model_paths = {
        'altafini': os.path.join(args.data_dir, 'altafini_timeseries.csv'),
        'friedkin_johnsen': os.path.join(args.data_dir, 'friedkin_johnsen_timeseries.csv'),
        'degroot_friedkin': os.path.join(args.data_dir, 'degroot_friedkin_timeseries.csv'),
        'hk': os.path.join(args.data_dir, 'hk_timeseries.csv'),
        'continuous_deffuant': os.path.join(args.data_dir, 'continuous_deffuant_timeseries.csv'),
        'relative_agreement': os.path.join(args.data_dir, 'relative_agreement_timeseries.csv'),
        'bc_repulsion': os.path.join(args.data_dir, 'bc_repulsion_timeseries.csv'),
    }

    os.makedirs('results/validation', exist_ok=True)

    if args.all:
        models = list(model_paths.keys())
    else:
        models = args.model if isinstance(args.model, list) else [args.model]

    # Load representative configs if available
    config_ids_by_model = {}
    if os.path.exists(args.config_file):
        print(f"\n  Loading representative configs from: {args.config_file}")
        with open(args.config_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = row['model']
                cid = int(row['config_id'])
                if model not in config_ids_by_model:
                    config_ids_by_model[model] = []
                config_ids_by_model[model].append(cid)

        for model, cids in config_ids_by_model.items():
            print(f"    {model}: {len(cids)} configs")
    else:
        print(f"\n  Warning: Config file not found: {args.config_file}")
        print(f"  Will use all configs from data files")

    all_results = []

    for model_name in models:
        data_path = model_paths.get(model_name)
        if data_path is None:
            continue

        # Get config_ids for this model
        config_ids = config_ids_by_model.get(model_name, None)
        if args.n_configs and config_ids:
            config_ids = config_ids[:args.n_configs]

        results_df = run_model_baseline(
            model_name, data_path,
            config_ids=config_ids,
            data_dir=args.data_dir,
            quick=args.quick,
            verbose=args.verbose
        )

        if len(results_df) > 0:
            all_results.append(results_df)

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        output_path = args.out or 'results/validation/baseline_comparison.csv'
        combined.to_csv(output_path, index=False)
        print(f"\n  Results saved to {output_path}")

        # Print summary table
        print_summary_table(combined)


if __name__ == '__main__':
    import csv
    main()
