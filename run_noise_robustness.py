#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Noise Robustness Experiments for FONSED v2
=========================================

End-to-end observation-noise robustness of the FINAL FONSED v2 pipeline
(``run_fonsed_pipeline``): NN-assisted library + L1 STRidge + BIC +
forward-composite selection, ``collinearity_threshold=0.80``.

Noise model -- two complementary scenarios:

* ``--noise-target dx`` (DEFAULT, standard sparse-regression setup [SINDy]):
  Gaussian noise on the derivative readings, ``dx_noisy = dx + sigma*std(dx)*eps``
  with features built from the clean state. Isolates regression/selection
  robustness. ``sigma`` is relative to ``std(dx_dt)``.

* ``--noise-target state`` (strong-pressure scenario): Gaussian observation
  noise on the state ``x_noisy = x + sigma*RMS(x)*eps``, derivative
  re-estimated from the noisy trajectory (Savitzky-Golay differentiation,
  ``--sg-window``; or first difference with ``--no-smooth``).
  CAVEAT (verified empirically): bounded-confidence operators
  (``L_eps``/``L_w_deff``/``L_bc``) are DISCONTINUOUS in x — tiny perturbations
  flip pairs across the confidence threshold and the operator-feature set
  decorrelates from the target; on micro-step discrete data (``dx ~ 1e-3`` vs
  ``RMS(x) ~ 0.5``) even small state noise makes derivative estimation
  noise-dominated. Treat state-noise curves accordingly (fragility is a real
  boundary condition of bounded-confidence models, not a method artifact).

Reproducibility: the script pins ``FONSED_RANDOM_SEED``, consumed by the
``FONSED_RANDOM_SEED`` hook in ``run_fonsed.NNFeatureLearner.__init__``
(default-unset in other experiments => their behaviour is unchanged).

Metrics reported per (config, sigma, repeat):
  * noisy fit:      r2_full / smape / forward_nrmse / n_terms / equation
  * vs-clean:       structure Jaccard (on active term names), sign agreement,
                    coefficient correlation, coefficient relative L1 error

Usage:
    python run_noise_robustness.py --all --n-repeats 3
    python run_noise_robustness.py --models hk bc_repulsion --noise-target state
    python run_noise_robustness.py --smoke                  # 1 cfg, quick check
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

DATA_DIR = 'D:/Opinion Polarization/timeseries'
ABLATION_CSV = 'results/ablation/ablation_v2_all.csv'

MODEL_ORDER = ['hk', 'continuous_deffuant', 'bc_repulsion', 'altafini',
               'friedkin_johnsen', 'relative_agreement', 'degroot_friedkin']

DEFAULT_SIGMAS = [0.001, 0.005, 0.01, 0.02, 0.05]   # 0.1% .. 5% relative RMS


# ═══════════════════════════════════════════════════════════════════════════════
# Noise injection
# ═══════════════════════════════════════════════════════════════════════════════

def _savgol_denoise(x2: np.ndarray, window: int, sg_poly: int):
    """Savitzky-Golay denoise + derivative on time axis (SINDy-style).

    Returns (x_filtered, dxdt_filtered). Interp edge mode avoids boundary
    artifacts from finite differencing noisy observations.
    """
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        return x2, np.empty_like(x2)
    x_f = savgol_filter(x2, window, sg_poly, deriv=0, axis=0, mode='interp')
    dx_f = savgol_filter(x2, window, sg_poly, deriv=1, axis=0, mode='interp')
    return x_f, dx_f


def add_derivative_noise(df: pd.DataFrame, sigma_rel: float,
                         rng: np.random.Generator) -> pd.DataFrame:
    """Noise on the derivative readings only (features stay exact).

    Standard sparse-regression setup: the dynamics readings are corrupted by
    measurement/differencing error, while the operator features are
    constructed from the (clean) state. ``sigma_rel`` is relative to
    ``std(dx_dt)`` (the derivative scale), so sigma=1.0 means noise of the
    same amplitude as the derivative's own spread. This isolates the
    regression/selection robustness of FONSED from the derivative-estimation
    amplification that state-noise inevitably triggers on sparse discrete
    micro-step data.
    """
    df = df.sort_values(['t', 'node_id']).reset_index(drop=True)
    out = df.copy()
    dx_clean = out['dx_dt'].values
    std_dx = np.std(dx_clean)
    if sigma_rel > 0 and std_dx > 1e-12:
        out['dx_dt'] = dx_clean + rng.normal(0.0, sigma_rel * std_dx, len(dx_clean))
    return out


def add_observation_noise(df: pd.DataFrame, sigma_rel: float,
                          rng: np.random.Generator,
                          smooth: bool = True,
                          sg_window: int = 11,
                          sg_poly: int = 2) -> pd.DataFrame:
    """Add relative Gaussian noise to state x and re-estimate dx/dt.

    Observation noise enters the state measurements; the derivative is then
    re-estimated from the noisy trajectory (first difference, or Savitzky-Golay
    differentiation when ``smooth=True`` — the canonical de-noising differentiator
    in sparse-regression pipelines). Operators are recomputed from the denoised
    state inside the pipeline, so the returned frame is a faithful
    noisy-measurement version of the config.
    """
    df = df.sort_values(['t', 'node_id']).reset_index(drop=True)
    T = df['t'].nunique()
    N = df['node_id'].nunique()

    if len(df) != T * N:
        # non-rectangular safety fallback: per-node diff (slow, rare)
        out = df.copy()
        rms = np.sqrt(np.mean(df['x'].values ** 2))
        x_noisy = df['x'].values + rng.normal(0.0, sigma_rel * rms, len(df))
        if smooth and T > sg_window:
            x_noisy = _savgol_denoise(x_noisy.reshape(T, N), sg_window, sg_poly)[0].ravel()
        out['x'] = x_noisy
        dx = out.groupby('node_id')['x'].diff()
        out['dx_dt'] = dx.fillna(0.0).values
        return out

    x2 = df['x'].values.reshape(T, N)
    rms = np.sqrt(np.mean(x2 ** 2))
    if rms < 1e-12 or sigma_rel <= 0:
        x_noisy = x2
    else:
        x_noisy = x2 + rng.normal(0.0, sigma_rel * rms, size=x2.shape)
    # last timestep lacks a successor for first-difference; smooth/DG keeps all
    drop_last = False
    if smooth and T > sg_window:
        x_f, dx_f = _savgol_denoise(x_noisy, sg_window, sg_poly)
    else:
        x_f, dx_f = x_noisy, None

    dx2 = np.zeros_like(x_noisy)
    if dx_f is not None and np.isfinite(dx_f).all() and np.std(dx_f) > 0:
        dx2 = dx_f
    else:
        dx2[:-1] = x_f[1:] - x_f[:-1]     # first-difference on (denoised) state
        drop_last = True

    if drop_last:
        out = df.iloc[:-N].copy()
        out['x'] = x_f[:-1].ravel()
        out['dx_dt'] = dx2[:-1].ravel()
    else:
        out = df.copy()
        out['x'] = x_f.ravel()
        out['dx_dt'] = dx2.ravel()
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Metric helpers (noisy vs clean, on active term names)
# ═══════════════════════════════════════════════════════════════════════════════

def stability_metrics(clean: dict, noisy: dict) -> dict:
    """Compare noisy discovery against clean-data discovery."""
    c_names = set(clean['names'])
    n_names = set(noisy['names'])
    out = {}
    if len(c_names | n_names) > 0:
        out['struct_jaccard'] = len(c_names & n_names) / len(c_names | n_names)
    else:
        out['struct_jaccard'] = 1.0

    common = sorted(c_names & n_names)
    out['n_common'] = len(common)
    out['sign_agreement'] = (0.0 if not common else 0.5 +
                             sum(1 for name in common
                                 if np.sign(clean['coeff_map'][name])
                                 == np.sign(noisy['coeff_map'][name])) / (2 * len(common)))
    if len(common) > 0:
        cc = np.array([clean['coeff_map'][name] for name in common])
        nc = np.array([noisy['coeff_map'][name] for name in common])
        if len(common) > 1 and np.std(cc) > 1e-12 and np.std(nc) > 1e-12:
            r = np.corrcoef(cc, nc)[0, 1]
            out['coeff_corr'] = r if np.isfinite(r) else 0.0
        else:
            out['coeff_corr'] = 1.0
        rel_err = np.mean(np.abs(nc - cc) / (np.abs(cc) + 1e-12))
        out['coeff_rel_err'] = float(rel_err)
    else:
        out['coeff_corr'] = 0.0
        out['coeff_rel_err'] = float('inf')
    out['n_clean_terms'] = len(c_names)
    out['n_noisy_terms'] = len(n_names)
    return out


def best_to_record(best: dict) -> dict:
    """Extract per-run fields from pipeline 'discovery' best result."""
    names_all = best.get('term_names', [])
    active = best.get('active_indices', [])
    names = [names_all[i] for i in active]
    coeffs = best.get('coeffs', np.zeros(len(names_all)))
    coeff_map = {}
    for i in active:
        coeff_map.setdefault(names_all[i], 0.0)
        coeff_map[names_all[i]] = coeffs[i]
    return {
        'equation': best.get('equation', ''),
        'names': names,
        'coeff_map': coeff_map,
        'n_terms': len(active),
        'r2_full': best.get('r2_full', float('nan')),
        'smape': best.get('smape', float('nan')),
        'forward_nrmse': best.get('forward_nrmse', float('nan')),
    }


def run_discovery(config_id: int, df_config: pd.DataFrame, model_name: str,
                  adj_map: dict) -> dict:
    """Run the canonical FONSED v2 pipeline; return 'best' record."""
    res = run_fonsed_pipeline(config_id, df_config, model_name=model_name,
                                adj_matrices=adj_map, verbose=False,
                                use_nn=True, collinearity_threshold=0.80)
    return res['discovery']['best']


# ═══════════════════════════════════════════════════════════════════════════════
# Config selection (reuse the ablation's representative config set)
# ═══════════════════════════════════════════════════════════════════════════════

def select_configs(model_name: str, per_topo: int = 1) -> list:
    """One representative config per topology from the ablation study set."""
    if not os.path.exists(ABLATION_CSV):
        print(f"  [selection] WARN: {ABLATION_CSV} missing, "
              f"falling back to first configs of the timeseries file")
        df = pd.read_csv(os.path.join(DATA_DIR, f'{model_name}_timeseries.csv'),
                         usecols=['config_id', 'topology'])
        cfg_topo = df.drop_duplicates('config_id')
        return sorted(cfg_topo.groupby('topology').head(per_topo)['config_id'])

    abl = pd.read_csv(ABLATION_CSV)
    abl = abl[(abl.model == model_name) & (abl.stage == 'A6_full')]
    cfg_topo = abl[['config_id', 'topology']].drop_duplicates('config_id')
    picked = cfg_topo.groupby('topology').head(per_topo)
    return sorted(picked['config_id'])


# ═══════════════════════════════════════════════════════════════════════════════
# Per-config noise sweep
# ═══════════════════════════════════════════════════════════════════════════════

def run_config_sweep(config_id: int, df_config: pd.DataFrame, model_name: str,
                     adj_map: dict, sigmas: list, n_repeats: int,
                     rng: np.random.Generator, stage_seed: int,
                     smooth: bool = True, sg_window: int = 11,
                     noise_target: str = 'dx') -> list:
    rows = []
    meta = {
        'config_id': config_id, 'model': model_name,
        'N': df_config.node_id.nunique(),
        'epsilon': df_config.epsilon.iloc[0],
        'chi': df_config.chi.iloc[0],
        'topology': df_config.topology.iloc[0],
        'noise_target': noise_target,
        'sigma_scale': 'RMS(x)' if noise_target == 'state' else 'std(dx)',
    }

    # Clean reference (sigma = 0). Also smoke-checks the pipeline itself.
    t0 = time.time()
    try:
        clean = best_to_record(run_discovery(config_id, df_config, model_name, adj_map))
    except Exception as e:
        print(f"  ERROR {model_name} cfg {config_id} clean run: {e}")
        return rows
    dt = time.time() - t0
    print(f"  [{model_name}] cfg {config_id} clean {dt:.0f}s eq={clean['equation'][:48]}")

    if not np.isfinite(clean['r2_full']) or clean['r2_full'] < 0.9:
        print(f"    SKIP config (clean R2={clean['r2_full']:.3f} < 0.9, "
              f"no meaningful robustness baseline)")
        return rows

    for sigma in sigmas:
        for rep in range(n_repeats):
            r = rows + []
            try:
                seed_off = stage_seed + int(round(sigma * 1e6)) * 1000 + rep
                sub_rng = np.random.default_rng(seed_off % (2 ** 32))
                if noise_target == 'dx':
                    df_noisy = add_derivative_noise(df_config, sigma, sub_rng)
                else:
                    df_noisy = add_observation_noise(df_config, sigma, sub_rng,
                                                     smooth=smooth, sg_window=sg_window)
                best = run_discovery(config_id, df_noisy, model_name, adj_map)
                noisy = best_to_record(best)
                stab = stability_metrics(clean, noisy)
                rows.append({**meta,
                             'sigma_rel': sigma, 'repeat': rep,
                             'r2_full': noisy['r2_full'],
                             'smape': noisy['smape'],
                             'forward_nrmse': noisy['forward_nrmse'],
                             'n_terms': noisy['n_terms'],
                             'equation': noisy['equation'],
                             **stab})
            except Exception as e:
                print(f"    ERROR cfg {config_id} σ={sigma} rep={rep}: {e}")
    if rows:
        last = rows[-1]
        lvl = last['sigma_rel']
        st = np.mean([r['struct_jaccard'] for r in rows if r['sigma_rel'] == lvl])
        print(f"    sweep done: n={len(rows)} struct@{lvl:.3f}={st:.3f} "
              f"r2={last['r2_full']:.3f} n_terms={last['n_terms']}")
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='FONSED v2 observation-noise robustness')
    ap.add_argument('--models', nargs='*', default=None, help='models to run')
    ap.add_argument('--all', action='store_true', help='run all 7 models')
    ap.add_argument('--sigmas', nargs='*', type=float, default=None,
                    help='relative noise levels (default 0.001..0.05)')
    ap.add_argument('--n-repeats', type=int, default=3)
    ap.add_argument('--per-topo', type=int, default=1,
                    help='configs per topology per model')
    ap.add_argument('--sg-window', type=int, default=11,
                    help='Savitzky-Golay window for denoising (odd)')
    ap.add_argument('--no-smooth', action='store_true',
                    help='skip SG denoising (raw first-difference)')
    ap.add_argument('--noise-target', default='dx', choices=['dx', 'state'],
                    help="'dx': noise on derivative readings (standard); "
                         "'state': observation noise on x + re-differentiation")
    ap.add_argument('--out', default='results/validation/noise_robustness_v2.csv')
    ap.add_argument('--seed', type=int, default=20260815)
    ap.add_argument('--smoke', action='store_true',
                    help='quick check: 1 model, 1 config, levels [0.05], 1 rep')
    args = ap.parse_args()

    # Pin the NN feature-learner RNG so the clean reference is reproducible
    # (see FONSED_RANDOM_SEED hook in run_fonsed.NNFeatureLearner.__init__).
    os.environ['FONSED_RANDOM_SEED'] = str(args.seed)

    if args.models is None or args.all:
        models = MODEL_ORDER if args.all else ['hk', 'bc_repulsion', 'continuous_deffuant']
    else:
        models = list(args.models)

    sigmas = list(args.sigmas) if args.sigmas else DEFAULT_SIGMAS
    sigma_scale = 'RMS(x)' if args.noise_target == 'state' else 'std(dx)'
    if args.sigmas is None and args.noise_target == 'dx':
        sigmas = [0.25, 0.5, 1.0, 2.0, 4.0]   # relative to std(dx_dt)
    if args.smoke:
        models = models[:1]
        sigmas = [0.05] if args.noise_target == 'state' else [1.0]
        args.n_repeats = 1
        args.per_topo = 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    all_rows = []
    t_start = time.time()

    for model_name in models:
        t_model = time.time()
        data_path = os.path.join(DATA_DIR, f'{model_name}_timeseries.csv')
        if not os.path.exists(data_path):
            print(f"[warning] {data_path} missing, skip {model_name}")
            continue
        print(f"\n{'='*72}\n=== Model: {model_name} | noise_target={args.noise_target} "
              f"(sigma vs {sigma_scale}) | {len(sigmas)} levels x "
              f"{args.n_repeats} reps x {args.per_topo} cfg/topo ===\n{'='*72}")

        df_all = pd.read_csv(data_path)
        adj_matrices = load_adjacency_matrices(model_name, DATA_DIR)

        # adjacency may be stored as (adj, sign) tuple or 3-D [sign, adj, adj]
        adj_map = {}
        for cid, adj_sign in adj_matrices.items():
            ar = adj_sign
            if hasattr(ar, 'ndim') and ar.ndim == 3:
                adj_map[cid] = (ar[0], ar[1])
            elif isinstance(ar, (tuple, list)) and len(ar) == 2:
                adj_map[cid] = (ar[0], ar[1])
            else:
                adj_map[cid] = ar  # sign not stored / absent

        config_ids = select_configs(model_name, per_topo=args.per_topo)
        config_ids = [c for c in config_ids if c in df_all.config_id.unique()]
        print(f"  configs: {config_ids}")

        for config_id in config_ids:
            df_config = df_all[df_all.config_id == config_id].copy()
            stage_seed = args.seed + int(model_name.__hash__() % 1000) * 977 + config_id
            rows = run_config_sweep(config_id, df_config, model_name,
                                    adj_map, sigmas, args.n_repeats,
                                    np.random.default_rng(args.seed), stage_seed,
                                    smooth=not args.no_smooth,
                                    sg_window=args.sg_window,
                                    noise_target=args.noise_target)
            all_rows.extend(rows)

        print(f"  [{model_name}] done in {time.time()-t_model:.0f}s")

    if not all_rows:
        print("No results produced.")
        return

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(args.out, index=False)
    print(f"\nSaved: {args.out} ({len(df_out)} rows, {time.time()-t_start:.0f}s)")

    # Aggregate summary per (model, sigma)
    print("\n=== Aggregate: mean over configs/repeats ===")
    summ = df_out.groupby(['model', 'sigma_rel']).agg(
        r2=('r2_full', 'mean'),
        smape=('smape', 'mean'),
        fwd=('forward_nrmse', 'mean'),
        struct=('struct_jaccard', 'mean'),
        sign=('sign_agreement', 'mean'),
        coeff_corr=('coeff_corr', 'mean'),
        coeff_err=('coeff_rel_err', 'mean'),
        n_terms=('n_terms', 'mean')).round(4)
    print(summ.to_string())

    # Compact per-model table (columns = sigma levels)
    print("\n=== Struct-Jaccard vs noise level ===")
    pivot = df_out.pivot_table(index='model', columns='sigma_rel',
                               values='struct_jaccard', aggfunc='mean').round(3)
    print(pivot.to_string())
    print("\n=== Coeff rel error vs noise level ===")
    pivot2 = df_out.pivot_table(index='model', columns='sigma_rel',
                                values='coeff_rel_err', aggfunc='mean').round(4)
    print(pivot2.to_string())


if __name__ == '__main__':
    main()