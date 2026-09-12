#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FONSED v2 Ablation Study (8 Stages)
===================================

A1 (Baseline): 关闭所有改进 - 使用原始STRidge (z-score归一化, 无稳定性选择, 无NN, 无前向模拟)
A2 (w/o L1-Norm): 强制使用 no_l1_norm
A3 (w/o Stability): 强制使用 no_stability
A4 (w/o NN-Features): 设置 use_nn_library=False
A5 (w/o Forward-Sim): 强制使用 no_forward
A6 (Full): 完整 FONSED v2
A7 (skip-const L1): 跳过常数项 L1 归一化
A8 (w/o decompose): 关闭算子分解特征 (L_w_*_pos/_neg 等)

每一行额外输出 ground-truth 指标: coefficient_error / structural_consistency /
term_overlap / sign_agreement / forward_finiteness;最后 A6 vs 各 off-stage 的
配对 Wilcoxon 检验 (ablation_wilcoxon.csv)。

Usage:
    python run_ablation_study.py --data-dir D:/OpinionPolarization/timeseries
"""

import argparse
import csv
import os
import sys
import time
import traceback
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_fonsed import FONSED, preprocess_data, interaction_mask, load_adjacency_matrices, compute_operators_with_real_epsilon, NetworkOperators, run_fonsed_pipeline
from run_baseline_comparison import evaluate_against_ground_truth

# ═══════════════════════════════════════════════════════════════════════════════
# Ablation stage configurations
# ═══════════════════════════════════════════════════════════════════════════════

ABLATION_STAGES = {
    'A1_baseline': {
        'description': '关闭所有改进: 使用原始STRidge (z-score归一化, 无稳定性选择, 无NN, 无前向模拟)',
        'ablation_mode': 'no_l1_norm',  # Will be overridden
        'use_nn_library': False,
        'no_stability': True,
        'no_forward': True,
        'no_l1_norm': True,
    },
    'A2_no_l1_norm': {
        'description': '关闭L1归一化: 直接对原始特征做阈值化',
        'ablation_mode': 'no_l1_norm',
        'use_nn_library': True,
        'no_stability': False,
        'no_forward': False,
        'no_l1_norm': True,
    },
    'A3_no_stability': {
        'description': '关闭稳定性选择: 只保留单次STRidge结果',
        'ablation_mode': 'no_stability',
        'use_nn_library': True,
        'no_stability': True,
        'no_forward': False,
        'no_l1_norm': False,
    },
    'A4_no_nn': {
        'description': '关闭NN特征: 使用预定义固定库',
        'ablation_mode': None,
        'use_nn_library': False,
        'no_stability': False,
        'no_forward': False,
        'no_l1_norm': False,
    },
    'A5_no_forward': {
        'description': '关闭前向模拟: 仅用R²选择方程',
        'ablation_mode': 'no_forward',
        'use_nn_library': True,
        'no_stability': False,
        'no_forward': True,
        'no_l1_norm': False,
    },
    'A6_full': {
        'description': '完整FONSED v2 (所有组件)',
        'ablation_mode': None,
        'use_nn_library': True,
        'no_stability': False,
        'no_forward': False,
        'no_l1_norm': False,
    },
    'A7_skip_const': {
        'description': '跳过常数项的L1归一化: 保留L1防尺度偏差,但不缩放常数项(消除常数项偏置)',
        'ablation_mode': None,
        'use_nn_library': True,
        'no_stability': False,
        'no_forward': False,
        'no_l1_norm': False,
        'skip_constant': True,
    },
    'A8_no_decompose': {
        'description': '关闭算子分解: 不生成 L_w_*_pos/_neg 等分解特征,NN库只能看到未分解的组合算子',
        'ablation_mode': 'no_decompose',
        'use_nn_library': True,
        'no_stability': False,
        'no_forward': False,
        'no_l1_norm': False,
    },
}

# Wilcoxon comparison: A6_full vs each ablation-off stage, per metric.
# Metric direction: +1 = higher is better, -1 = lower is better.
WILCOXON_METRICS = [
    ('r2_full', 1),
    ('r2_cv', 1),
    ('coefficient_error', -1),
    ('structural_consistency', 1),
    ('term_overlap', 1),
    ('forward_finiteness', 1),
    ('smape_active', -1),
    ('n_terms', -1),
]
OFF_STAGES = ['A2_no_l1_norm', 'A3_no_stability', 'A4_no_nn',
              'A5_no_forward', 'A8_no_decompose']

# Per-config CSV columns (single source of truth for both writers).
FIELDNAMES = ['config_id', 'model', 'stage', 'N', 'epsilon', 'chi',
              'f_negative', 'topology', 'equation', 'r2_full', 'r2_cv',
              'n_terms', 'forward_stability', 'forward_nrmse', 'smape',
              'smape_active', 'forward_finiteness', 'coefficient_error',
              'structural_consistency', 'term_overlap', 'sign_agreement',
              'success_rate', 'n_true_terms']


def run_single_config_ablation(config_id, df_config, model_name, adj_matrix,
                                sign_matrix, stage_name, stage_config, verbose=False):
    """Run a single ablation configuration.

    This delegates to ``run_fonsed_pipeline`` so the ablation reuses the
    EXACT same preprocessing as the full method (multi-timestep reshape,
    async/sync handling, clipping detection, dx selection). Previously the
    ablation duplicated a simplified preprocessing that fed the flattened
    all-timestep vector into the per-timestep network operators, which crashed
    and produced invalid forward-simulation metrics.
    """
    try:
        # Build adjacency dict keyed by config_id (matches npz structure)
        adj_matrices = None
        if adj_matrix is not None:
            if sign_matrix is not None:
                adj_matrices = {config_id: (adj_matrix, sign_matrix)}
            else:
                adj_matrices = {config_id: adj_matrix}

        use_nn = stage_config.get('use_nn_library', True)
        ablation_mode = stage_config.get('ablation_mode')

        result = run_fonsed_pipeline(
            config_id, df_config, model_name=model_name,
            adj_matrices=adj_matrices, verbose=verbose, use_nn=use_nn,
            ablation_mode=ablation_mode,
            no_stability=stage_config.get('no_stability', False),
            no_forward=stage_config.get('no_forward', False),
            no_l1_norm=stage_config.get('no_l1_norm', False),
            skip_constant=stage_config.get('skip_constant', False),
        )

        best = result['discovery']['best']
        equation = best.get('equation', '0')
        r2_full = best.get('r2_full', 0.0)
        r2_cv = best.get('r2_cv', 0.0)
        n_terms = len(best.get('active_indices', []))
        forward_stability = best.get('forward_stability', float('inf'))
        forward_nrmse = best.get('forward_nrmse', float('inf'))
        smape = best.get('smape', float('nan'))
        smape_active = best.get('smape_active', float('nan'))
        forward_finiteness = 1.0 if np.isfinite(forward_nrmse) else 0.0

        # Ground-truth evaluation: coefficient-precision & structure axes.
        # Reuses the SAME gt-equation / coefficient-error / SC / term-overlap
        # machinery as the baseline comparison so ablation rows are directly
        # comparable with the FONSED baseline numbers.
        eps_val = df_config['epsilon'].iloc[0] if 'epsilon' in df_config.columns else -1.0
        gt = {}
        try:
            method_result = {
                'term_names': best.get('term_names', []),
                'coeffs': np.asarray(best.get('coeffs', []), dtype=float),
                'active_indices': best.get('active_indices', []),
                'r2': r2_full,
                'n_terms': n_terms,
                'forward_nrmse': forward_nrmse,
            }
            gt = evaluate_against_ground_truth(method_result, model_name,
                                               float(eps_val))
        except Exception as e:
            if verbose:
                print(f"    [gt-eval failed: {e}]")

        return {
            'config_id': config_id,
            'model': model_name,
            'stage': stage_name,
            'N': len(df_config['node_id'].unique()),
            'epsilon': eps_val,
            'chi': df_config['chi'].iloc[0] if 'chi' in df_config.columns else 0.0,
            'f_negative': df_config['f_negative'].iloc[0] if 'f_negative' in df_config.columns else 0.0,
            'topology': df_config['topology'].iloc[0] if 'topology' in df_config.columns else 'unknown',
            'equation': equation,
            'r2_full': r2_full,
            'r2_cv': r2_cv,
            'n_terms': n_terms,
            'forward_stability': forward_stability,
            'forward_nrmse': forward_nrmse,
            'smape': smape,
            'smape_active': smape_active,
            'forward_finiteness': forward_finiteness,
            'coefficient_error': gt.get('coefficient_error', float('nan')),
            'structural_consistency': gt.get('structural_consistency', float('nan')),
            'term_overlap': gt.get('term_overlap', float('nan')),
            'sign_agreement': gt.get('sign_agreement', float('nan')),
            'success_rate': gt.get('success_rate', float('nan')),
            'n_true_terms': gt.get('n_true_terms', 0),
        }

    except Exception as e:
        if verbose:
            print(f"Error in config {config_id}, stage {stage_name}: {e}")
            traceback.print_exc()
        return None


def run_model_ablation(model_name, data_dir, output_dir, config_ids=None, verbose=False):
    """Run ablation study for a single model."""

    print(f"\n{'='*80}")
    print(f"Running ablation study for: {model_name}")
    print(f"{'='*80}")

    # Load data
    data_path = os.path.join(data_dir, f'{model_name}_timeseries.csv')
    if not os.path.exists(data_path):
        print(f"Data file not found: {data_path}")
        return []

    # Load adjacency matrices
    adj_matrices = load_adjacency_matrices(model_name, data_dir)

    # Read data
    df_all = pd.read_csv(data_path)

    # Get unique configs
    if 'config_id' not in df_all.columns:
        print(f"No config_id column in data")
        return []

    all_config_ids = df_all['config_id'].unique()
    if config_ids is not None:
        config_ids = [c for c in config_ids if c in all_config_ids]
    else:
        config_ids = sorted(all_config_ids)

    print(f"Total configs: {len(config_ids)}")

    results = []
    start_time = time.time()

    for i, cid in enumerate(config_ids):
        df_config = df_all[df_all['config_id'] == cid].copy()

        if len(df_config) == 0:
            continue

        # Get adjacency & sign matrices for this config (keyed by config_id in npz)
        adj_matrix = None
        sign_matrix = None
        if adj_matrices is not None and cid in adj_matrices:
            adj_sign = adj_matrices[cid]
            if hasattr(adj_sign, 'ndim') and adj_sign.ndim == 3:
                # (2, N, N) -> [0]=adj, [1]=sign
                adj_matrix = adj_sign[0]
                sign_matrix = adj_sign[1]
            elif isinstance(adj_sign, (tuple, list)) and len(adj_sign) == 2:
                adj_matrix = adj_sign[0]
                sign_matrix = adj_sign[1]
            else:
                adj_matrix = adj_sign

        # Run each ablation stage
        for stage_name, stage_config in ABLATION_STAGES.items():
            if verbose:
                print(f"  Config {cid} ({i+1}/{len(config_ids)}), Stage {stage_name}...")

            result = run_single_config_ablation(
                config_id=cid,
                df_config=df_config,
                model_name=model_name,
                adj_matrix=adj_matrix,
                sign_matrix=sign_matrix,
                stage_name=stage_name,
                stage_config=stage_config,
                verbose=verbose
            )

            if result is not None:
                results.append(result)

        # Progress update
        if (i + 1) % 10 == 0 or (i + 1) == len(config_ids):
            elapsed = time.time() - start_time
            print(f"  Progress: {i+1}/{len(config_ids)} configs, {elapsed/60:.1f} min")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'{model_name}_ablation_v2.csv')

    if results:
        os.makedirs(output_dir, exist_ok=True)
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(results)

        print(f"\nResults saved to: {output_file}")
        print(f"Total results: {len(results)}")

        # Print summary
        print(f"\n--- {model_name} Ablation Summary ---")
        for stage_name in ABLATION_STAGES.keys():
            stage_results = [r for r in results if r['stage'] == stage_name]
            if stage_results:
                pass_rate = sum(1 for r in stage_results if r['r2_full'] >= 0.95) / len(stage_results) * 100
                avg_r2 = sum(r['r2_full'] for r in stage_results) / len(stage_results)
                print(f"  {stage_name}: {pass_rate:.1f}% pass rate, avg R2={avg_r2:.4f}")

    return results


def run_wilcoxon_comparison(df, output_dir):
    """Paired Wilcoxon signed-rank test: A6_full vs each ablation-off stage.

    For every config (pair on config_id x model) and every metric we compute
    the directional difference A6 − off. ``improve_pct`` is the fraction of
    configs where A6 beats its ablation-off stage along the metric's direction
    (+1 = higher better, −1 = lower better); ``wilcoxon_p`` is the two-sided
    p-value (NaN when <2 non-zero differences or all pairs identical). Writes
    ``ablation_wilcoxon.csv`` with per-metric rows, aggregated over all models
    AND per model, so the "which component drives which axis" story is backed
    by a statistical test instead of a mean.
    """
    from scipy.stats import wilcoxon

    out_path = os.path.join(output_dir, 'ablation_wilcoxon.csv')
    rows = []
    for group in ['all'] + sorted(df.model.unique()):
        g = df if group == 'all' else df[df.model == group]
        a6 = g[g.stage == 'A6_full'].set_index(['config_id', 'model'])
        if len(a6) == 0:
            continue
        for off_stage in OFF_STAGES:
            off = g[g.stage == off_stage].set_index(['config_id', 'model'])
            common = a6.index.intersection(off.index)
            if len(common) < 2:
                continue
            A = a6.loc[common]
            B = off.loc[common]
            for metric, direction in WILCOXON_METRICS:
                if metric not in A.columns or metric not in B.columns:
                    continue
                a = A[metric].to_numpy(dtype=float)
                b = B[metric].to_numpy(dtype=float)
                valid = np.isfinite(a) & np.isfinite(b)
                if valid.sum() < 2:
                    continue
                ar, br = a[valid], b[valid]
                d = ar - br
                nnz = int(np.count_nonzero(d))
                if nnz >= 2:
                    try:
                        _, p = wilcoxon(ar, br)  # two-sided
                    except ValueError:
                        p = np.nan
                else:
                    p = np.nan
                improved = int(np.sum((d * direction) > 0))
                rows.append({
                    'group': group,
                    'off_stage': off_stage,
                    'metric': metric,
                    'direction': direction,
                    'n_pairs': int(len(ar)),
                    'n_nonzero': nnz,
                    'median_a6': float(np.median(ar)),
                    'median_off': float(np.median(br)),
                    'delta_median': float(np.median(d)),
                    'improve_pct': 100.0 * improved / len(ar),
                    'wilcoxon_p': float(p) if np.isfinite(p) else np.nan,
                    'sig_005': 1 if (np.isfinite(p) and p < 0.05) else 0,
                })

    out_df = pd.DataFrame(rows)
    if len(out_df) == 0:
        print("  [!] Wilcoxon comparison: no paired rows (A6 vs off stages)")
        return
    out_df.to_csv(out_path, index=False)
    print(f"\nWilcoxon comparison saved to: {out_path} ({len(out_df)} rows)")

    # Human-readable summary: all-model aggregate, per off-stage.
    lbl = {'A2_no_l1_norm': 'w/o L1-norm', 'A3_no_stability': 'w/o stability',
           'A4_no_nn': 'w/o NN', 'A5_no_forward': 'w/o forward',
           'A8_no_decompose': 'w/o decompose'}
    print(f"\n{'='*100}")
    print("Wilcoxon: A6_full minus off-stage (all models, delta_median)")
    print("  d>0 & improve%>50 => full method wins on that metric's axis")
    print(f"{'='*100}")
    agg = out_df[out_df.group == 'all']
    for off_stage in OFF_STAGES:
        sub = agg[agg.off_stage == off_stage]
        if sub.empty:
            continue
        print(f"\n  [{lbl.get(off_stage, off_stage)}]")
        for _, r in sub.iterrows():
            arrow = '>' if (r.delta_median * r.direction) > 0 else '<'
            sig = '*' if r.sig_005 else ' '
            print(f"    {r.metric:22s} A6={r.median_a6:9.4f} off={r.median_off:9.4f}"
                  f" Δ={r.delta_median:+9.4f} {arrow} improve={r.improve_pct:5.1f}%"
                  f" p={r.wilcoxon_p:.4f}{sig}")


def main():
    parser = argparse.ArgumentParser(description='FONSED v2 Ablation Study (5 Stages)')
    parser.add_argument('--model', nargs='+', default=None,
                        help='Models to run (default: all)')
    parser.add_argument('--data-dir', type=str,
                        default='D:/Opinion Polarization/timeseries',
                        help='Path to timeseries data directory')
    parser.add_argument('--output', type=str,
                        default='results/ablation_v3_blockcv',
                        help='Output directory')
    parser.add_argument('--config-file', type=str,
                        default='results/representative_configs.csv',
                        help='Path to representative configs file')
    parser.add_argument('--n-configs', type=int, default=None,
                        help='Number of configs per model (default: all from config file)')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')

    args = parser.parse_args()

    # Default models
    if args.model is None:
        args.model = ['altafini', 'friedkin_johnsen', 'degroot_friedkin',
                       'hk', 'continuous_deffuant', 'bc_repulsion',
                       'relative_agreement']

    print(f"\n{'='*80}")
    print(f"FONSED v2 Ablation Study (5 Stages)")
    print(f"{'='*80}")
    print(f"Models: {args.model}")
    print(f"Data dir: {args.data_dir}")
    print(f"Output dir: {args.output}")
    print(f"Config file: {args.config_file}")

    # Load representative configs if available
    config_ids_by_model = {}
    if os.path.exists(args.config_file):
        print(f"\nLoading representative configs from: {args.config_file}")
        with open(args.config_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = row['model']
                cid = int(row['config_id'])
                if model not in config_ids_by_model:
                    config_ids_by_model[model] = []
                config_ids_by_model[model].append(cid)

        for model, cids in config_ids_by_model.items():
            print(f"  {model}: {len(cids)} configs")
    else:
        print(f"\nWarning: Config file not found: {args.config_file}")
        print("Will use all configs from data files")

    # Run ablation for each model
    all_results = []
    for model_name in args.model:
        config_ids = config_ids_by_model.get(model_name, None)
        if args.n_configs and config_ids:
            config_ids = config_ids[:args.n_configs]

        results = run_model_ablation(
            model_name=model_name,
            data_dir=args.data_dir,
            output_dir=args.output,
            config_ids=config_ids,
            verbose=args.verbose
        )
        all_results.extend(results)

    # Save combined results
    if all_results:
        combined_file = os.path.join(args.output, 'ablation_v2_all.csv')

        with open(combined_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(all_results)

        print(f"\n{'='*80}")
        print(f"Combined results saved to: {combined_file}")
        print(f"Total results: {len(all_results)}")

        # Print overall summary
        print(f"\n{'='*80}")
        print(f"Overall Ablation Summary")
        print(f"{'='*80}")
        for stage_name in ABLATION_STAGES.keys():
            stage_results = [r for r in all_results if r['stage'] == stage_name]
            if stage_results:
                pass_rate = sum(1 for r in stage_results if r['r2_full'] >= 0.95) / len(stage_results) * 100
                avg_r2 = sum(r['r2_full'] for r in stage_results) / len(stage_results)
                print(f"  {stage_name}: {pass_rate:.1f}% pass rate, avg R2={avg_r2:.4f} ({len(stage_results)} configs)")

        # Paired Wilcoxon (component → challenge-axis attribution)
        run_wilcoxon_comparison(pd.DataFrame(all_results), args.output)


if __name__ == '__main__':
    import pandas as pd
    main()
