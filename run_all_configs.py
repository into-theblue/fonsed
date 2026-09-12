#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Full-coverage FONSED v3 discovery over ALL configs in the stored timeseries
==========================================================================

Runs the FINAL pipeline (``run_fonsed_pipeline``, post r2_cv fixes) on every
config_id present in the stored (D-drive) timeseries, evaluating each result
against the ground-truth equation with the same machinery as the baseline
comparison.  This is what legacy ``results/nased_v2`` was — but with the fixed
pipeline and full metric columns (coefficient_error, structural_consistency,
term_overlap, sign_agreement, ...), so the full-size table is directly
comparable with the 253-config ablation/baseline rows.

Storage counts:  altafini/degroot_friedkin/friedkin_johnsen = 216 configs,
hk/continuous_deffuant/relative_agreement/bc_repulsion = 864 configs
(~4104 total, ~10-11h serial; parallelize by model or by --split).

Design:
  * incremental CSV writes (append row as it finishes) => hard-kill safe;
    on restart, already-finished configs are skipped (= resume).
  * one row per (model, config_id), stage column = 'FULL' (same FIELDNAMES as
    the ablation so the two tables stitch together).
  * ``--num-splits N --split-id k`` splits the sorted config list by index
    modulo N so one model can be sharded across several processes.
  * ``FONSED_RANDOM_SEED`` env consumed by the NN feature learner; set to 42
    for the deterministic paper run.

Usage (server, one process per model / shard):
    PYTHONIOENCODING=utf-8 FONSED_RANDOM_SEED=42 python run_all_configs.py \
        --model hk --data-dir timeseries --output results/nased_v3_full
    # shard example for a long model:
    python run_all_configs.py --model hk --num-splits 4 --split-id 0 ...
Smoke:
    python run_all_configs.py --smoke
"""

import argparse
import os
import sys
import time
import csv
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_fonsed import run_fonsed_pipeline
from run_curriculum_discovery import load_adjacency_matrices
from run_baseline_comparison import evaluate_against_ground_truth

DEFAULT_DATA_DIR = 'D:/Opinion Polarization/timeseries'
MODEL_ORDER = ['altafini', 'friedkin_johnsen', 'degroot_friedkin',
               'hk', 'bc_repulsion', 'continuous_deffuant', 'relative_agreement']

FIELDNAMES = ['config_id', 'model', 'stage', 'N', 'epsilon', 'chi',
              'f_negative', 'topology', 'equation', 'r2_full', 'r2_cv',
              'n_terms', 'forward_stability', 'forward_nrmse', 'smape',
              'smape_active', 'forward_finiteness', 'coefficient_error',
              'structural_consistency', 'term_overlap', 'sign_agreement',
              'success_rate', 'n_true_terms']


def run_one(config_id, df_config, model_name, adj_map, verbose=False):
    """Single config through the final pipeline + ground-truth eval.

    Mirrors run_ablation_study.run_single_config_ablation exactly.
    """
    result = run_fonsed_pipeline(
        config_id, df_config, model_name=model_name,
        adj_matrices=adj_map, verbose=False, use_nn=True)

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
        gt = evaluate_against_ground_truth(method_result, model_name, float(eps_val))
    except Exception as e:
        if verbose:
            print(f"    [gt-eval failed: {e}]")

    return {
        'config_id': config_id,
        'model': model_name,
        'stage': 'FULL',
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


def run_model(model_name, data_dir, output_dir, num_splits=1, split_id=0,
              max_configs=None, verbose=True):
    """Run every config of one model (optionally a modulo shard of it)."""
    data_path = os.path.join(data_dir, f'{model_name}_timeseries.csv')
    if not os.path.exists(data_path):
        print(f"[skip] {data_path} missing")
        return 0

    df_all = pd.read_csv(data_path)
    config_ids = sorted(df_all['config_id'].unique())
    if max_configs is not None and len(config_ids) > max_configs:
        config_ids = config_ids[:max_configs]
    if num_splits > 1:
        config_ids = [c for i, c in enumerate(config_ids) if i % num_splits == split_id]
        print(f"  shard {split_id}/{num_splits}: {len(config_ids)} configs")
    else:
        print(f"  full: {len(config_ids)} configs")

    adj_matrices = load_adjacency_matrices(model_name, data_dir)
    adj_map = {}
    for cid, adj_sign in adj_matrices.items():
        ar = adj_sign
        if hasattr(ar, 'ndim') and ar.ndim == 3:
            adj_map[cid] = (ar[0], ar[1])
        elif isinstance(ar, (tuple, list)) and len(ar) == 2:
            adj_map[cid] = (ar[0], ar[1])
        else:
            adj_map[cid] = ar

    # resume: skip configs already in the model file
    out_path = os.path.join(output_dir, f'{model_name}_nased_v3.csv')
    done = set()
    if os.path.exists(out_path):
        try:
            done = set(pd.read_csv(out_path, usecols=['config_id'])['config_id'])
        except Exception:
            done = set()
        todo = [c for c in config_ids if c not in done]
    else:
        todo = config_ids
    print(f"  resume: {len(done)} done, {len(todo)} to run -> {out_path}")

    if not todo:
        return 0

    os.makedirs(output_dir, exist_ok=True)
    new_file = not os.path.exists(out_path)
    f = open(out_path, 'a', newline='', encoding='utf-8')
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()
        f.flush()

    n_ok, n_bad, t0 = 0, 0, time.time()
    for i, cid in enumerate(todo):
        t_cfg = time.time()
        df_config = df_all[df_all['config_id'] == cid]
        try:
            row = run_one(cid, df_config, model_name, adj_map)
            n_ok += 1
        except Exception as e:
            row = {k: float('nan') for k in FIELDNAMES}
            row['config_id'] = cid
            row['model'] = model_name
            row['stage'] = 'FULL'
            n_bad += 1
            if verbose:
                print(f"    [ERROR] cfg {cid}: {str(e)[:200]}")
        writer.writerow(row)
        f.flush()
        # only transient progress; keep stdout unambiguous
        r2v = row.get('r2_full', float('nan'))
        r2s = f"{r2v:.4f}" if isinstance(r2v, (int, float)) and np.isfinite(r2v) else "ERR"
        if (i + 1) % 20 == 0 or (i + 1) == len(todo):
            el = time.time() - t0
            eta = el / (i + 1) * (len(todo) - i - 1)
            print(f"  [{model_name}] {i+1}/{len(todo)} cfg {cid}: "
                  f"R2={r2s} ({el/60:.1f}min, ETA {eta/60:.1f}min, ok={n_ok} err={n_bad})")

    f.close()
    print(f"  [{model_name}] done in {(time.time()-t0)/60:.1f}min: "
          f"{n_ok} ok, {n_bad} errors -> {out_path}")
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description='Full-coverage FONSED v3 discovery')
    ap.add_argument('--model', nargs='+', default=MODEL_ORDER)
    ap.add_argument('--data-dir', default=DEFAULT_DATA_DIR)
    ap.add_argument('--output', default='results/nased_v3_full')
    ap.add_argument('--num-splits', type=int, default=1)
    ap.add_argument('--split-id', type=int, default=0)
    ap.add_argument('--smoke', action='store_true',
                    help='run first config of each model only')
    args = ap.parse_args()

    models = args.model
    if args.smoke:
        os.environ.setdefault('FONSED_RANDOM_SEED', str(20260815))

    t_start = time.time()
    for m in models:
        print(f"\n{'='*70}\n=== Model: {m} (data={args.data_dir})\n{'='*70}")
        run_model(m, args.data_dir, args.output,
                  num_splits=args.num_splits, split_id=args.split_id,
                  max_configs=1 if args.smoke else None)
    print(f"\nAll done in {(time.time()-t_start)/60:.1f}min. "
          f"Outputs in {args.output}")


if __name__ == '__main__':
    main()