#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
时间序列数据生成 — Friedkin-Johnsen & DeGroot 模型
===================================================

为ODE方程发现生成节点级时间序列数据。
这两个模型是意见动力学的基础模型，不含signed边。

Usage:
    python generate_timeseries_fj_degroot.py                     # 全部模型
    python generate_timeseries_fj_degroot.py --models friedkin_johnsen  # 指定模型
    python generate_timeseries_fj_degroot.py --test              # 快速测试
    python generate_timeseries_fj_degroot.py --workers 4         # 指定并行数
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import networkx as nx
from multiprocessing import Pool, cpu_count

def log(msg):
    print(msg, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.network_models import generate_network, compute_network_stats
from src.models.extended_models import MODEL_REGISTRY


# ═══════════════════════════════════════════════════════════════════════════════
# 参数网格（与原脚本一致）
# ═══════════════════════════════════════════════════════════════════════════════

PARAM_GRID = {
    'N_values': [100, 200],
    'avg_k_values': [6, 12],
    'topologies': ['ER', 'BA', 'WS'],
    'chi_values': [0.0, 0.1, 0.2],
    # Note: f_neg not applicable for unsigned models (FJ, DeGroot)
}

MODEL_DEFAULTS = {
    'friedkin_johnsen': {'lambda_suscept': 0.7, 'max_iter': 300, 'epsilon': -1},
    'degroot': {'max_iter': 500, 'epsilon': -1},
}

N_SEEDS = 2
RECORD_INTERVAL = 1
CHECKPOINT_INTERVAL = 20


# ═══════════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def compute_node_features(G, x_t):
    """计算每个节点的邻居特征（无符号版本）。"""
    N = len(x_t)
    clustering = nx.clustering(G)

    x_mean = np.zeros(N)
    k_total = np.zeros(N, dtype=int)

    for i in range(N):
        neighbors = list(G.neighbors(i))
        k_total[i] = len(neighbors)
        x_mean[i] = np.mean(x_t[neighbors]) if neighbors else x_t[i]

    # For unsigned models: x_pos_mean = x_neg_mean = x_mean, k_pos = k_total, k_neg = 0
    # This ensures compatibility with equation discovery script
    return {
        'x_mean': x_mean,
        'x_pos_mean': x_mean,  # same as x_mean for unsigned models
        'x_neg_mean': x_mean,  # same as x_mean for unsigned models
        'k_total': k_total,
        'k_pos': k_total,      # all neighbors are "positive" for unsigned models
        'k_neg': np.zeros(N, dtype=int),  # no negative neighbors
        'clustering': np.array([clustering[i] for i in range(N)]),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 单次仿真
# ═══════════════════════════════════════════════════════════════════════════════

def run_single_timeseries(args):
    """
    生成单次仿真的节点级时间序列。

    Parameters
    ----------
    args : tuple
        (model_name, N, avg_k, topo, chi, seed, config_id)

    Returns
    -------
    rows : list of dict  或  (rows, adj_matrix, error_msg)
    """
    model_name, N, avg_k, topo, chi, seed, config_id = args

    try:
        G = generate_network(N, avg_k, topo, seed=seed)

        defaults = MODEL_DEFAULTS[model_name].copy()
        max_iter = defaults.pop('max_iter')

        kwargs = {
            'stubborn_fraction': chi,
            'seed': seed,
        }
        if 'lambda_suscept' in defaults:
            kwargs['lambda_suscept'] = defaults['lambda_suscept']

        model = MODEL_REGISTRY[model_name](G, **kwargs)
        result = model.run(max_iter=max_iter, tol=1e-8,
                           record_opinions=True, record_interval=RECORD_INTERVAL)

        history = result.get('history', result.get('opinions_history'))
        if history is None:
            return [], None, f"config_id={config_id}: no history key"
        T = len(history)
        if T < 2:
            return [], None, None

        stats = compute_network_stats(G)
        stubborn_mask = model.stubborn_mask
        degrees = np.array([d for _, d in G.degree()])
        h = float(np.std(degrees) / np.mean(degrees)) if np.mean(degrees) > 0 else 0.0

        # 保存邻接矩阵和符号矩阵（无符号模型，sign矩阵全为1）
        adj_matrix = nx.to_numpy_array(G)
        np.fill_diagonal(adj_matrix, True)  # Self-loops for model consistency
        sign_matrix = np.ones((N, N))  # 无符号模型，所有边为正

        rows = []
        for t in range(T - 1):
            x_t = history[t]
            x_t1 = history[t + 1]
            dx_dt = x_t1 - x_t
            psi_t = float(4.0 * np.var(x_t))
            node_feats = compute_node_features(G, x_t)

            for i in range(N):
                rows.append({
                    'config_id': config_id,
                    'model': model_name,
                    't': t,
                    'node_id': i,
                    'x': float(x_t[i]),
                    'dx_dt': float(dx_dt[i]),
                    'x_pos_mean': float(node_feats['x_pos_mean'][i]),
                    'x_neg_mean': float(node_feats['x_neg_mean'][i]),
                    'k_pos': int(node_feats['k_pos'][i]),
                    'k_neg': int(node_feats['k_neg'][i]),
                    'k_total': int(node_feats['k_total'][i]),
                    'clustering': float(node_feats['clustering'][i]),
                    'is_stubborn': bool(stubborn_mask[i]),
                    'N': N,
                    'avg_k': float(stats['avg_k']),
                    'topology': topo,
                    'chi': chi,
                    'f_negative': 0.0,  # unsigned models have no negative edges
                    'epsilon': -1,  # not applicable for FJ/DeGroot
                    'degree_heterogeneity': h,
                    'polarization_t': psi_t,
                })

        return rows, (adj_matrix, sign_matrix), None

    except Exception as e:
        return [], None, f"config_id={config_id}: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 配置生成
# ═══════════════════════════════════════════════════════════════════════════════

def generate_configs(model_name, test_mode=False):
    """生成所有仿真配置。"""
    if test_mode:
        grid = {
            'N_values': [100],
            'avg_k_values': [8],
            'topologies': ['ER'],
            'chi_values': [0.0, 0.2],
        }
        n_seeds = 1
    else:
        grid = PARAM_GRID
        n_seeds = N_SEEDS

    configs = []
    config_id = 0

    for N in grid['N_values']:
        for avg_k in grid['avg_k_values']:
            for topo in grid['topologies']:
                for chi in grid['chi_values']:
                    for seed_idx in range(n_seeds):
                        import hashlib
                        base_seed = int.from_bytes(
                            hashlib.md5(f"{model_name}_{config_id}".encode()).digest()[:4],
                            'little') % (2**31)
                        seed = base_seed + seed_idx
                        configs.append((
                            model_name, N, avg_k, topo, chi,
                            seed, config_id
                        ))
                    config_id += 1

    return configs


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpoint 管理
# ═══════════════════════════════════════════════════════════════════════════════

def get_checkpoint_path(model_name, output_dir):
    return os.path.join(output_dir, f'{model_name}_timeseries.csv')


def get_progress_path(model_name, output_dir):
    return os.path.join(output_dir, f'{model_name}_progress.json')


def save_checkpoint(rows, completed_ids, model_name, output_dir):
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(get_checkpoint_path(model_name, output_dir), index=False)

    progress = {
        'completed_ids': sorted(list(completed_ids)),
        'n_rows': len(rows),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(get_progress_path(model_name, output_dir), 'w') as f:
        json.dump(progress, f)


def load_checkpoint(model_name, output_dir):
    csv_path = get_checkpoint_path(model_name, output_dir)
    progress_path = get_progress_path(model_name, output_dir)

    rows = []
    completed_ids = set()

    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            rows = df.to_dict('records')
        except Exception:
            pass

    if os.path.exists(progress_path):
        try:
            with open(progress_path) as f:
                progress = json.load(f)
            completed_ids = set(progress.get('completed_ids', []))
        except Exception:
            pass

    return rows, completed_ids


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_model_timeseries(model_name, workers, output_dir, test_mode=False, resume=False):
    configs = generate_configs(model_name, test_mode)
    n_configs = len(configs)

    all_rows = []
    completed_ids = set()
    if resume:
        all_rows, completed_ids = load_checkpoint(model_name, output_dir)
        if completed_ids:
            log(f"  恢复checkpoint: 已完成 {len(completed_ids)} configs, {len(all_rows):,} rows")

    remaining = [c for c in configs if c[6] not in completed_ids]

    log(f"\n{'='*60}")
    log(f"Model: {model_name.upper()}")
    log(f"Total configs: {n_configs} | Remaining: {len(remaining)}")
    log(f"Workers: {workers}")
    log(f"{'='*60}")

    if not remaining:
        log(f"  [{model_name}] 全部已完成!")
        return get_checkpoint_path(model_name, output_dir), len(all_rows)

    start_time = time.time()
    errors = []
    done_in_session = 0

    adj_matrices = {}

    if workers == 1:
        for i, config in enumerate(remaining):
            rows, matrices, err = run_single_timeseries(config)
            if err:
                errors.append(err)
            all_rows.extend(rows)
            if matrices is not None:
                adj_matrices[config[6]] = matrices
            completed_ids.add(config[6])
            done_in_session += 1

            if done_in_session % 5 == 0 or done_in_session == len(remaining):
                elapsed = time.time() - start_time
                rate = done_in_session / elapsed
                eta = (len(remaining) - done_in_session) / rate if rate > 0 else 0
                log(f"  [{model_name}] {done_in_session}/{len(remaining)} configs | "
                    f"{len(all_rows):,} rows | "
                    f"{rate:.1f} cfg/s | ETA: {eta/60:.1f}min | "
                    f"errors: {len(errors)}")

            if done_in_session % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(all_rows, completed_ids, model_name, output_dir)
    else:
        with Pool(workers) as pool:
            for i, (rows, matrices, err) in enumerate(
                    pool.imap(run_single_timeseries, remaining)):
                if err:
                    errors.append(err)
                all_rows.extend(rows)
                if matrices is not None:
                    adj_matrices[remaining[i][6]] = matrices
                completed_ids.add(remaining[i][6])
                done_in_session += 1

                if done_in_session % 10 == 0 or done_in_session == len(remaining):
                    elapsed = time.time() - start_time
                    rate = done_in_session / elapsed
                    eta = (len(remaining) - done_in_session) / rate if rate > 0 else 0
                    log(f"  [{model_name}] {done_in_session}/{len(remaining)} configs | "
                        f"{len(all_rows):,} rows | "
                        f"{rate:.1f} cfg/s | ETA: {eta/60:.1f}min | "
                        f"errors: {len(errors)}")

                if done_in_session % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(all_rows, completed_ids, model_name, output_dir)

    save_checkpoint(all_rows, completed_ids, model_name, output_dir)

    if adj_matrices:
        adj_path = os.path.join(output_dir, f'{model_name}_adjacencies.npz')
        # Save as dict of tuples: {config_id: (adj_matrix, sign_matrix)}
        np.savez_compressed(adj_path, **{str(k): np.array(v) for k, v in adj_matrices.items()})
        log(f"  [{model_name}] Saved {len(adj_matrices)} adjacency matrices -> {adj_path}")

    if errors:
        err_path = os.path.join(output_dir, f'{model_name}_errors.log')
        with open(err_path, 'w') as f:
            for e in errors:
                f.write(e + '\n')
        log(f"  [{model_name}] {len(errors)} errors -> {err_path}")

    elapsed = time.time() - start_time
    final_file = get_checkpoint_path(model_name, output_dir)
    log(f"\n  [{model_name}] Done! {len(all_rows):,} rows in {elapsed/60:.1f} min")
    log(f"  Saved to: {final_file}")

    return final_file, len(all_rows)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Generate time series data for Friedkin-Johnsen & DeGroot models')
    parser.add_argument('--models', nargs='+',
                        default=['friedkin_johnsen', 'degroot'],
                        help='Models to generate data for')
    parser.add_argument('--workers', type=int, default=max(1, cpu_count() - 2),
                        help='Number of parallel workers')
    parser.add_argument('--output_dir', default='data/timeseries',
                        help='Output directory')
    parser.add_argument('--test', action='store_true',
                        help='Test mode (minimal parameter space)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from checkpoint')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    log("=" * 60)
    log("时间序列数据生成 — Friedkin-Johnsen & DeGroot 模型")
    log("=" * 60)
    log(f"Models: {args.models}")
    log(f"Workers: {args.workers}")
    log(f"Output: {args.output_dir}")
    log(f"Test mode: {args.test}")
    log(f"Resume: {args.resume}")

    total_start = time.time()
    output_files = []
    total_rows = 0

    for model_name in args.models:
        if model_name not in MODEL_REGISTRY:
            log(f"WARNING: Unknown model '{model_name}', skipping")
            continue
        filepath, n_rows = run_model_timeseries(
            model_name, args.workers, args.output_dir, args.test, args.resume)
        output_files.append(filepath)
        total_rows += n_rows

    total_elapsed = time.time() - total_start

    manifest = {
        'models': args.models,
        'param_grid': PARAM_GRID,
        'n_seeds': N_SEEDS if not args.test else 1,
        'output_files': output_files,
        'total_rows': total_rows,
        'total_time_min': total_elapsed / 60,
        'columns': {
            'config_id': '配置编号',
            'model': '模型名称',
            't': '时间步',
            'node_id': '节点编号',
            'x': '当前意见值 x_i(t)',
            'dx_dt': '数值导数 dx_i/dt',
            'x_pos_mean': '正邻居意见均值（无符号模型=全体邻居均值）',
            'x_neg_mean': '负邻居意见均值（无符号模型=全体邻居均值）',
            'k_pos': '正邻居数（无符号模型=总度数）',
            'k_neg': '负邻居数（无符号模型=0）',
            'k_total': '总度数',
            'clustering': '节点聚类系数',
            'is_stubborn': '是否固执节点',
            'N': '网络大小',
            'avg_k': '平均度',
            'topology': '网络拓扑',
            'chi': '固执比例',
            'f_negative': '负边比例（无符号模型=0）',
            'epsilon': '置信阈值（无符号模型=-1）',
            'degree_heterogeneity': '度异质性',
            'polarization_t': 't时刻全局极化度',
        }
    }
    manifest_path = os.path.join(args.output_dir, 'manifest_fj_degroot.json')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    log(f"\n{'='*60}")
    log(f"全部完成! 总耗时: {total_elapsed/60:.1f} min")
    log(f"总行数: {total_rows:,}")
    log(f"输出文件: {output_files}")
    log(f"Manifest: {manifest_path}")


if __name__ == '__main__':
    main()
