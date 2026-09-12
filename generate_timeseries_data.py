#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
时间序列数据生成 — 用于ODE方程发现
====================================

从5个signed观点动力学模型生成节点级时间序列数据，
每个节点在每个时间步记录：意见值、数值导数、邻居特征、网络拓扑特征。

目标：用于发现连续ODE形式的控制方程
    dx_i/dt = f(x_i, x̄⁺_i, x̄⁻_i, k_i, C_i, ε, χ, ...)

输出格式：每个模型一个CSV文件，每行 = 一个节点在一个时间步的观测。

Usage:
    python generate_timeseries_data.py                     # 全部模型
    python generate_timeseries_data.py --models hk altafini  # 指定模型
    python generate_timeseries_data.py --test              # 快速测试
    python generate_timeseries_data.py --workers 4         # 指定并行数
    python generate_timeseries_data.py --resume            # 从checkpoint恢复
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

# 实时输出：强制flush
def log(msg):
    print(msg, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.network_models import generate_network, compute_network_stats, assign_edge_signs
from src.models.signed_models import SIGNED_MODEL_REGISTRY


# ═══════════════════════════════════════════════════════════════════════════════
# 参数网格
# ═══════════════════════════════════════════════════════════════════════════════

PARAM_GRID = {
    'N_values': [100, 200],
    'avg_k_values': [6, 12],
    'topologies': ['ER', 'BA', 'WS'],
    'chi_values': [0.0, 0.1, 0.2],
    'f_neg_values': [0.0, 0.2, 0.4],
}

MODEL_DEFAULTS = {
    'hk': {'epsilon': 0.3, 'max_iter': 300},
    'deffuant': {'epsilon': 0.3, 'mu': 0.5, 'max_iter': 500},
    'sznajd': {'epsilon': 0.3, 'mu': 0.3, 'max_iter': 500},
    'voter': {'mu': 0.5, 'sigma': 0.05, 'max_iter': 500},
    'altafini': {'max_iter': 300},
    'degroot': {'max_iter': 300},
    'friedkin_johnsen': {'lambda_suscept': 0.7, 'max_iter': 300},
    # New deterministic models
    'continuous_deffuant': {'epsilon': 0.3, 'mu': 0.5, 'max_iter': 300},
    'relative_agreement': {'epsilon': 0.3, 'mu': 0.5, 'max_iter': 300},
    'heterogeneous_bc': {'epsilon': 0.3, 'mu': 0.5, 'max_iter': 300},
    'degroot_friedkin': {'max_iter': 300},
    'bc_repulsion': {'epsilon': 0.3, 'mu': 0.5, 'gamma': 0.1, 'max_iter': 300},
}

EPSILON_VALUES = [0.1, 0.2, 0.3, 0.5]
N_SEEDS = 2
RECORD_INTERVAL = 1
CHECKPOINT_INTERVAL = 20   # 每完成N个config保存一次checkpoint


# ═══════════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def compute_node_features(G, signs, x_t):
    """计算每个节点的邻居特征（向量化加速）。"""
    N = len(x_t)
    clustering = nx.clustering(G)

    x_pos_mean = np.zeros(N)
    x_neg_mean = np.zeros(N)
    k_pos = np.zeros(N, dtype=int)
    k_neg = np.zeros(N, dtype=int)
    k_total = np.zeros(N, dtype=int)

    for i in range(N):
        pos_nb = []
        neg_nb = []
        for j in G.neighbors(i):
            if signs.get((i, j), 1) > 0:
                pos_nb.append(j)
            else:
                neg_nb.append(j)
        k_pos[i] = len(pos_nb)
        k_neg[i] = len(neg_nb)
        k_total[i] = G.degree(i)
        x_pos_mean[i] = np.mean(x_t[pos_nb]) if pos_nb else x_t[i]
        x_neg_mean[i] = np.mean(x_t[neg_nb]) if neg_nb else x_t[i]

    return {
        'x_pos_mean': x_pos_mean, 'x_neg_mean': x_neg_mean,
        'k_pos': k_pos, 'k_neg': k_neg, 'k_total': k_total,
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
        (model_name, N, avg_k, topo, chi, f_neg, epsilon, seed, config_id)

    Returns
    -------
    rows : list of dict  或  (rows, error_msg)
    """
    model_name, N, avg_k, topo, chi, f_neg, epsilon, seed, config_id = args

    try:
        G = generate_network(N, avg_k, topo, seed=seed)
        signs = assign_edge_signs(G, f_neg, seed=seed + 1000)

        defaults = MODEL_DEFAULTS[model_name].copy()
        max_iter = defaults.pop('max_iter')

        kwargs = {
            'signs': signs,
            'stubborn_fraction': chi,
            'seed': seed,
            'use_gpu': False,
        }
        # Models that use epsilon parameter
        epsilon_models = ('hk', 'deffuant', 'sznajd', 'continuous_deffuant',
                         'relative_agreement', 'heterogeneous_bc', 'bc_repulsion')
        if model_name in epsilon_models:
            kwargs['epsilon'] = epsilon
        if 'mu' in defaults:
            kwargs['mu'] = defaults['mu']
        if 'sigma' in defaults:
            kwargs['sigma'] = defaults['sigma']
        if 'lambda_suscept' in defaults:
            kwargs['lambda_suscept'] = defaults['lambda_suscept']
        if 'gamma' in defaults:
            kwargs['gamma'] = defaults['gamma']

        model = SIGNED_MODEL_REGISTRY[model_name](G, **kwargs)
        result = model.run(max_iter=max_iter, tol=1e-8,
                           record_opinions=True, record_interval=RECORD_INTERVAL)

        history = result.get('history', result.get('opinions_history'))
        if history is None:
            return [], f"config_id={config_id}: no history key"
        T = len(history)
        if T < 2:
            return [], None

        stats = compute_network_stats(G)
        stubborn_mask = model.stubborn_mask
        degrees = np.array([d for _, d in G.degree()])
        h = float(np.std(degrees) / np.mean(degrees)) if np.mean(degrees) > 0 else 0.0

        # Save adjacency and sign matrices for network-aware discovery
        # Include self-loops (matching model's _build_sign_matrices convention)
        adj_matrix = nx.to_numpy_array(G)
        np.fill_diagonal(adj_matrix, True)  # Self-loops for model consistency
        # Initialize sign matrix with 0 (matching _build_sign_matrices convention)
        # Only actual edges have non-zero signs; non-neighbors are 0
        sign_matrix = np.zeros((N, N))
        # Set edge signs from signs dict
        for (u, v), s in signs.items():
            sign_matrix[u, v] = s
            sign_matrix[v, u] = s
        np.fill_diagonal(sign_matrix, 1.0)  # Self-loops are always positive

        rows = []
        for t in range(T - 1):
            x_t = history[t]
            x_t1 = history[t + 1]
            dx_dt = x_t1 - x_t
            psi_t = float(4.0 * np.var(x_t))
            node_feats = compute_node_features(G, signs, x_t)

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
                    'f_negative': f_neg,
                    'epsilon': epsilon,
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
            'f_neg_values': [0.0, 0.3],
        }
        n_seeds = 1
    else:
        grid = PARAM_GRID
        n_seeds = N_SEEDS

    configs = []
    config_id = 0

    # Models that use epsilon parameter
    epsilon_models = ('hk', 'deffuant', 'sznajd', 'continuous_deffuant',
                     'relative_agreement', 'heterogeneous_bc', 'bc_repulsion')
    if model_name in epsilon_models:
        eps_values = EPSILON_VALUES if not test_mode else [0.2, 0.5]
    else:
        eps_values = [-1]

    for N in grid['N_values']:
        for avg_k in grid['avg_k_values']:
            for topo in grid['topologies']:
                for chi in grid['chi_values']:
                    for f_neg in grid['f_neg_values']:
                        for eps in eps_values:
                            for seed_idx in range(n_seeds):
                                import hashlib
                                base_seed = int.from_bytes(
                                    hashlib.md5(f"{model_name}_{config_id}".encode()).digest()[:4],
                                    'little') % (2**31)
                                seed = base_seed + seed_idx
                                configs.append((
                                    model_name, N, avg_k, topo, chi, f_neg,
                                    eps, seed, config_id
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


def save_checkpoint(rows, completed_ids, model_name, output_dir, append=False):
    """保存数据CSV（增量追加） + 进度JSON。"""
    if rows:
        df = pd.DataFrame(rows)
        csv_path = get_checkpoint_path(model_name, output_dir)
        if append and os.path.exists(csv_path):
            df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            df.to_csv(csv_path, index=False)

    # 保存进度JSON（completed_ids用于resume跳过）
    progress = {
        'completed_ids': sorted(list(completed_ids)),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(get_progress_path(model_name, output_dir), 'w') as f:
        json.dump(progress, f)


def load_checkpoint(model_name, output_dir):
    """加载已有checkpoint，返回 ([], completed_ids_set)。不加载CSV到内存。"""
    progress_path = get_progress_path(model_name, output_dir)

    completed_ids = set()

    if os.path.exists(progress_path):
        try:
            with open(progress_path) as f:
                progress = json.load(f)
            completed_ids = set(progress.get('completed_ids', []))
        except Exception:
            pass

    return [], completed_ids


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════════

def run_model_timeseries(model_name, workers, output_dir, test_mode=False, resume=False):
    """为单个模型生成时间序列数据。增量写入CSV，不累积内存。"""
    configs = generate_configs(model_name, test_mode)
    n_configs = len(configs)

    # checkpoint恢复
    completed_ids = set()
    if resume:
        _, completed_ids = load_checkpoint(model_name, output_dir)
        if completed_ids:
            log(f"  恢复checkpoint: 已完成 {len(completed_ids)} configs")

    # 过滤已完成
    remaining = [c for c in configs if c[8] not in completed_ids]

    log(f"\n{'='*60}")
    log(f"Model: {model_name.upper()}")
    log(f"Total configs: {n_configs} | Remaining: {len(remaining)}")
    log(f"Workers: {workers}")
    log(f"{'='*60}")

    if not remaining:
        log(f"  [{model_name}] 全部已完成!")
        return get_checkpoint_path(model_name, output_dir), 0

    start_time = time.time()
    errors = []
    done_in_session = 0
    total_rows_written = 0
    is_first_write = not (resume and os.path.exists(get_checkpoint_path(model_name, output_dir)))

    adj_matrices = {}  # config_id -> (adj, sign)

    if workers == 1:
        for i, config in enumerate(remaining):
            rows, matrices, err = run_single_timeseries(config)
            if err:
                errors.append(err)

            # 先标记完成，再写CSV（确保crash后不会重复跑）
            completed_ids.add(config[8])
            if rows:
                save_checkpoint(rows, completed_ids, model_name, output_dir,
                                append=not is_first_write)
                is_first_write = False
                total_rows_written += len(rows)
                rows = None  # explicitly free memory

            if matrices is not None:
                adj_matrices[config[8]] = matrices
            done_in_session += 1

            if done_in_session % 5 == 0 or done_in_session == len(remaining):
                elapsed = time.time() - start_time
                rate = done_in_session / elapsed
                eta = (len(remaining) - done_in_session) / rate if rate > 0 else 0
                log(f"  [{model_name}] {done_in_session}/{len(remaining)} configs | "
                    f"{total_rows_written:,} rows | "
                    f"{rate:.1f} cfg/s | ETA: {eta/60:.1f}min | "
                    f"errors: {len(errors)}")
    else:
        with Pool(workers) as pool:
            for i, (rows, matrices, err) in enumerate(
                    pool.imap(run_single_timeseries, remaining)):
                if err:
                    errors.append(err)

                # 先标记完成，再写CSV
                completed_ids.add(remaining[i][8])
                if rows:
                    save_checkpoint(rows, completed_ids, model_name, output_dir,
                                    append=not is_first_write)
                    is_first_write = False
                    total_rows_written += len(rows)
                    rows = None  # explicitly free memory

                if matrices is not None:
                    adj_matrices[remaining[i][8]] = matrices
                done_in_session += 1

                if done_in_session % 10 == 0 or done_in_session == len(remaining):
                    elapsed = time.time() - start_time
                    rate = done_in_session / elapsed
                    eta = (len(remaining) - done_in_session) / rate if rate > 0 else 0
                    log(f"  [{model_name}] {done_in_session}/{len(remaining)} configs | "
                        f"{total_rows_written:,} rows | "
                        f"{rate:.1f} cfg/s | ETA: {eta/60:.1f}min | "
                        f"errors: {len(errors)}")

    # 最终保存进度JSON
    save_checkpoint([], completed_ids, model_name, output_dir, append=True)

    # 保存邻接矩阵和符号矩阵
    if adj_matrices:
        adj_path = os.path.join(output_dir, f'{model_name}_adjacencies.npz')
        np.savez_compressed(adj_path, **{str(k): v for k, v in adj_matrices.items()})
        log(f"  [{model_name}] Saved {len(adj_matrices)} adjacency matrices -> {adj_path}")

    # 保存错误日志
    if errors:
        err_path = os.path.join(output_dir, f'{model_name}_errors.log')
        with open(err_path, 'w') as f:
            for e in errors:
                f.write(e + '\n')
        log(f"  [{model_name}] {len(errors)} errors -> {err_path}")

    elapsed = time.time() - start_time
    final_file = get_checkpoint_path(model_name, output_dir)
    log(f"\n  [{model_name}] Done! {total_rows_written:,} rows in {elapsed/60:.1f} min")
    log(f"  Saved to: {final_file}")

    return final_file, total_rows_written


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Generate node-level time series data for ODE discovery')
    parser.add_argument('--models', nargs='+',
                        default=['hk', 'deffuant', 'sznajd', 'voter', 'altafini',
                                 'degroot', 'friedkin_johnsen',
                                 'continuous_deffuant', 'relative_agreement',
                                 'heterogeneous_bc', 'degroot_friedkin', 'bc_repulsion'],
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
    log("时间序列数据生成 — 用于ODE方程发现")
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
        if model_name not in SIGNED_MODEL_REGISTRY:
            log(f"WARNING: Unknown model '{model_name}', skipping")
            continue
        filepath, n_rows = run_model_timeseries(
            model_name, args.workers, args.output_dir, args.test, args.resume)
        output_files.append(filepath)
        total_rows += n_rows

    total_elapsed = time.time() - total_start

    # 保存manifest
    manifest = {
        'models': args.models,
        'param_grid': PARAM_GRID,
        'n_seeds': N_SEEDS if not args.test else 1,
        'epsilon_values': EPSILON_VALUES,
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
            'x_pos_mean': '正邻居意见均值',
            'x_neg_mean': '负邻居意见均值',
            'k_pos': '正邻居数',
            'k_neg': '负邻居数',
            'k_total': '总度数',
            'clustering': '节点聚类系数',
            'is_stubborn': '是否固执节点',
            'N': '网络大小',
            'avg_k': '平均度',
            'topology': '网络拓扑',
            'chi': '固执比例',
            'f_negative': '负边比例',
            'epsilon': '置信阈值（-1表示不适用）',
            'degree_heterogeneity': '度异质性',
            'polarization_t': 't时刻全局极化度',
        }
    }
    manifest_path = os.path.join(args.output_dir, 'manifest.json')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    log(f"\n{'='*60}")
    log(f"全部完成! 总耗时: {total_elapsed/60:.1f} min")
    log(f"总行数: {total_rows:,}")
    log(f"输出文件: {output_files}")
    log(f"Manifest: {manifest_path}")


if __name__ == '__main__':
    main()
