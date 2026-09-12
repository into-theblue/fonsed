#!/usr/bin/env python3
"""
从FONSED v2结果中选取代表性配置
要求：
1. 覆盖不同的 eps 和 f_neg
2. 只选取 n_terms > 3 的配置（复杂项）
3. 每个模型选取 30-50 个配置
"""

import csv
import os
import random

def select_configs(model_name, target_count=40):
    filepath = f'results/nased_v2/{model_name}_nased_v2.csv'

    if not os.path.exists(filepath):
        print(f'{model_name}: 文件不存在')
        return []

    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # 只保留 n_terms > 3 的配置
    complex_rows = [r for r in rows if int(r['n_terms']) > 3]

    if len(complex_rows) == 0:
        print(f'{model_name}: 没有复杂项配置')
        return []

    # 按 eps 和 f_neg 分组
    groups = {}
    for row in complex_rows:
        eps = float(row['epsilon'])
        fneg = float(row['f_negative'])
        key = (eps, fneg)
        if key not in groups:
            groups[key] = []
        groups[key].append(row)

    print(f'{model_name}:')
    print(f'  复杂项配置总数: {len(complex_rows)}')
    print(f'  分组数: {len(groups)}')

    # 从每个分组中均匀采样
    selected = []
    group_keys = list(groups.keys())

    if len(group_keys) == 0:
        return []

    # 计算每个分组应该选取的数量
    per_group = max(1, target_count // len(group_keys))

    for key in group_keys:
        group_rows = groups[key]
        # 随机采样，但不超过分组大小
        sample_size = min(per_group, len(group_rows))
        sampled = random.sample(group_rows, sample_size)
        selected.extend(sampled)

    # 如果选取数量不足，从剩余配置中补充
    if len(selected) < target_count:
        remaining = [r for r in complex_rows if r not in selected]
        if remaining:
            extra_count = min(target_count - len(selected), len(remaining))
            extra = random.sample(remaining, extra_count)
            selected.extend(extra)

    # 如果选取数量超过目标，随机截断
    if len(selected) > target_count:
        selected = random.sample(selected, target_count)

    print(f'  选取配置数: {len(selected)}')

    # 统计选取的配置的eps和f_neg分布
    eps_fneg_dist = {}
    for row in selected:
        eps = float(row['epsilon'])
        fneg = float(row['f_negative'])
        key = (eps, fneg)
        eps_fneg_dist[key] = eps_fneg_dist.get(key, 0) + 1

    print(f'  选取的分布: {dict(sorted(eps_fneg_dist.items()))}')
    print()

    return selected

def main():
    models = [
        'altafini',
        'bc_repulsion',
        'continuous_deffuant',
        'degroot_friedkin',
        'friedkin_johnsen',
        'hk',
        'relative_agreement'
    ]

    all_selected = {}

    for model in models:
        selected = select_configs(model, target_count=40)
        all_selected[model] = selected

    # 保存选取的config_id到文件
    output_file = 'results/representative_configs.csv'
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'config_id', 'epsilon', 'f_negative', 'n_terms', 'equation'])

        for model, configs in all_selected.items():
            for row in configs:
                writer.writerow([
                    model,
                    row['config_id'],
                    row['epsilon'],
                    row['f_negative'],
                    row['n_terms'],
                    row['equation']
                ])

    print(f'已保存到: {output_file}')
    print(f'总选取配置数: {sum(len(v) for v in all_selected.values())}')

if __name__ == '__main__':
    main()
