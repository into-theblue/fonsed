# FONSED — 网络感知符号方程发现

**Forward-Validated, NN-Guided Network-Operator Symbolic Equation Discovery for Opinion Dynamics**

从带网络结构的时序数据中自动发现意见动力学的符号控制方程(7 个经典模型:有序时间步 → 显式 ODE)。

## 方法(一句话)

NN 辅助候选库生成 + 带 L1 归一化的 STRidge 稀疏回归 + BIC/稳定性选择 + 前向模拟复合评分 + 阻塞式时间步交叉验证。完整方法见 `run_fonsed.py` 的 docstring 与论文手稿。

## 目录结构

```
├── run_fonsed.py                 # FONSED 引擎(核心)
├── run_baseline_comparison.py      # 基线对比 + ground-truth 评估
├── run_curriculum_discovery.py     # 网络算子库 / 邻接矩阵加载(被依赖)
├── evaluator.py                    # 前向模拟评估(ForwardSimEvaluator)
├── baselines/                      # SINDy / E-SINDy / TP-SINDy 基线实现
├── run_ablation_study.py        # 8 阶段消融实验
├── run_cross_topology.py           # 跨拓扑泛化实验
├── run_noise_robustness.py         # 噪声鲁棒性实验
├── run_real_network_validation.py  # 真实网络验证
├── run_all_configs.py           # 全量 4104 config 覆盖驱动
├── rescore_fonsed_full.py        # 家族级重评分(方程字符串口径)
├── generate_timeseries_data.py     # 合成数据生成(算子恒等式)
├── generate_timeseries_fj_degroot.py  # FJ/DeGroot 数据集生成
├── select_representative_configs.py   # 253 代表配置选取
├── analyze_ablation.py             # 消融结果分析
├── _verify_ground_truth.py         # 算子恒等式验证(被 real_network 依赖)
├── patch_fonsed_forward.py          # rebuild_setup 辅助(被 _verify 依赖)
├── results/                        # v3 最终结果(全部保留,可直接引用)
├── data/timeseries_real/           # 真实网络数据(3 网络 × 7 模型)
├── src/models/                     # 模型实现参考
├── docs/                           # 方法学文档(噪声洞察 / 真实网络设计)
└── refer/                          # 参考文献 PDF
```

## 脚本参考表

### 🔧 核心引擎(其他脚本均依赖,勿改语义)

| 脚本 | 用途 |
|---|---|
| `run_fonsed.py` | **FONSED 引擎**。NN 特征学习 → 候选库 → STRidge(L1,跳过常数项)→ BIC/稳定性选择 → forward 复合评分 → blocked-CV。被消融/基线/跨拓扑/噪声/真实网络/全量统一调用 |
| `run_baseline_comparison.py` | **(a)** 7 方法基线对比(FONSED + SINDy/E-SINDy/TP-SINDy 各 net/poly);**(b)** ground-truth 评估机器 —— `evaluate_against_ground_truth` / `ground_truth_terms` / 修复版算子词表,被全量驱动依赖 |
| `run_curriculum_discovery.py` | 网络算子与数据的公共函数库:`load_adjacency_matrices`、`NetworkOperators`、`interaction_mask`(v1 的 curriculum CLI 为遗留,不影响被依赖函数) |
| `evaluator.py` | `ForwardSimEvaluator` —— 公式级前向模拟 NRMSE 评估;已内置对 NN 生成特征(theta 构造)的完整支持 |
| `baselines/` | `sindy.py` / `esindy.py` / `tpsindy_baseline.py` 三个基线方法实现(`__init__.py` 导出) |

### 🧪 论文实验入口(结果已在 `results/`)

| 脚本 | 产出 | 典型命令 |
|---|---|---|
| `run_ablation_study.py` | `results/ablation_v3_blockcv/`(2024 行 + Wilcoxon) | `PYTHONIOENCODING=utf-8 FONSED_RANDOM_SEED=42 python run_ablation_study.py` |
| `run_cross_topology.py` | `results/cross_topology_v3.csv` | 三拓扑交叉训练/测试,7/7 模型泛化 |
| `run_noise_robustness.py` | `results/validation/noise_robustness_v3.csv` | `--noise-target dx`(默认) / `state`(边界条件) |
| `run_real_network_validation.py` | `results/validation/real_network_partA/B_v3.csv` | Part A 合成→真实泛化;Part B 真实直接发现 |
| `run_all_configs.py` | `results/nased_v3_full/*_nased_v3.csv`(4104 行) | 服务器全量覆盖,增量续跑,`--num-splits` 分片 |

### 📊 分析 / 评分工具

| 脚本 | 用途 |
|---|---|
| `rescore_fonsed_full.py` | **家族级重评分**。按方程字符串做算子族匹配(f_neg=0 允许符号后缀等价、censor/复合项恒信用、系数按族求和),产出 `rescored_all.csv` —— 论文 discovery 表用此口径(库无关,抗符号拼写与库构成干扰) |
| `analyze_ablation.py` | 消融多维评估矩阵(需 `--input results/ablation_v3_blockcv/ablation_v2_all.csv`) |
| `patch_baseline.py` | (数据口径补丁)把基线表的 FONSED 行替换为最终管线结果并按家族级重评分 → `baseline_comparison_v4.csv`(v3 保留为原始备份) |
| `_verify_ground_truth.py` | 验证存储时序满足算子恒等式(活动窗口 R²=1.000 逐模型核对)—— 被 `run_real_network_validation.py` 调用,是数据口径的证据链 |

### 🎲 数据生成

| 脚本 | 用途 |
|---|---|
| `generate_timeseries_data.py` | 合成时序生成**模块**(代数算子迭代 → 恒等式数据);被 `run_real_network_validation.py` 直接 import,真实网络数据用它生成 |
| `generate_timeseries_fj_degroot.py` | 独立批量的 FJ / DeGroot 时序生成脚本(带符号边,`--workers` 并行) |
| `select_representative_configs.py` | 从全网格中挑选 253 个代表性配置(覆盖 ε×f_neg、偏向 n_terms>3)→ `results/representative_configs.csv` |

> `patch_fonsed_forward.py`: 保留仅因 `rebuild_setup` 被 `_verify_ground_truth.py` 依赖;其旧的"补丁基线 CSV"CLI 已废弃不要使用。

## 数据与复现性(重要)

- **合成数据在 `D:/Opinion Polarization/timeseries/`**(4104 个 config:altafini/FJ/degroot 各 216,hk/deffuant/RA/bc 各 864),不在本仓库内。
- **存储数据满足算子恒等式,≠ 当前模型代码生成**:每个模型的活动窗口数据精确满足简单算子(如 hk=`L_eps_s`、degroot=`L_s*(1-|2x-1|)`)。**论文写"生成口径"时必须引用算子恒等式**(见 `_verify_ground_truth.py` 与 `docs/real_network_validation.md`),不要用当前模型类重新生成数据以防与全部结果不可比。
- **确定性**:所有论文实验设 `FONSED_RANDOM_SEED=42`;服务器上需加 `PYTHONIOENCODING=utf-8` 与 `PYTHONUNBUFFERED=1`(块缓冲)。

## 结果文件(v3 最终,全部可直接引用)

| 文件 | 内容 |
|---|---|
| `results/fonsed/*_nased_v3.csv` | 全量 4104 config 发现(23 列含 r2_cv/smape_active/forward/gt 六列) |
| `results/fonsed/rescored_all.csv` | 家族级重评分(论文 discovery 表) |
| `results/ablation/ablation_v2_all.csv` | 8 阶段消融 + Wilcoxon |
| `results/baseline_comparison_v4.csv` | **7 方法基线对比(1771 行,论文引用这份)** —— FONSED 行=最终管线+家族级口径(`patch_baseline.py` 生成;`_v3.csv` 为原始备份) |
| `results/cross_topology_v3.csv` | 跨拓扑泛化 |
| `results/validation/noise_robustness_v3.csv` | 噪声鲁棒性 |
| `results/validation/real_network_partA/B_v3.csv`、`real_network_stats_v3.csv` | 真实网络 |

## 环境

```bash
PYTHONIOENCODING=utf-8   # Windows 控制台避免 gbk 报错
# Python: D:/anaconda/envs/Neural-Symbolic
"D:/anaconda/envs/Neural-Symbolic/python.exe" run_fonsed.py --model hk --test
```