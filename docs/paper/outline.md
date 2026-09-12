# Paper Working Outline — Neural-Guided Symbolic Discovery of Opinion Dynamics on Complex Networks

> 已获用户确认的整体框架(2026-08-19)。目标:Q2 及以上的网络科学/计算物理方向期刊(TNSE / Physica A / Chaos / CSF)。
> 论文类型:methods(方法+实证验证)。写作顺序(per nature-writing):Method → Results → Intro → Conclusion → Discussion → Abstract。

## 一句话论点

In networked opinion dynamics, symbolic equation discovery fails when the underlying model couples opinions through **signed edges** and **discontinuous confidence thresholds**; we propose **FONSED**, an NN-guided, forward-validated discovery pipeline over a network-operator library, and show across 4,104 synthetic configurations, six baselines, three topologies, and three real signed social networks that it recovers exact governing equations (median R² = 1.00; R² ≥ 0.99 for 82.2% of configurations; 13/21 exact recoveries on real topologies), under honest boundaries where bounded-confidence operators are intrinsically fragile to observation noise.

## 章节结构

1. Introduction
   - 1.1 背景:意见动力学与极化建模;数据驱动范式转移
   - 1.2 瓶颈:有符号边 + 不连续置信阈值 + 网络耦合结构
   - 1.3 现有工作合成与空白
   - 1.4 贡献(5 条)+ 组织结构
2. Related Work
   - 2.1 意见动力学与极化
   - 2.2 稀疏方程发现(SINDy 族)
   - 2.3 网络动力学发现(TP-SINDy / TS_FOUND / tree-search / NNO / NSR)
   - 2.4 空白与定位表
3. Preliminaries and Problem Formulation
   - 3.1 记号与符号图
   - 3.2 网络算子组件(算子表)
   - 3.3 七个目标模型(真方程表 = 算子恒等式)
   - 3.4 问题陈述
   - 3.5 评估指标
4. Methods — FONSED
   - 4.1 流水线总览(图 1 + Algorithm 1)
   - 4.2 真实 ε 网络算子构造
   - 4.3 NN 引导候选库生成
   - 4.4 L1 归一化自适应 STRidge
   - 4.5 模型选择:稳定性选择 + BIC + 前向仲裁
   - 4.6 时间感知验证:时间块 CV + 活动窗口 + smape_active
   - 4.7 前向验证与复合评分
   - 4.8 确定性与可复现
5. Experimental Setup
   - 5.1 合成数据(算子恒等式口径,4104 config;253 代表集)
   - 5.2 真实有符号网络(Bitcoin Alpha/OTC、Wikipedia RfA;N=200)
   - 5.3 基线(6 方法)+ 公平性措施
   - 5.4 评估协议与家族级重评分
   - 5.5 消融设计(A1–A8)
6. Results
   - 6.1 RQ1 全量发现质量(4104)
   - 6.2 RQ2 基线对比(v4)
   - 6.3 RQ3 跨拓扑泛化(7/7)
   - 6.4 RQ4 噪声鲁棒性(dx vs state)
   - 6.5 RQ5 真实网络(Part A/B)
   - 6.6 RQ6 消融
7. Discussion
   - 7.1 NN 引导为何有效
   - 7.2 可辨识性条件
   - 7.3 诚实的失败边界
   - 7.4 方法适用性指引
   - 7.5 威胁与局限
   - 7.6 未来工作
8. Conclusion

## 图表清单

| 编号 | 内容 | 数据源 |
|---|---|---|
| Fig.1 | FONSED 六阶段管线 | 手绘 |
| Fig.2 | 7 模型学到方程 vs 真值 | results/fonsed/rescored_all.csv |
| Fig.3 | 7 方法基线对比 | results/baseline_comparison_v4.csv |
| Fig.4 | 跨拓扑热图 | results/cross_topology_v3.csv |
| Fig.5 | 噪声曲线 | results/validation/noise_robustness_v3.csv |
| Fig.6 | 真实网络 Part A/B | results/validation/real_network_partA/B_v3.csv |
| Fig.7 | 消融贡献 | results/ablation/ablation_v2_all.csv |
| Tab.1 | 7 目标模型 + 算子恒等式 | §3.3 |
| Tab.2 | 全量发现统计(家族级) | results/fonsed/rescored_all.csv |
| Tab.3 | 7 方法基线 | results/baseline_comparison_v4.csv |
| Tab.4 | 跨拓扑矩阵 | results/cross_topology_v3.csv |
| Tab.5 | 真实网络 Part A/B | results/validation/real_network_*.csv |
| Tab.6 | 消融 8 阶段 + Wilcoxon | results/ablation/ablation_v2_all.csv |

## 关键数字备忘(写文时直接引用)

- 全量 4104:altafini/FJ/degroot 各 216;hk/deffuant/RA/bc 各 864。中位 R²_full=1.0000,R²≥0.99 占 82.2%,forward 有限 100%;SC_family 中位 1.000,coeff_err_family 中位 0.0005,wsc_family 中位 1.000
- 分模型 SC_family 均值:altafini 0.984 / FJ 0.965 / degroot 0.831 / hk 0.643 / bc 0.855 / deff 0.736 / RA 0.502;hk 576/576 带符号 config 恢复 L_eps_s
- 基线 v4(1771 行):FONSED r2 0.9984 / wsc 0.8641 / sc 0.809 / passed 80.6%;次优 SINDy_net r2 0.859、E-SINDy_net wsc 0.654;弱格:degroot wsc 0.662 vs SINDy_net 0.700
- 跨拓扑 v3:WS 训练全格 ≥0.998;BA/ER 训练 0.993–0.996,最弱 FJ-ER 0.952、RA-BA 0.964;7/7 泛化
- 噪声 v3:dx 场景线性族稳健(altafini/FJ 全 σ≈1.0;degroot σ=0.25 struct 1.000/coeff_err 0.0033,σ≥1 退化 0.21–0.37);BC 族脆弱(hk σ≥0.5 struct 0.30–0.36);state 场景 BC 崩(0.1% 噪声→0.7% 节点对翻界,corr 0.30)= 物理固有不连续
- 真实网络 P A:17/21 R²≥0.9990(15=1.000),唯一弱格 deffuant 0.945/0.974/0.626;P B:21/21 ≥0.879,13/21 精确,altafini/FJ/bc 3/3;BC 重模型在稠密网打折(hk-OTC 0.905、deff 0.880–0.981、RA 0.957–0.985);forward-NRMSE 干净格 0.11–0.29、Wiki RA/deff ~1.2

## 数据口径铁律(审稿人防线)

- 合成数据满足算子恒等式(active 窗 R²=1.000,`_verify_ground_truth.py`),≠当前模型代码生成;写"生成口径"必须引用算子公式
- 论文只引 v4 基线表与 `*_v3.csv` / `nased_v3_full/`(FONSED_RANDOM_SEED=42 确定性)
- 家族级指标 = 库无关口径;SC/cc 单算子退化时 cc→NaN 为正确行为,不要当缺陷写