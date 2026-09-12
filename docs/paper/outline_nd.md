# Outline — Nonlinear Dynamics 投稿版(参照 TS-SPIND 骨架压缩)

> 2026-08-20 · 参照 `refer/A_novel_tree_search...txt`(TS-SPIND, Nonlinear Dyn 114:333, 15 页/4 章/6 小节)
> 目标结构:**5 章 / 7 小节**。模板:`sn-article-template/sn-article.tex`(`\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`)

## §1 Introduction(无小节,~2.5 页)
4 段叙事,不加小标题(模板要求):
1. 意见动力学与极化的意义(deGroot/HK/Deffuant/FJ/Altafini/综述/极化文献)
2. 数据-模型鸿沟;SINDy→E-SINDy→网络方程发现谱系(TS-SPIND/Gao&Yan NSR/UNSR)
3. 意见动力学特有的 3 个发现挑战:算子结构(符号拉普拉斯/有界置信/回声室)、模型族不确定、噪声与拓扑敏感
4. 贡献列表收尾(4 条,方法名 FONSED 在此宣布)

## §2 Methods(2 小节,~4.5 页)

### 2.1 Problem formulation and operator library
- Notation:符号化记法、符号图、问题陈述(恢复与模型族等价的控制方程)
- 8 个网络算子族 + "算子恒等式"概念(L_s = L 重组等)
- 7 个目标模型(表 1:alt/degroot/fj/hk/deff/ra/bc + 算子恒等)
- 数据生成与测评协议:合成(ER/WS/BA,ridataenced 恒等式)、真实网络、指标(R²/smape_active/WSC/passed);超参 → SI

### 2.2 The FONSED pipeline
- 6 阶段总览图(fig:pipeline)+ Algorithm 1
- NN 引导库构造:真 ε 算子构造、MLP(64/3/lr1e-3/50ep,importance 0.2,种子 42)、共线性门 0.80
- L1 归一化自适应稀疏回归(STRidge)
- bootstrap 稳定性选择(Meinshausen 2010)+ BIC + forward 仲裁
- 时间感知验证:blocked CV、active window、smape_active
- 复合评分 SC/WSC、forward finiteness 守卫
- 再现性:种子/确定性一段话

## §3 Results(4 小节,~5.5 页)
每小节以一句研究问题开头,不挂 RQ 标签。

### 3.1 Identification accuracy under certified operator identities  ← RQ1+RQ2
- 4,104 配置,家族级评分(fig:scores,表 2)
- 6 基线对比(表 3):FONSED 赢 5/7;bc_repulsion/SINDy_net 与 E-SINDy_net WSC=1.000 反超(0.975)、degroot SINDy_net 0.700>0.662——诚实保留
- 示例:恢复算子恒等举例(fig:recovery)

### 3.2 Robustness to noise and topology changes  ← RQ3+RQ4 合并
- 同一问题两副面孔:训练环境之外方程是否成立
- 跨拓扑:WS≥0.997;弱格 FJ-ER 0.952 / RA-BA 0.964 如实交代
- 噪声 σ∈{0.25..4}:FJ/bc_repulsion 鲁棒到 σ=4;altafini σ=0.5;hk/deff/degroot 从 σ≥0.5 退化(deff→0.164);RA ~0.4
- (fig:noise,fig:cross-topology)

### 3.3 Discovery on real signed social networks  ← RQ5
- Wiki-RfA(signed CHI)+ Bitcoin OTC(signed ICMD)
- Part A:18/21 R²≥0.999(15 格数值恰 1.000,口径 R²≥1−1e-6);Part B:干净恢复 11/21(运算符族+系数容差口径),Part B R²≥0.9995 为 11 格、严格 1.000 为 7 格
- 边界行为:真实数据存储恒等式 ≠ 当前模型代码(复现口径)

### 3.4 Contribution of pipeline components  ← RQ6 消融
- A8 算子分解单点最大:0.66→3.72(smape_active)、R² 0.998→0.984
- A4-NN:SC 0.385→0.576,forward 0.556→0.382
- A5-forward:finiteness→0(p<0.001)
- A2/A3/A7:253 集无显著聚合差异(parsimony guards,不夸大)

## §4 Discussion(1 小节,~1 页)

### 4.1 Why NN guidance helps and honest failure boundaries
- 算子先验 + 共线性门(与 TS-SPIND 的树搜索动机同源:多元共线性破坏阈值化)
- 辨识条件:带符号配置(signed-identifiability-fix)、universality 假设的成立边界
- 诚实失败边界:噪声下有界置信族脆弱、真实网络口径、威胁有效性
- 适用性与未来(指针到 Conclusion)

## §5 Conclusion(无小节,~1 页)
- 1 段数字总结(7 模型/8 算子/4104 配置/18·21/11·21)
- 不足(噪声下有界置信族)+ 未来(自适应网络、未知拓扑、更高阶交互)

## 与旧版 8 章 30 小节的映射
| 旧(manuscript.tex) | 新 |
|---|---|
| §2 Related Work(4 小节) | 并入 §1 引言 |
| §3 Preliminaries(5 小节) | §2.1(合并为问题设定+算子库) |
| §4 Method FONSED(8 小节) | §2.2(合并为流水线) |
| §5 Experimental Setup(5 小节) | §2.1 末段 + SI |
| §6 Results RQ1-6 | §3.1-3.4 |
| §7 Discussion(6 小节) | §4.1 |
| §8 Conclusion | §5 |

## 模板硬性项
- `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`;`thebibliography` → `\bibliography{sn-mathphys}`,用已验证 `references.bib`(机械转换)
- 作者块 `\fnm/\sur`、`\affil`;非结构化 `\abstract{}` ≤200 词(禁小标题/公式/引用);`\keywords{}`
- 结尾 Declarations:Funding / Competing Interests / Data availability / Supplementary Info
- 单栏:现双栏 17 页 → 约 20 页;图宽 ≤150 mm

## 相关记忆
[[paper-writing-workspace]] [[full-coverage-v3]] [[real-network-validation]] [[noise-robustness-design]] [[six-boundaries-fixed]]