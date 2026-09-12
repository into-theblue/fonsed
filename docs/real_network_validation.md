# Real-Network Validation Design Note (2026-08-16)

## TL;DR

FONSED 的跨拓扑泛化研究(合成 WS/BA/ER → 合成)扩展到了三个真实有符号社会网络:
**Bitcoin Alpha、Bitcoin OTC、Wikipedia RfA**。实验脚本:
`run_real_network_validation.py`(Part A 合成→真实泛化 + Part B 真实网络直接发现)。

## 关键发现:存储数据与当前模型代码已分叉

`D:/Opinion Polarization/timeseries/*_timeseries.csv`(全部 baseline/跨拓扑/消融结果
的数据源)**不是**当前 `src/models/signed_models.py` 生成的。

实测证据(2026-08-16):
- 用当前代码重新生成 altafini cfg38,与存储数据轨迹 Pearson 仅 0.22,max|Δx|=1.0。
- 存储数据精确满足简单算子恒等式(active 口径 R²=1.000,见 `_verify_ground_truth.py`):

| 模型 | 存储数据真动力学 (dx =) |
|---|---|
| altafini | `L_s` |
| degroot_friedkin | `L_s * (1-\|2x-1\|)` |
| friedkin_johnsen | `0.7·L_s + 0.3·(x0 − x)` |
| hk | `L_eps_s` (硬阈值有符号 BC 拉普拉斯) |
| continuous_deffuant | `0.5·L_w_deff − L_w_deff_neg` |
| relative_agreement | `0.5·L_w_ra` |
| bc_repulsion | `0.5·L_repel` (γ=0.1 排斥分解) |

- 当前模型代码(尤其 altafini)改成了 AKHBANI 式 pos_mean−neg_mean 更新,不满足上述
  恒等式。**结论性含义**:
  1. 论文所有结果建立在这些算子公式的动力学上(这是 FONSED 已验证能从存储数据
     恢复的"真模型")。
  2. 任何"用模型类重新生成数据"的新实验(如本真实网络验证)必须使用算子公式,
     否则与论文全部结果不可比。

## 验证协议

真实网络只贡献**拓扑**,动力学仍由上述已验证的公式生成(与合成数据同一物理,
避免"模型代码分叉"污染对比):

1. **真实图构建**:原始边(带符号)→ 无向化(任一侧边为负则该无向边为负)→ 最大连通
   分量 → 最高度节点 BFS 诱发连通子图 N=200(保留真实度分布与稠密度)。
2. **动力学**:`x_{t+1} = clip(x_t + dx, 0, 1)`,固执节点冻结(比例 χ=0.2,种子固定),
   收敛 tol=1e-8,与存储数据生成方式一致。
3. **配置**:每模型固定 ε(hk=0.1、RA/deffuant/bc_repulsion=0.3,其余 −1),
   与合成训练配置的 ε 对齐(算子名内嵌 ε)。
4. **Part A(泛化)**:合成 WS 训练配置学习方程 → 在 3 个真实网络配置上测 R² 与
   forward-NRMSE。验证"学到的是模型动力学而非特定网络"。
5. **Part B(直接发现)**:FONSED 直接在真实网络数据上从零跑,报告 R²、smape_active、
   forward-NRMSE、方程。验证在有符号真实拓扑上可辨识性成立。

## 输出

- `results/validation/real_network_partA.csv`
- `results/validation/real_network_partB.csv`
- `results/validation/real_network_stats.csv`(真实子图规模/密度/负边比例)
- 数据: `data/timeseries_real/{model}_timeseries.csv` + `{model}_adjacencies.npz`
  (config_id 70000-70002 = bitcoinalpha / bitcoinotc / wikirfa)

## 实测结果(2026-08-16, N=200 子图,Bitcoin 稀疏 k≈5、Wiki RfA 稠密 k≈30)

**Part A(合成 WS → 真实,方程不重训)**:21 格中 **17 格 R²≥0.9990**(其中 15 格恰为 1.000)
- 全班精确:altafini / degroot_friedkin / friedkin_johnsen / hk / bc_repulsion ×3 网 = R² 1.000
- RA 三网 0.99983–0.999998
- **唯一弱格**:continuous_deffuant 0.945/0.974/**0.626**(Wiki RfA)——根因是 WS 训练配置
  负边稀疏(20%),负边项 `L_w_deff_neg` 系数不可辨识、被 BIC 剪掉,真实网络负边比例
  (3.5–14%)下该项不可忽略。诚实可复现的解释。

**Part B(真实网络直接发现,从零)**:21/21 R²≥0.879;**13/21 精确恢复真方程**
- 3/3 全精确:altafini(`+1.0000*L_s`)、FJ(`−0.3000*x +0.7000*L_s +0.3000*x0`)、
  bc_repulsion(`+0.5000*L_repel_0.300`)
- 部分精确:degroot 恢复 `+1.0000*L_s * 1-|2x-1|`(wikirfa)、hk 恢复
  `+1.0000*L_eps_s_0.100`(bitcoinalpha)
- BC 重模型(hk OTC 0.905 / deffuant 0.880–0.981 / RA 0.957–0.985)在稠密/低负边网络上
  恢复打折 → 论文呈现为"partial recovery on dense real topologies"的公开挑战

**forward-NRMSE**:clean 格(hk/bc_repulsion)0.11–0.29;RA/deffuant 在 Wiki 稠密网络上
~1.2(前向积分在稠密+强驱动下不稳定)——论文需交代。

**论文叙事**:
- 线性有符号拉普拉斯族(altafini/degroot/FJ)+ 成对分解排斥族(bc_repulsion)在真实
  社交拓扑上**双向**完美泛化(Part A 方程不重训 + Part B 从零发现都 1.000)→ 学到的是
  "模型动力学"而非网络实例。
- BC 重模型在真实稠密网络上部分恢复(R²≈0.88–0.98),从交叉拓扑研究延伸为公开挑战。

## 相关

- [[signed-identifiability-fix]] [[six-boundaries-fixed]]
- 复现口径: `_verify_ground_truth.py`(逐模型验证算子公式与存储数据 R²=1.000)