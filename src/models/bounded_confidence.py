"""
有界置信度模型（Bounded Confidence Models）
============================================

实现 HK (Hegselmann-Krause) 和 Deffuant 意见动力学模型。

这些模型在给定网络拓扑上模拟观点演化过程，
用于生成极化相变分析所需的模拟数据。

核心参数：
- epsilon (Λ_m): 有界置信度阈值，决定 agent 只与意见差异 < ε 的邻居交互
- stubbornness (χ): 固执节点比例，这些节点不改变意见
- mu: Deffuant 模型的收敛参数
"""

import numpy as np
import networkx as nx
from typing import Optional, Tuple


class BoundedConfidenceModel:
    """
    有界置信度模型基类。

    Parameters
    ----------
    G : networkx.Graph
        底层交互网络
    epsilon : float
        有界置信度阈值 Λ_m
    stubborn_fraction : float
        固执节点比例 χ
    seed : int, optional
        随机种子
    """

    def __init__(
        self,
        G: nx.Graph,
        epsilon: float = 0.3,
        stubborn_fraction: float = 0.0,
        seed: Optional[int] = None,
    ):
        self.G = G
        self.N = G.number_of_nodes()
        self.epsilon = epsilon
        self.stubborn_fraction = stubborn_fraction
        self.rng = np.random.default_rng(seed)

        # 初始化意见：均匀分布 U[0, 1]
        self.opinions = self.rng.uniform(0, 1, self.N)

        # 标记固执节点
        n_stubborn = int(self.N * stubborn_fraction)
        self.stubborn_mask = np.zeros(self.N, dtype=bool)
        if n_stubborn > 0:
            stubborn_ids = self.rng.choice(self.N, n_stubborn, replace=False)
            self.stubborn_mask[stubborn_ids] = True

    def step(self) -> float:
        """
        执行一步演化。

        Returns
        -------
        delta : float
            意见变化量（用于判断收敛）
        """
        raise NotImplementedError

    def run(self, max_iter: int = 1000, tol: float = 1e-6, record_interval: int = 1) -> dict:
        """
        运行模型直到收敛或达到最大迭代次数。

        Parameters
        ----------
        max_iter : int
            最大迭代次数
        tol : float
            收敛容忍度
        record_interval : int
            每隔多少步记录一次 opinion_history

        Returns
        -------
        result : dict
            {
                "opinions": 最终意见向量,
                "history": 意见历史轨迹,
                "opinions_history": 按 record_interval 采样的历史,
                "adjacency": 邻接矩阵,
                "converged": 是否收敛,
                "n_iter": 迭代次数,
                "n_clusters": 聚类数,
                "polarization": 极化序参量 ψ,
            }
        """
        history = [self.opinions.copy()]
        self.opinion_history = [self.opinions.copy()]

        for i in range(max_iter):
            delta = self.step()
            history.append(self.opinions.copy())

            if (i + 1) % record_interval == 0:
                self.opinion_history.append(self.opinions.copy())

            if delta < tol:
                return {
                    "opinions": self.opinions.copy(),
                    "history": np.array(history),
                    "opinions_history": np.array(self.opinion_history),
                    "adjacency": nx.to_numpy_array(self.G),
                    "converged": True,
                    "n_iter": i + 1,
                    "n_clusters": self._count_clusters(),
                    "polarization": self._compute_polarization(),
                }

        return {
            "opinions": self.opinions.copy(),
            "history": np.array(history),
            "opinions_history": np.array(self.opinion_history),
            "adjacency": nx.to_numpy_array(self.G),
            "converged": False,
            "n_iter": max_iter,
            "n_clusters": self._count_clusters(),
            "polarization": self._compute_polarization(),
        }

    def _count_clusters(self, threshold: float = 0.01) -> int:
        """
        计算最终意见的聚类数。

        通过排序后检测相邻意见的间隔来计数。
        """
        sorted_opinions = np.sort(self.opinions)
        gaps = np.diff(sorted_opinions)
        n_clusters = 1 + np.sum(gaps > threshold)
        return int(n_clusters)

    def _compute_polarization(self) -> float:
        """
        计算极化序参量 ψ。

        ψ = 4 * Var(opinions)，归一化到 [0, 1]。
        当意见均匀分布时 ψ = 1/3，双峰分布时 ψ → 1。
        """
        return float(4.0 * np.var(self.opinions))


class HKModel(BoundedConfidenceModel):
    """
    Hegselmann-Krause 模型。

    同步更新：每个 agent 将意见更新为所有意见差异 < ε 的邻居的平均意见。
    """

    def step(self) -> float:
        """
        HK 同步更新规则。

        x_i(t+1) = (1/|N_i(ε)|) Σ_{j∈N_i(ε)} x_j(t)
        其中 N_i(ε) = {j : |x_i - x_j| < ε} ∪ {i}
        """
        new_opinions = self.opinions.copy()

        for i in range(self.N):
            if self.stubborn_mask[i]:
                continue  # 固执节点不更新

            # 找到意见差异 < ε 的邻居（包括自己）
            neighbors = list(self.G.neighbors(i))
            neighbors.append(i)  # 包含自己

            # 过滤：只保留意见差异 < ε 的
            within_confidence = [
                j for j in neighbors
                if abs(self.opinions[i] - self.opinions[j]) < self.epsilon
            ]

            if len(within_confidence) > 0:
                new_opinions[i] = np.mean(self.opinions[within_confidence])

        delta = np.max(np.abs(new_opinions - self.opinions))
        self.opinions = new_opinions
        return float(delta)


class DeffuantModel(BoundedConfidenceModel):
    """
    Deffuant-Weisbuch 模型。

    异步更新：随机选择一条边的两个端点，若意见差异 < ε，
    则以比例 mu 相互靠近。
    """

    def __init__(self, G, epsilon=0.3, mu=0.5, stubborn_fraction=0.0, seed=None):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu

    def step(self) -> float:
        """
        Deffuant 异步更新规则。

        1. 随机选择一条边 (i, j)
        2. 若 |x_i - x_j| < ε:
           - x_i = x_i + μ(x_j - x_i)
           - x_j = x_j + μ(x_i - x_j)
        """
        edges = list(self.G.edges())
        if len(edges) == 0:
            return 0.0

        # 随机选择一条边
        idx = self.rng.integers(len(edges))
        i, j = edges[idx]

        # 跳过固执节点
        if self.stubborn_mask[i] and self.stubborn_mask[j]:
            return 0.0

        diff = abs(self.opinions[i] - self.opinions[j])

        if diff < self.epsilon:
            old_i, old_j = self.opinions[i], self.opinions[j]

            if not self.stubborn_mask[i]:
                self.opinions[i] = self.opinions[i] + self.mu * (self.opinions[j] - self.opinions[i])
            if not self.stubborn_mask[j]:
                self.opinions[j] = self.opinions[j] + self.mu * (self.opinions[i] - self.opinions[j])

            return float(max(abs(self.opinions[i] - old_i), abs(self.opinions[j] - old_j)))

        return 0.0
