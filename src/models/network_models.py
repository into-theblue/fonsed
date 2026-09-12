"""
网络拓扑模型
============

生成不同类型的基础网络拓扑，用于意见动力学模拟。

支持的拓扑：
- ER (Erdős-Rényi): 随机图
- BA (Barabási-Albert): 无标度网络
- WS (Watts-Strogatz): 小世界网络

核心参数：
- N: 节点数
- avg_k (<k>): 平均度
- C: 聚类系数（部分模型可调）
"""

import networkx as nx
import numpy as np
from typing import Optional


def generate_er_graph(N: int, avg_k: float, seed: Optional[int] = None) -> nx.Graph:
    """
    生成 Erdős-Rényi 随机图。

    Parameters
    ----------
    N : int
        节点数
    avg_k : float
        平均度
    seed : int, optional
        随机种子

    Returns
    -------
    G : networkx.Graph
    """
    p = avg_k / (N - 1)
    return nx.erdos_renyi_graph(N, p, seed=seed)


def generate_ba_graph(N: int, avg_k: float, seed: Optional[int] = None) -> nx.Graph:
    """
    生成 Barabási-Albert 无标度网络。

    Parameters
    ----------
    N : int
        节点数
    avg_k : float
        平均度（决定每次新节点连接的边数 m ≈ avg_k/2）
    seed : int, optional
        随机种子

    Returns
    -------
    G : networkx.Graph
    """
    m = max(1, int(round(avg_k / 2)))
    return nx.barabasi_albert_graph(N, m, seed=seed)


def generate_ws_graph(
    N: int, avg_k: float, p_rewire: float = 0.5, seed: Optional[int] = None
) -> nx.Graph:
    """
    生成 Watts-Strogatz 小世界网络。

    Parameters
    ----------
    N : int
        节点数
    avg_k : float
        平均度（必须为偶数，会自动调整）
    p_rewire : float
        重连概率
    seed : int, optional
        随机种子

    Returns
    -------
    G : networkx.Graph
    """
    k = max(2, int(round(avg_k)))
    if k % 2 != 0:
        k += 1
    return nx.watts_strogatz_graph(N, k, p_rewire, seed=seed)


def generate_network(
    N: int,
    avg_k: float,
    topology: str = "ER",
    p_rewire: float = 0.5,
    seed: Optional[int] = None,
) -> nx.Graph:
    """
    统一的网络生成接口。

    Parameters
    ----------
    N : int
        节点数
    avg_k : float
        平均度
    topology : str
        拓扑类型: "ER", "BA", "WS"
    p_rewire : float
        WS 重连概率
    seed : int, optional
        随机种子

    Returns
    -------
    G : networkx.Graph

    Raises
    ------
    ValueError
        未知的拓扑类型
    """
    generators = {
        "ER": generate_er_graph,
        "BA": generate_ba_graph,
        "WS": generate_ws_graph,
    }

    if topology not in generators:
        raise ValueError(f"未知拓扑类型: {topology}. 可选: {list(generators.keys())}")

    if topology == "WS":
        return generators[topology](N, avg_k, p_rewire, seed)
    else:
        return generators[topology](N, avg_k, seed)


def compute_network_stats(G: nx.Graph) -> dict:
    """
    计算网络的基本拓扑统计量。

    Parameters
    ----------
    G : networkx.Graph

    Returns
    -------
    stats : dict
        {
            "N": 节点数,
            "E": 边数,
            "avg_k": 平均度,
            "clustering_coeff": 平均聚类系数 C,
            "avg_path_length": 平均路径长度（仅连通图）,
            "degree_assortativity": 度同配系数,
        }
    """
    N = G.number_of_nodes()
    E = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    avg_k = np.mean(degrees) if degrees else 0.0
    C = nx.average_clustering(G)

    # 平均路径长度（仅对连通图计算）
    if nx.is_connected(G):
        avg_path_length = nx.average_shortest_path_length(G)
    else:
        # 对最大连通分量计算
        largest_cc = max(nx.connected_components(G), key=len)
        subG = G.subgraph(largest_cc)
        avg_path_length = nx.average_shortest_path_length(subG)

    # 度同配系数
    try:
        degree_assortativity = nx.degree_assortativity_coefficient(G)
    except Exception:
        degree_assortativity = 0.0

    return {
        "N": N,
        "E": E,
        "avg_k": float(avg_k),
        "clustering_coeff": float(C),
        "avg_path_length": float(avg_path_length),
        "degree_assortativity": float(degree_assortativity),
    }


def assign_edge_signs(G: nx.Graph, negative_frac: float, seed: Optional[int] = None) -> dict:
    """
    为网络边分配正负符号。

    Parameters
    ----------
    G : networkx.Graph
    negative_frac : float
        负边比例 (0.0 ~ 1.0)
    seed : int, optional
        随机种子

    Returns
    -------
    signs : dict
        {(u, v): +1/-1, (v, u): +1/-1, ...}
    """
    rng = np.random.default_rng(seed)
    signs = {}
    for u, v in G.edges():
        sign = -1 if rng.random() < negative_frac else 1
        signs[(u, v)] = sign
        signs[(v, u)] = sign
    return signs
