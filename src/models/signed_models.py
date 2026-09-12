"""
Signed Edge Opinion Dynamics Models (Vectorized + GPU)
======================================================

Extended versions of all 5 opinion dynamics models with signed edge support.
Synchronous models (HK, Altafini) use matrix operations for ~10x speedup.
Optional CuPy GPU acceleration when --gpu flag is used.

Models:
- SignedHK: Synchronous bounded confidence with signed edges (vectorized)
- SignedDeffuant: Asynchronous pairwise with signed edges
- SignedSznajd: Asynchronous group influence with signed edges
- SignedVoter: Asynchronous neighbor copying with signed edges
- SignedAltafini: Synchronous signed-edge dynamics (vectorized, fixed stubborn)
"""

import warnings
import numpy as np
import networkx as nx
from typing import Optional

# Suppress harmless division warnings in vectorized mean computation
np.seterr(divide='ignore', invalid='ignore')

# Auto-detect CuPy for GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = np
    GPU_AVAILABLE = False

from .bounded_confidence import BoundedConfidenceModel
from .extended_models import BaseOpinionModel


def _to_numpy(arr):
    """Convert CuPy array to numpy if needed."""
    if GPU_AVAILABLE and hasattr(arr, 'get'):
        return arr.get()
    return np.asarray(arr)


def _build_sign_matrices(G, signs, use_gpu=False):
    """
    Pre-compute adjacency and sign matrices from graph and sign dict.

    Returns
    -------
    adj : ndarray (N, N), bool — adjacency matrix with self-loops
    sign_mat : ndarray (N, N), float — sign matrix (+1/-1)
    degree : ndarray (N,), float — node degrees (excluding self)
    """
    xp = cp if (use_gpu and GPU_AVAILABLE) else np
    N = G.number_of_nodes()

    adj = xp.zeros((N, N), dtype=xp.bool_)
    sign_mat = xp.zeros((N, N), dtype=xp.float32)

    for (u, v), s in signs.items():
        adj[u, v] = True
        sign_mat[u, v] = s

    # Self-loops: always positive, always within confidence
    xp.fill_diagonal(adj, True)
    sign_mat[xp.diag_indices(N)] = 1.0

    degree = xp.array([d for _, d in G.degree()], dtype=xp.float32)

    return adj, sign_mat, degree


# ═══════════════════════════════════════════════════════════════════════════════
# Signed HK Model (Vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedHKModel(BoundedConfidenceModel):
    """
    Hegselmann-Krause with signed edges (vectorized).

    Standard HK equation:
        x_i(t+1) = (1/|N_i|) * sum_{j in N_i} x_j(t)
        where N_i = {j: |x_i - x_j| < epsilon}

    Signed extension:
        - Positive edges within epsilon: converge toward neighbor mean
        - Negative edges within epsilon: repel from neighbor mean

    Uses matrix operations for ~10x speedup over loop version.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        # Pre-compute matrices
        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )

        # Pre-compute stubborn mask on device
        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N
        eps = self.epsilon

        # Pairwise opinion differences: |x_i - x_j|
        diff = xp.abs(x[:, None] - x[None, :])  # (N, N)

        # Confidence filter: neighbor AND within epsilon
        # N_i = {j: |x_i - x_j| < epsilon}
        within = self.adj & (diff < eps)

        # Split by sign for signed extension
        pos_mask = within & (self.sign_mat > 0)
        neg_mask = within & (self.sign_mat < 0)

        # Weighted sums (broadcast x over rows)
        pos_sum = (pos_mask * x[None, :]).sum(axis=1)
        pos_count = pos_mask.sum(axis=1).astype(xp.float32)
        neg_sum = (neg_mask * x[None, :]).sum(axis=1)
        neg_count = neg_mask.sum(axis=1).astype(xp.float32)

        # Means (avoid division by zero)
        pos_mean = xp.where(pos_count > 0, pos_sum / pos_count, x)
        neg_mean = xp.where(neg_count > 0, neg_sum / neg_count, x)

        # Standard HK update (no damping coefficient)
        # x_i(t+1) = mean of neighbors within epsilon
        # For signed: converge toward positive mean, repel from negative mean
        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask

        # Update: x_i = pos_mean - (neg_mean - x_i) = pos_mean + x_i - neg_mean
        # This is equivalent to: dx = (pos_mean - x) - (neg_mean - x) = pos_mean - neg_mean
        new_x[active] = pos_mean[active] + x[active] - neg_mean[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Signed Deffuant Model
# ═══════════════════════════════════════════════════════════════════════════════

class SignedDeffuantModel(BoundedConfidenceModel):
    """
    Deffuant-Weisbuch with signed edges.

    Positive edge within epsilon: pairwise convergence.
    Negative edge within epsilon: pairwise divergence.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.5,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.signs = signs or {}
        # Pre-compute edge list and signs for fast access
        self._edges = list(G.edges())
        self._edge_signs = np.array([signs.get(e, 1) for e in self._edges], dtype=np.int8)

    def step(self) -> float:
        if not self._edges:
            return 0.0

        idx = self.rng.integers(len(self._edges))
        i, j = self._edges[idx]

        if self.stubborn_mask[i] and self.stubborn_mask[j]:
            return 0.0

        diff = abs(self.opinions[i] - self.opinions[j])
        if diff >= self.epsilon:
            return 0.0

        sign = self._edge_signs[idx]
        delta = 0.0

        if sign > 0:
            if not self.stubborn_mask[i]:
                old_i = self.opinions[i]
                self.opinions[i] += self.mu * (self.opinions[j] - self.opinions[i])
                delta = max(delta, abs(self.opinions[i] - old_i))
            if not self.stubborn_mask[j]:
                old_j = self.opinions[j]
                self.opinions[j] += self.mu * (self.opinions[i] - self.opinions[j])
                delta = max(delta, abs(self.opinions[j] - old_j))
        else:
            if not self.stubborn_mask[i]:
                old_i = self.opinions[i]
                self.opinions[i] -= self.mu * (self.opinions[j] - self.opinions[i])
                delta = max(delta, abs(self.opinions[i] - old_i))
            if not self.stubborn_mask[j]:
                old_j = self.opinions[j]
                self.opinions[j] -= self.mu * (self.opinions[i] - self.opinions[j])
                delta = max(delta, abs(self.opinions[j] - old_j))

        self.opinions = np.clip(self.opinions, 0.0, 1.0)
        return delta

    def run(self, max_iter: int = 1000, tol: float = 1e-6,
            record_interval: int = 1, record_opinions: bool = True) -> dict:
        """Optimized run: batch N random edge updates per iteration."""
        n_edges = len(self._edges)
        if n_edges == 0:
            return {'opinions': self.opinions.copy(), 'converged': True,
                    'n_iter': 0, 'polarization': 0.0, 'n_clusters': 1}

        if record_opinions:
            self.opinion_history = [self.opinions.copy()]

        opinions = self.opinions
        stubborn = self.stubborn_mask
        edge_signs = self._edge_signs
        eps = self.epsilon
        mu = self.mu
        rng = self.rng
        N = self.N

        for it in range(max_iter):
            max_delta = 0.0
            for _ in range(N):
                idx = rng.integers(n_edges)
                i, j = self._edges[idx]
                if stubborn[i] and stubborn[j]:
                    continue
                diff = abs(opinions[i] - opinions[j])
                if diff >= eps:
                    continue
                sign = edge_signs[idx]
                if sign > 0:
                    if not stubborn[i]:
                        d = mu * (opinions[j] - opinions[i])
                        opinions[i] += d
                        max_delta = max(max_delta, abs(d))
                    if not stubborn[j]:
                        d = mu * (opinions[i] - opinions[j])
                        opinions[j] += d
                        max_delta = max(max_delta, abs(d))
                else:
                    if not stubborn[i]:
                        d = -mu * (opinions[j] - opinions[i])
                        opinions[i] += d
                        max_delta = max(max_delta, abs(d))
                    if not stubborn[j]:
                        d = -mu * (opinions[i] - opinions[j])
                        opinions[j] += d
                        max_delta = max(max_delta, abs(d))

            np.clip(opinions, 0.0, 1.0, out=opinions)

            if record_opinions and (it + 1) % record_interval == 0:
                self.opinion_history.append(opinions.copy())

            if max_delta < tol:
                break

        self.opinions = opinions
        result = {
            'opinions': opinions.copy(),
            'converged': max_delta < tol,
            'n_iter': it + 1,
            'polarization': float(4.0 * np.var(opinions)),
            'n_clusters': self._count_clusters(),
        }
        if record_opinions:
            result['opinions_history'] = np.array(self.opinion_history)
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# Signed Sznajd Model
# ═══════════════════════════════════════════════════════════════════════════════

class SignedSznajdModel(BoundedConfidenceModel):
    """
    Sznajd with signed edges.

    Positive edge: if two neighbors agree, they and nearby agents converge.
    Negative edge: if two neighbors agree, they and nearby agents diverge.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.3,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.signs = signs or {}
        self._edges = list(G.edges())
        self._edge_signs = np.array([signs.get(e, 1) for e in self._edges], dtype=np.int8)
        # Pre-compute neighbor arrays for fast access
        self._neighbors = {n: list(G.neighbors(n)) for n in G.nodes()}

    def step(self) -> float:
        if not self._edges:
            return 0.0

        idx = self.rng.integers(len(self._edges))
        i, j = self._edges[idx]

        if self.stubborn_mask[i] and self.stubborn_mask[j]:
            return 0.0

        diff = abs(self.opinions[i] - self.opinions[j])
        if diff >= self.epsilon:
            return 0.0

        sign = self._edge_signs[idx]
        mean_opinion = (self.opinions[i] + self.opinions[j]) / 2.0
        max_delta = 0.0
        direction = 1.0 if sign > 0 else -1.0

        # Update i and j
        for node in [i, j]:
            if not self.stubborn_mask[node]:
                old = self.opinions[node]
                self.opinions[node] += direction * self.mu * (mean_opinion - self.opinions[node])
                max_delta = max(max_delta, abs(self.opinions[node] - old))

        # Update neighbors within epsilon of mean
        for k in set(self._neighbors[i]) | set(self._neighbors[j]):
            if k == i or k == j or self.stubborn_mask[k]:
                continue
            if abs(self.opinions[k] - mean_opinion) < self.epsilon:
                old = self.opinions[k]
                self.opinions[k] += direction * self.mu * (mean_opinion - self.opinions[k])
                max_delta = max(max_delta, abs(self.opinions[k] - old))

        self.opinions = np.clip(self.opinions, 0.0, 1.0)
        return max_delta

    def run(self, max_iter: int = 1000, tol: float = 1e-6,
            record_interval: int = 1, record_opinions: bool = True) -> dict:
        """Optimized run: batch N random edge updates per iteration."""
        n_edges = len(self._edges)
        if n_edges == 0:
            return {'opinions': self.opinions.copy(), 'converged': True,
                    'n_iter': 0, 'polarization': 0.0, 'n_clusters': 1}

        if record_opinions:
            self.opinion_history = [self.opinions.copy()]

        opinions = self.opinions
        stubborn = self.stubborn_mask
        edge_signs = self._edge_signs
        eps = self.epsilon
        mu = self.mu
        rng = self.rng
        N = self.N
        neighbors = self._neighbors

        for it in range(max_iter):
            max_delta = 0.0
            for _ in range(N):
                idx = rng.integers(n_edges)
                i, j = self._edges[idx]
                if stubborn[i] and stubborn[j]:
                    continue
                diff = abs(opinions[i] - opinions[j])
                if diff >= eps:
                    continue
                sign = edge_signs[idx]
                mean_op = (opinions[i] + opinions[j]) / 2.0
                direction = 1.0 if sign > 0 else -1.0
                if not stubborn[i]:
                    d = direction * mu * (mean_op - opinions[i])
                    opinions[i] += d
                    max_delta = max(max_delta, abs(d))
                if not stubborn[j]:
                    d = direction * mu * (mean_op - opinions[j])
                    opinions[j] += d
                    max_delta = max(max_delta, abs(d))
                for k in neighbors[i]:
                    if k != i and k != j and not stubborn[k]:
                        if abs(opinions[k] - mean_op) < eps:
                            d = direction * mu * (mean_op - opinions[k])
                            opinions[k] += d
                            max_delta = max(max_delta, abs(d))
                for k in neighbors[j]:
                    if k != i and k != j and not stubborn[k]:
                        if abs(opinions[k] - mean_op) < eps:
                            d = direction * mu * (mean_op - opinions[k])
                            opinions[k] += d
                            max_delta = max(max_delta, abs(d))

            np.clip(opinions, 0.0, 1.0, out=opinions)

            if record_opinions and (it + 1) % record_interval == 0:
                self.opinion_history.append(opinions.copy())

            if max_delta < tol:
                break

        self.opinions = opinions
        result = {
            'opinions': opinions.copy(),
            'converged': max_delta < tol,
            'n_iter': it + 1,
            'polarization': float(4.0 * np.var(opinions)),
            'n_clusters': self._count_clusters(),
        }
        if record_opinions:
            result['opinions_history'] = np.array(self.opinion_history)
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# Signed Voter Model
# ═══════════════════════════════════════════════════════════════════════════════

class SignedVoterModel(BaseOpinionModel):
    """
    Voter model with signed edges and noise.

    Positive edge: copy neighbor's opinion.
    Negative edge: copy opposite of neighbor's opinion (reflect around 0.5).
    """

    def __init__(self, G: nx.Graph, mu: float = 0.5, sigma: float = 0.01,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False):
        super().__init__(G, stubborn_fraction, seed)
        self.mu = mu
        self.sigma = sigma
        self.signs = signs or {}
        # Pre-compute neighbor lists with signs for fast access
        self._neighbor_signs = {}
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            self._neighbor_signs[node] = [(nb, signs.get((node, nb), 1)) for nb in neighbors]

    def step(self) -> float:
        i = self.rng.integers(self.N)
        if self.stubborn_mask[i]:
            return 0.0

        nb_list = self._neighbor_signs.get(i, [])
        if not nb_list:
            return 0.0

        j, sign = nb_list[self.rng.integers(len(nb_list))]

        old = self.opinions[i]
        if sign > 0:
            self.opinions[i] += self.mu * (self.opinions[j] - self.opinions[i])
        else:
            reflected = 1.0 - self.opinions[j]
            self.opinions[i] += self.mu * (reflected - self.opinions[i])

        self.opinions[i] += self.sigma * self.rng.standard_normal()
        self.opinions = np.clip(self.opinions, 0.0, 1.0)
        return abs(self.opinions[i] - old)

    def run(self, max_iter: int = 1000, tol: float = 1e-6,
            record_interval: int = 1, record_opinions: bool = True) -> dict:
        """Optimized run: batch N random node updates per iteration."""
        if record_opinions:
            self.opinion_history = [self.opinions.copy()]

        opinions = self.opinions
        stubborn = self.stubborn_mask
        nb_signs = self._neighbor_signs
        mu = self.mu
        sigma = self.sigma
        rng = self.rng
        N = self.N

        for it in range(max_iter):
            max_delta = 0.0
            for _ in range(N):
                i = rng.integers(N)
                if stubborn[i]:
                    continue
                nb_list = nb_signs.get(i, [])
                if not nb_list:
                    continue
                j, sign = nb_list[rng.integers(len(nb_list))]
                old = opinions[i]
                if sign > 0:
                    opinions[i] += mu * (opinions[j] - opinions[i])
                else:
                    opinions[i] += mu * ((1.0 - opinions[j]) - opinions[i])
                opinions[i] += sigma * rng.standard_normal()
                max_delta = max(max_delta, abs(opinions[i] - old))

            np.clip(opinions, 0.0, 1.0, out=opinions)

            if record_opinions and (it + 1) % record_interval == 0:
                self.opinion_history.append(opinions.copy())

            if max_delta < tol:
                break

        self.opinions = opinions
        result = {
            'opinions': opinions.copy(),
            'converged': max_delta < tol,
            'n_iter': it + 1,
            'polarization': float(4.0 * np.var(opinions)),
            'n_clusters': self._count_clusters(),
        }
        if record_opinions:
            result['opinions_history'] = np.array(self.opinion_history)
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# Signed Altafini Model (Vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedAltafiniModel(BaseOpinionModel):
    """
    Altafini signed-edge dynamics (vectorized).

    Standard equation:
        dx_i/dt = sum_j A_ij * s_ij * (x_j - x_i)

    This is the signed Laplacian operator.

    Uses matrix operations for ~10x speedup.
    """

    def __init__(self, G: nx.Graph, signs: dict = None,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None,
                 use_gpu: bool = False, **kwargs):
        super().__init__(G, stubborn_fraction, seed)
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        # Pre-compute matrices
        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        # Inverse degree for normalization
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N

        # Opinion differences: x_j - x_i for all (i, j)
        diff = x[None, :] - x[:, None]  # (N, N): diff[i,j] = x_j - x_i

        # Weighted influence: s_ij * (x_j - x_i), only for neighbors
        weighted = self.adj * self.sign_mat * diff  # (N, N)

        # Sum over neighbors and normalize by degree
        # This computes: (1/k_i) * sum_j s_ij * (x_j - x_i)
        influence = weighted.sum(axis=1) * self.inv_degree  # (N,)

        # Standard Altafini update (no damping coefficient)
        # dx = L_signed(x)
        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + influence[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Signed DeGroot Model (Vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedDeGrootModel(BaseOpinionModel):
    """
    DeGroot model with signed edges (vectorized).

    Standard DeGroot: x_i(t+1) = mean(x_j for j in neighbors)
    Signed extension: positive edges attract, negative edges repel.

    dx_i = (1/k_i) * sum_j s_ij * A_ij * (x_j - x_i) = L_s(x_i)

    This is equivalent to the signed Laplacian (same as Altafini without clipping).
    """

    def __init__(self, G: nx.Graph, signs: dict = None,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None,
                 use_gpu: bool = False, **kwargs):
        super().__init__(G, stubborn_fraction, seed)
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)

        # dx_i = (1/k_i) * sum_j s_ij * A_ij * (x_j - x_i)
        diff = x[None, :] - x[:, None]
        weighted = self.adj * self.sign_mat * diff
        influence = weighted.sum(axis=1) * self.inv_degree

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + influence[active]

        # Clip to [0, 1] to prevent overflow with negative edges
        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Signed Friedkin-Johnsen Model (Vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedFJModel(BaseOpinionModel):
    """
    Friedkin-Johnsen model with signed edges (vectorized).

    Standard FJ: x_i = lambda * mean(x_j) + (1 - lambda) * x_i^0
    Signed extension: positive edges attract, negative edges repel.

    dx_i = lambda * L_s(x_i) - (1 - lambda) * (x_i - x_i^0)

    where L_s is the signed Laplacian and x_i^0 is the initial opinion.
    """

    def __init__(self, G: nx.Graph, signs: dict = None,
                 lambda_suscept: float = 0.7,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None,
                 use_gpu: bool = False, **kwargs):
        super().__init__(G, stubborn_fraction, seed)
        self.signs = signs or {}
        self.lambda_suscept = lambda_suscept
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        # Per-node susceptibility (all same value for simplicity)
        self.lambdas = xp.full(self.N, lambda_suscept, dtype=xp.float32) if self.use_gpu else np.full(self.N, lambda_suscept, dtype=np.float32)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        x0 = xp.asarray(self.initial_opinions, dtype=xp.float32)

        # L_s(x) = (1/k_i) * sum_j s_ij * A_ij * (x_j - x_i)
        diff = x[None, :] - x[:, None]
        weighted = self.adj * self.sign_mat * diff
        L_s = weighted.sum(axis=1) * self.inv_degree

        # dx = lambda * L_s - (1 - lambda) * (x - x0)
        dx = self.lambdas * L_s - (1.0 - self.lambdas) * (x - x0)

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Continuous Deffuant Model (软边界，确定性)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedContinuousDeffuantModel(BoundedConfidenceModel):
    """
    Continuous Deffuant with soft boundary (deterministic, synchronous).

    dx_i = Σ_j a_ij·μ·(x_j - x_i)·max(0, 1 - |x_i-x_j|/ε)

    Instead of hard cutoff at ε, uses linear decay.
    Signed extension: negative edges repel.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.5,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False, **kwargs):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N
        eps = self.epsilon

        # Pairwise differences
        diff = x[None, :] - x[:, None]  # (N, N), diff[i,j] = x_j - x_i
        abs_diff = xp.abs(diff)

        # Soft boundary: w_ij = max(0, 1 - |x_i - x_j| / ε)
        weight = xp.maximum(0.0, 1.0 - abs_diff / eps)

        # Signed influence: positive edges attract, negative repel
        influence = self.adj * self.sign_mat * weight * diff

        # Sum over neighbors
        dx = self.mu * influence.sum(axis=1)

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Relative Agreement Model (相对一致，确定性)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedRelativeAgreementModel(BoundedConfidenceModel):
    """
    Relative Agreement model (deterministic, synchronous).

    dx_i = Σ_j a_ij·h_ij·(x_j - x_i)

    where h_ij = overlap(x_i, x_j, ε) / (2ε)
    overlap = max(0, min(x_i+ε, x_j+ε) - max(x_i-ε, x_j-ε))

    Signed extension: negative edges use negative h_ij.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.5,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False, **kwargs):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N
        eps = self.epsilon

        # Pairwise differences
        diff = x[None, :] - x[:, None]  # diff[i,j] = x_j - x_i

        # Relative agreement: overlap of [x_i-ε, x_i+ε] and [x_j-ε, x_j+ε]
        # overlap = max(0, min(x_i+ε, x_j+ε) - max(x_i-ε, x_j-ε))
        x_i = x[:, None]  # (N, 1)
        x_j = x[None, :]  # (1, N)

        overlap = xp.maximum(0.0,
            xp.minimum(x_i + eps, x_j + eps) - xp.maximum(x_i - eps, x_j - eps))

        # h_ij = overlap / (2ε), normalized to [0, 1]
        h = overlap / (2.0 * eps)

        # Signed influence
        influence = self.adj * self.sign_mat * h * diff

        # Sum over neighbors
        dx = self.mu * influence.sum(axis=1)

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Heterogeneous Bounded Confidence Model (异质置信，确定性)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedHeterogeneousBCModel(BoundedConfidenceModel):
    """
    Heterogeneous Bounded Confidence (deterministic, synchronous).

    dx_i = Σ_{j: |x_i-x_j|<ε_i} a_ij·(x_j - x_i)

    Each agent has its own confidence bound ε_i, sampled from U[ε_min, ε_max].
    Signed extension: negative edges repel within confidence.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.5,
                 signs: dict = None, stubborn_fraction: float = 0.0,
                 seed: Optional[int] = None, use_gpu: bool = False, **kwargs):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        # Per-agent confidence bounds: ε_i ~ U[0.5*ε, 1.5*ε]
        self.epsilon_i = self.rng.uniform(0.5 * epsilon, 1.5 * epsilon, self.N).astype(np.float32)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)
            self._epsilon_i = cp.asarray(self.epsilon_i)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N

        # Pairwise differences
        diff = x[None, :] - x[:, None]  # diff[i,j] = x_j - x_i
        abs_diff = xp.abs(diff)

        # Per-agent confidence: ε_i for each row
        eps_i = self._epsilon_i if self.use_gpu else self.epsilon_i
        within = abs_diff < eps_i[:, None]  # (N, N)

        # Signed influence within confidence
        influence = self.adj * self.sign_mat * within * diff

        # Sum and normalize by degree
        dx = self.mu * influence.sum(axis=1) * self.inv_degree

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# DeGroot-Friedkin Self-Censoring Model (自我审查，确定性)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedDeGrootFriedkinModel(BaseOpinionModel):
    """
    DeGroot-Friedkin with self-censoring (deterministic, synchronous).

    dx_i = Σ_j a_ij·(x_j - x_i)·(1 - |x_i|)

    Extreme opinions (|x_i| → 1) slow down updates.
    Signed extension: negative edges repel.
    """

    def __init__(self, G: nx.Graph, signs: dict = None,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None,
                 use_gpu: bool = False, **kwargs):
        super().__init__(G, stubborn_fraction, seed)
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)

        # Signed Laplacian
        diff = x[None, :] - x[:, None]
        weighted = self.adj * self.sign_mat * diff
        L_s = weighted.sum(axis=1) * self.inv_degree

        # Self-censoring factor: (1 - |x_i|)
        # Map from [0,1] to [-1,1] for the censoring
        x_centered = 2.0 * x - 1.0  # Map [0,1] to [-1,1]
        censor = 1.0 - xp.abs(x_centered)

        # dx = L_s * (1 - |x_i|)
        dx = L_s * censor

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Bounded Confidence with Repulsion (置信+排斥，确定性)
# ═══════════════════════════════════════════════════════════════════════════════

class SignedBCRepulsionModel(BoundedConfidenceModel):
    """
    Bounded Confidence with Repulsion (deterministic, synchronous).

    dx_i = Σ_j a_ij·(x_j - x_i)·[I(|x_i-x_j|<ε) - γ·I(|x_i-x_j|>ε)]

    Near: attract (within ε), Far: repel (beyond ε).
    Signed extension: negative edges always repel.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.5,
                 gamma: float = 0.1, signs: dict = None,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None,
                 use_gpu: bool = False, **kwargs):
        super().__init__(G, epsilon, stubborn_fraction, seed)
        self.mu = mu
        self.gamma = gamma
        self.signs = signs or {}
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.xp = cp if self.use_gpu else np

        self.adj, self.sign_mat, self.degree = _build_sign_matrices(
            G, self.signs, use_gpu=self.use_gpu
        )
        self.inv_degree = 1.0 / self.xp.maximum(self.degree, 1.0)

        if self.use_gpu:
            self._stubborn = cp.asarray(self.stubborn_mask)

    def step(self) -> float:
        xp = self.xp
        x = xp.asarray(self.opinions, dtype=xp.float32)
        N = self.N
        eps = self.epsilon
        gamma = self.gamma

        # Pairwise differences
        diff = x[None, :] - x[:, None]
        abs_diff = xp.abs(diff)

        # Attract within ε, repel beyond ε
        within = abs_diff < eps
        beyond = abs_diff >= eps

        # Weight: +1 within, -γ beyond
        weight = xp.where(within, 1.0, -gamma)

        # Signed influence
        influence = self.adj * self.sign_mat * weight * diff

        # Sum over neighbors
        dx = self.mu * influence.sum(axis=1) * self.inv_degree

        new_x = x.copy()
        active = ~self._stubborn if self.use_gpu else ~self.stubborn_mask
        new_x[active] = x[active] + dx[active]

        new_x = xp.clip(new_x, 0.0, 1.0)
        delta = float(xp.max(xp.abs(new_x - x)))
        self.opinions = _to_numpy(new_x)
        return delta


# ═══════════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════════

SIGNED_MODEL_REGISTRY = {
    'hk': SignedHKModel,
    'deffuant': SignedDeffuantModel,
    'sznajd': SignedSznajdModel,
    'voter': SignedVoterModel,
    'altafini': SignedAltafiniModel,
    'degroot': SignedDeGrootModel,
    'friedkin_johnsen': SignedFJModel,
    # New deterministic models
    'continuous_deffuant': SignedContinuousDeffuantModel,
    'relative_agreement': SignedRelativeAgreementModel,
    'heterogeneous_bc': SignedHeterogeneousBCModel,
    'degroot_friedkin': SignedDeGrootFriedkinModel,
    'bc_repulsion': SignedBCRepulsionModel,
}


def get_signed_model(model_name: str, G: nx.Graph, signs: dict, **kwargs):
    """
    Factory function to instantiate a signed model by name.
    """
    if model_name not in SIGNED_MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(SIGNED_MODEL_REGISTRY.keys())}")

    cls = SIGNED_MODEL_REGISTRY[model_name]
    return cls(G, signs=signs, **kwargs)
