"""
Extended Opinion Dynamics Models
================================

Implement additional models for robust equation discovery:
- Voter Model
- Sznajd Model
- Friedkin-Johnsen Model
- DeGroot Model
- Altafini Model (signed networks)
"""

import numpy as np
import networkx as nx
from typing import Optional


class BaseOpinionModel:
    """Base class for opinion dynamics models."""

    def __init__(self, G: nx.Graph, stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        self.G = G
        self.N = G.number_of_nodes()
        self.rng = np.random.default_rng(seed)
        self.opinions = self.rng.uniform(0, 1, self.N)
        self.initial_opinions = self.opinions.copy()

        # Stubborn agents
        self.stubborn_fraction = stubborn_fraction
        n_stubborn = int(self.N * stubborn_fraction)
        self.stubborn_mask = np.zeros(self.N, dtype=bool)
        if n_stubborn > 0:
            stubborn_ids = self.rng.choice(self.N, n_stubborn, replace=False)
            self.stubborn_mask[stubborn_ids] = True

    def step(self) -> float:
        raise NotImplementedError

    def run(self, max_iter: int = 1000, tol: float = 1e-6,
            record_interval: int = 1, record_opinions: bool = True) -> dict:
        if record_opinions:
            history = [self.opinions.copy()]
            self.opinion_history = [self.opinions.copy()]

        for i in range(max_iter):
            delta = self.step()

            if record_opinions:
                if (i + 1) % record_interval == 0:
                    self.opinion_history.append(self.opinions.copy())
                history.append(self.opinions.copy())

            if delta < tol:
                break

        result = {
            'opinions': self.opinions.copy(),
            'converged': delta < tol,
            'n_iter': i + 1,
            'polarization': float(4.0 * np.var(self.opinions)),
            'n_clusters': self._count_clusters(),
        }
        if record_opinions:
            result['history'] = np.array(history)
            result['opinions_history'] = np.array(self.opinion_history)
            result['adjacency'] = nx.to_numpy_array(self.G)
        return result

    def _count_clusters(self, threshold: float = 0.01) -> int:
        sorted_opinions = np.sort(self.opinions)
        gaps = np.diff(sorted_opinions)
        return int(1 + np.sum(gaps > threshold))


class VoterModel(BaseOpinionModel):
    """
    Voter Model

    At each step, randomly select a node i and one of its neighbors j.
    Node i copies the opinion of node j.

    Continuous version: x_i = x_i + mu * (x_j - x_i)
    where mu is the convergence rate.
    """

    def __init__(self, G: nx.Graph, mu: float = 0.5, stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        self.mu = mu

    def step(self) -> float:
        # Randomly select a node
        i = self.rng.integers(self.N)

        # Skip stubborn nodes
        if self.stubborn_mask[i]:
            return 0.0

        # Get neighbors
        neighbors = list(self.G.neighbors(i))
        if len(neighbors) == 0:
            return 0.0

        # Randomly select a neighbor
        j = neighbors[self.rng.integers(len(neighbors))]

        # Copy with convergence rate
        old = self.opinions[i]
        self.opinions[i] = self.opinions[i] + self.mu * (self.opinions[j] - self.opinions[i])

        return float(abs(self.opinions[i] - old))


class SznajdModel(BaseOpinionModel):
    """
    Sznajd Model (USDF - United We Stand, Divided We Fall)

    Modified continuous version with bounded confidence:
    - Randomly select an edge (i, j)
    - If |x_i - x_j| < epsilon (within confidence bound):
      Both agents move toward their mean, AND their neighbors
      within confidence bound also move toward the mean.
    - Agents outside the confidence bound are not influenced.
    - Stubborn agents never change.

    This produces a clear phase transition: for small epsilon,
    clusters form and polarization is high; for large epsilon,
    everything merges to consensus.
    """

    def __init__(self, G: nx.Graph, epsilon: float = 0.3, mu: float = 0.3,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        self.epsilon = epsilon
        self.mu = mu

    def step(self) -> float:
        edges = list(self.G.edges())
        if len(edges) == 0:
            return 0.0

        idx = self.rng.integers(len(edges))
        i, j = edges[idx]

        if self.stubborn_mask[i] and self.stubborn_mask[j]:
            return 0.0

        diff = abs(self.opinions[i] - self.opinions[j])
        max_delta = 0.0

        if diff < self.epsilon:
            mean_opinion = (self.opinions[i] + self.opinions[j]) / 2

            # Update i and j
            old_i, old_j = self.opinions[i], self.opinions[j]
            if not self.stubborn_mask[i]:
                self.opinions[i] += self.mu * (mean_opinion - self.opinions[i])
            if not self.stubborn_mask[j]:
                self.opinions[j] += self.mu * (mean_opinion - self.opinions[j])
            max_delta = max(max_delta, abs(self.opinions[i] - old_i), abs(self.opinions[j] - old_j))

            # Influence neighbors of i (only within confidence bound)
            for k in self.G.neighbors(i):
                if k != j and not self.stubborn_mask[k]:
                    if abs(self.opinions[k] - mean_opinion) < self.epsilon:
                        old_k = self.opinions[k]
                        self.opinions[k] += self.mu * (mean_opinion - self.opinions[k])
                        max_delta = max(max_delta, abs(self.opinions[k] - old_k))

            # Influence neighbors of j (only within confidence bound)
            for k in self.G.neighbors(j):
                if k != i and not self.stubborn_mask[k]:
                    if abs(self.opinions[k] - mean_opinion) < self.epsilon:
                        old_k = self.opinions[k]
                        self.opinions[k] += self.mu * (mean_opinion - self.opinions[k])
                        max_delta = max(max_delta, abs(self.opinions[k] - old_k))

        return float(max_delta)


class FriedkinJohnsenModel(BaseOpinionModel):
    """
    Friedkin-Johnsen Model

    Each agent has an initial stubborn opinion (anchor).
    The update rule combines social influence with stubbornness:
    x_i = lambda_i * (weighted average of neighbors) + (1 - lambda_i) * x_i^0

    where lambda_i is the susceptibility to social influence.
    """

    def __init__(self, G: nx.Graph, lambda_suscept: float = 0.7,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        self.lambda_suscept = lambda_suscept
        # Each node has its own susceptibility
        self.lambdas = np.full(self.N, lambda_suscept)

    def step(self) -> float:
        new_opinions = self.opinions.copy()

        for i in range(self.N):
            if self.stubborn_mask[i]:
                continue  # stubborn nodes do not update

            neighbors = list(self.G.neighbors(i))
            if len(neighbors) == 0:
                continue

            # Weighted average of neighbors (uniform weights)
            neighbor_mean = np.mean(self.opinions[neighbors])

            # FJ update: combine social influence with initial opinion
            new_opinions[i] = (self.lambdas[i] * neighbor_mean +
                              (1 - self.lambdas[i]) * self.initial_opinions[i])

        delta = float(np.max(np.abs(new_opinions - self.opinions)))
        self.opinions = new_opinions
        return delta


class DeGrootModel(BaseOpinionModel):
    """
    DeGroot Model

    Each agent updates to the weighted average of neighbors' opinions.
    No bounded confidence threshold.

    x_i(t+1) = sum_j w_ij * x_j(t)

    where w_ij = A_ij / k_i (uniform weights on neighbors).

    With stubborn_fraction > 0, a fraction of agents never update opinions.
    This creates a polarization phase transition: as stubborn_fraction increases,
    the system transitions from consensus to polarization.
    """

    def __init__(self, G: nx.Graph, stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        # Precompute degree
        self.degree = np.array([G.degree(i) for i in range(self.N)], dtype=float)
        self.degree[self.degree == 0] = 1  # avoid division by zero

    def step(self) -> float:
        new_opinions = self.opinions.copy()

        for i in range(self.N):
            if self.stubborn_mask[i]:
                continue  # stubborn nodes do not update

            neighbors = list(self.G.neighbors(i))
            if len(neighbors) == 0:
                continue

            # Uniform weighted average
            new_opinions[i] = np.mean(self.opinions[neighbors])

        delta = float(np.max(np.abs(new_opinions - self.opinions)))
        self.opinions = new_opinions
        return delta


class AltafiniModel(BaseOpinionModel):
    """
    Altafini Model (Signed Networks)

    Standard equation:
        dx_i/dt = sum_j A_ij * s_ij * (x_j - x_i)

    This is the signed Laplacian operator.
    Positive edges: attracted to neighbor's opinion
    Negative edges: repelled from neighbor's opinion
    """

    def __init__(self, G: nx.Graph, negative_frac: float = 0.2, stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        self.negative_frac = negative_frac

        # Assign signs to edges
        self.signs = {}
        for u, v in G.edges():
            if self.rng.random() < negative_frac:
                self.signs[(u, v)] = -1
                self.signs[(v, u)] = -1
            else:
                self.signs[(u, v)] = 1
                self.signs[(v, u)] = 1

    def step(self) -> float:
        new_opinions = self.opinions.copy()

        for i in range(self.N):
            neighbors = list(self.G.neighbors(i))
            if len(neighbors) == 0:
                continue

            # Weighted sum with signs: sum_j s_ij * (x_j - x_i)
            influence = 0.0
            for j in neighbors:
                s_ij = self.signs.get((i, j), 1)
                influence += s_ij * (self.opinions[j] - self.opinions[i])

            # Normalize by degree
            influence /= len(neighbors)

            # Standard Altafini update (no damping coefficient)
            new_opinions[i] = self.opinions[i] + influence

        # Clip to [0, 1]
        new_opinions = np.clip(new_opinions, 0, 1)

        delta = float(np.max(np.abs(new_opinions - self.opinions)))
        self.opinions = new_opinions
        return delta


class ContinuousVoterModel(BaseOpinionModel):
    """
    Continuous Voter Model (with noise)

    dx_i = mu * (x_j - x_i) + sigma * noise

    where j is a randomly selected neighbor.
    """

    def __init__(self, G: nx.Graph, mu: float = 0.5, sigma: float = 0.01,
                 stubborn_fraction: float = 0.0, seed: Optional[int] = None):
        super().__init__(G, stubborn_fraction, seed)
        self.mu = mu
        self.sigma = sigma

    def step(self) -> float:
        # Randomly select a node
        i = self.rng.integers(self.N)

        # Skip stubborn nodes
        if self.stubborn_mask[i]:
            return 0.0

        neighbors = list(self.G.neighbors(i))
        if len(neighbors) == 0:
            return 0.0

        # Randomly select a neighbor
        j = neighbors[self.rng.integers(len(neighbors))]

        old = self.opinions[i]

        # Update with noise
        self.opinions[i] = self.opinions[i] + self.mu * (self.opinions[j] - self.opinions[i])
        self.opinions[i] += self.sigma * self.rng.standard_normal()

        # Clip to [0, 1]
        self.opinions[i] = np.clip(self.opinions[i], 0, 1)

        return float(abs(self.opinions[i] - old))


# Model registry
MODEL_REGISTRY = {
    'voter': VoterModel,
    'sznajd': SznajdModel,
    'friedkin_johnsen': FriedkinJohnsenModel,
    'degroot': DeGrootModel,
    'altafini': AltafiniModel,
    'continuous_voter': ContinuousVoterModel,
}


def get_model(model_name: str, G: nx.Graph, **kwargs):
    """Get a model instance by name."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](G, **kwargs)
