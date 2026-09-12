#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Out-of-dictionary (OOD) target dynamics — audit item B
======================================================
The paper's targets all lie inside the 30-operator vocabulary (Table ops,
EnrichedCandidateLibrary.build).  This experiment asks the honest question:
what happens when the TRUE dynamics contain a term NOT in the operator
vocabulary?  Three targets, each built on the certified-identity protocol used
for the main data (analytical dx, clipping x to [0,1], stubborn agents frozen):

  OOD-1 'smooth-excess'  hk identity + 0.3*sin(pi*mean_j x_j)   [smooth, no
         trig operator -> may be approximated by library combos]
  OOD-2 'gaussian-kernel' altafini identity + 0.2*mean_j exp(-(x_i-x_j)^2)(x_j-x_i)
         [structured kernel, no library analog -> inexpressible]
  OOD-3 'shifted-gate'   bc_repulsion BUT gate at 0.15 instead of true eps=0.3
         [threshold operator with wrong physical break point -> library has the
          right grammar but the wrong value]

Each target is discovered with the EXACT production pipeline (seed 42, zero
code change).  A control run (no OOD term) verifies the pipeline still hits
R^2=1 under this generator.  Output CSV records equation, R^2, term count and
the detected model characteristics.

Usage:
    python run_ood_experiment.py
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd
import networkx as nx

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from src.models.network_models import assign_edge_signs  # sign assignment
from generate_timeseries_data import compute_node_features
from run_fonsed import run_fonsed_pipeline

SEED = 42
N_PER_TARGET = 3           # configs per OOD target
N, AVG_K, CHI, MAX_ITER = 200, 6, 0.2, 300
TOPO = 'WS'
OOD_BASE_ID = 91000


# ---------------------------------------------------------------------------
# OOD dx functions: (X, G, signs, eps) -> dx  (node vector, stubborn frozen)
# ---------------------------------------------------------------------------
def _stubborn_mask(G, chi, rng):
    n = G.number_of_nodes()
    k = int(round(chi * n))
    idx = rng.choice(n, size=k, replace=False)
    return np.zeros(n, dtype=bool), set(idx.tolist())


def ood_smooth_excess(X, G, signs, eps):
    """hk style + smooth excess term (no trig operator in library)."""
    A = nx.to_numpy_array(G)
    S = np.zeros_like(A)
    for (u, v), s in signs.items():
        S[u, v] = s; S[v, u] = s
    d = A @ np.sign(X)                       # signed Laplacian
    L_eps = np.zeros_like(X)
    for j in range(len(X)):
        nbs = np.nonzero(A[j])[0]
        if len(nbs):
            mask = np.abs(X[nbs] - X[j]) < eps
            L_eps[j] = A[j, nbs][mask] @ (X[nbs][mask] - X[j]) if mask.any() else 0.0
    L_eps_s = np.zeros_like(X)
    for j in range(len(X)):
        nbs = np.nonzero(A[j])[0]
        if len(nbs):
            se = S[j, nbs]
            mask = np.abs(X[nbs] - X[j]) < eps
            L_eps_s[j] = np.sum(se[mask] * (X[nbs][mask] - X[j])) if mask.any() else 0.0
    excess = np.array([0.3 * np.sin(np.pi * np.mean(X[nbs])) if len(nbs := np.nonzero(A[j])[0]) else 0.0 for j in range(len(X))])
    return 1.0 * L_eps_s + excess


def ood_gaussian_kernel(X, G, signs, eps):
    """altafini identity + Gaussian-kernel coupling (no library analog)."""
    A = nx.to_numpy_array(G)
    S = np.zeros_like(A)
    for (u, v), s in signs.items():
        S[u, v] = s; S[v, u] = s
    Ls = np.zeros_like(X)
    kern = np.zeros_like(X)
    for j in range(len(X)):
        nbs = np.nonzero(A[j])[0]
        if len(nbs):
            diffs = X[nbs] - X[j]
            Ls[j] = np.sum(S[j, nbs] * diffs)
            kern[j] = np.mean(np.exp(-(diffs ** 2)) * diffs)
    return 1.0 * Ls + 0.2 * kern


def ood_shifted_gate(X, G, signs, eps):
    """bc_repulsion grammar BUT the gate sits at 0.15, wrong for eps=0.3."""
    A = nx.to_numpy_array(G)
    within_gate = 0.15
    dx = np.zeros_like(X)
    for j in range(len(X)):
        nbs = np.nonzero(A[j])[0]
        if not len(nbs):
            continue
        diffs = X[nbs] - X[j]
        w = np.abs(diffs) < within_gate
        rep = np.where(w, 0.10 * diffs, 0.0).sum() \
            - np.where(~w, 0.15 * diffs, 0.0).sum()
        dx[j] = 0.5 * rep
    return dx


# control: original identities (verifies the generator)
def ood_control(X, G, signs, eps):
    A = nx.to_numpy_array(G)
    dx = np.zeros_like(X)
    for j in range(len(X)):
        nbs = np.nonzero(A[j])[0]
        if not len(nbs):
            continue
        sd = np.array([signs.get((j, k), signs.get((k, j), 1)) for k in nbs])
        dx[j] = np.sum(sd * (X[nbs] - X[j])) if len(nbs) else 0.0
    return dx


FUNCS = {
    'ood_smooth_excess': (ood_smooth_excess, 'hk'),
    'ood_gaussian_kernel': (ood_gaussian_kernel, 'altafini'),
    'ood_shifted_gate': (ood_shifted_gate, 'bc_repulsion'),
    'control': (ood_control, 'altafini'),
}
MODEL_EPS = {'hk': 0.3, 'altafini': None, 'bc_repulsion': 0.3}


# ---------------------------------------------------------------------------
# simulation under the certified-identity protocol
# ---------------------------------------------------------------------------
def simulate(target, G, signs, eps, postsigns_sum):
    fn, _ = FUNCS[target][:2]
    n = G.number_of_nodes()
    rng = np.random.RandomState(SEED + 7 * list(FUNCS).index(target))
    x0 = rng.uniform(0.0, 1.0, n)
    stubborn = rng.choice(n, size=int(round(CHI * n)), replace=False)
    x = x0.copy()
    xs = [x.copy()]
    for _ in range(MAX_ITER):
        xf = x.copy()
        xf[stubborn] = x0[stubborn]
        dx = fn(xf, G, signs, eps)
        dx[stubborn] = 0.0
        xn = np.clip(xf + dx, 0.0, 1.0)
        xn[stubborn] = x0[stubborn]
        xs.append(xn.copy())
        if np.max(np.abs(xn - xf)) < 1e-8:
            break
        x = xn
    H = np.array(xs)
    return H, stubborn


def build_df(target, cid, G, signs, eps):
    H, stubborn = simulate(target, G, signs, eps, None)
    n = G.number_of_nodes()
    sset = set(stubborn.tolist())
    rows = []
    # fixed node-level features (clustering does not depend on t)
    clust = np.array([nx.clustering(G, i) for i in range(n)])
    deg = np.array([d for _, d in G.degree()])
    xs = []
    for t in range(len(H) - 1):
        x_t = H[t]; x_t1 = H[t + 1]
        feats = compute_node_features(G, signs, x_t)
        for i in range(n):
            rows.append({
                'config_id': cid, 'model': 'ood', 't': t, 'node_id': i,
                'x': float(x_t[i]), 'dx_dt': float(x_t1[i] - x_t[i]),
                'x_pos_mean': float(feats['x_pos_mean'][i]),
                'x_neg_mean': float(feats['x_neg_mean'][i]),
                'k_pos': int(feats['k_pos'][i]), 'k_neg': int(feats['k_neg'][i]),
                'k_total': int(deg[i]), 'clustering': float(clust[i]),
                'is_stubborn': int(i in sset),
                'epsilon': eps if eps is not None else -1.0,
                'chi': CHI, 'f_negative': 0.0, 'topology': TOPO,
            })
    return pd.DataFrame(rows)


def make_graph(rng):
    G = nx.watts_strogatz_graph(N, AVG_K, 0.1, seed=SEED)
    signs = assign_edge_signs(G, negative_frac=0.0, seed=SEED)
    return G, signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    rng = np.random.RandomState(SEED)
    out = []
    targets = ['control', 'ood_smooth_excess', 'ood_gaussian_kernel',
               'ood_shifted_gate'] if not args.smoke else ['ood_gaussian_kernel']
    for target in targets:
        fn, model = FUNCS[target]
        eps = MODEL_EPS[model]
        n_cfg = 1 if args.smoke else N_PER_TARGET
        for k in range(n_cfg):
            cid = OOD_BASE_ID + 100 * len(out) + k
            G, signs = make_graph(rng)
            adj = np.array(nx.to_numpy_array(G))
            sign_m = np.zeros_like(adj)
            for (u, v), s in signs.items():
                sign_m[u, v] = s; sign_m[v, u] = s
            df_c = build_df(target, cid, G, signs, eps)
            adj_map = {cid: (adj, sign_m)}
            res = run_fonsed_pipeline(cid, df_c, model, adj_matrices=adj_map,
                                      verbose=False)
            best = res['discovery']['best']
            act = best.get('active_indices', []) or []
            out.append({
                'target': target, 'config_id': cid, 'model': model, 'eps': eps,
                'r2_full': best.get('r2_full', float('nan')),
                'smape': best.get('smape', float('nan')),
                'n_terms': int(len(act)),
                'equation': best.get('equation', ''),
            })
            print(f'[{target}] cfg{cid} r2={out[-1]["r2_full"]:.4f} '
                  f'terms={out[-1]["n_terms"]}  {out[-1]["equation"][:100]}',
                  flush=True)
    out_df = pd.DataFrame(out)
    p = os.path.join(BASE, 'results/validation/ood_v1.csv')
    out_df.to_csv(p, index=False)
    print(f'\nwrote {len(out_df)} rows -> {p}', flush=True)


if __name__ == '__main__':
    main()