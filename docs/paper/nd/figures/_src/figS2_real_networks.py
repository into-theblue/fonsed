"""
Fig S2 — Real signed-network visualisations (2 rows x 3 cols).
Row 1: force-directed layouts (node colour = degree, green edges = +1, red edges = -1)
Row 2: signed adjacency matrices (green = +1, red = -1, yellow = 0)

Preprocessing per SI 1.4:
  1. sign-aware undirectedization (edge is negative if either direction is negative)
  2. largest connected component
  3. BFS-induced N=200 subgraph rooted at highest-degree node
"""

import os
import numpy as np
import networkx as nx
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ── MANDATORY: editable SVG / PDF text ──────────────────────────────────
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
# ── Style ───────────────────────────────────────────────────────────────
plt.rcParams['font.size'] = 9
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['legend.frameon'] = False

# Palette
GREEN_POS = '#2E9E44'
RED_NEG   = '#E53935'
BG_ZERO   = '#FFF8D7'   # pale yellow for zero entries

BASE_DIR = r"C:\Users\HONOR\Desktop\Opinion Polarization"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR  = os.path.join(BASE_DIR, r"docs\paper\nd\figures")

TARGET_N = 200
SEED = 42
np.random.seed(SEED)


# ── Helpers ─────────────────────────────────────────────────────────────

def load_bitcoin(path):
    """Load Bitcoin Alpha/OTC CSV: source,target,rating,time -> sign in {-1, +1}."""
    edges = {}
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3:
                continue
            src, tgt = int(parts[0]), int(parts[1])
            rating = int(parts[2])
            sign = 1 if rating > 0 else -1
            u, v = min(src, tgt), max(src, tgt)
            # sign-aware undirected: negative if either direction is negative
            if (u, v) in edges:
                if sign < 0:
                    edges[(u, v)] = -1
            else:
                edges[(u, v)] = sign
    return edges


def load_wikirfa(path):
    """Load Wikipedia RfA: parse VOT field from each block."""
    edges = {}
    src = tgt = None
    vot = 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('SRC:'):
                src = line[4:].strip()
            elif line.startswith('TGT:'):
                tgt = line[4:].strip()
            elif line.startswith('VOT:'):
                try:
                    vot = int(line[4:].strip())
                except ValueError:
                    vot = 0
            elif line == '' and src is not None and tgt is not None:
                if vot != 0:
                    sign = 1 if vot > 0 else -1
                    u, v = sorted([src, tgt])
                    if (u, v) in edges:
                        if sign < 0:
                            edges[(u, v)] = -1
                    else:
                        edges[(u, v)] = sign
                src = tgt = None
                vot = 0
        # last block
        if src is not None and tgt is not None and vot != 0:
            sign = 1 if vot > 0 else -1
            u, v = sorted([src, tgt])
            if (u, v) in edges:
                if sign < 0:
                    edges[(u, v)] = -1
            else:
                edges[(u, v)] = sign
    return edges


def build_signed_graph(edges, max_nodes=1000):
    """
    Build nx.Graph with sign attribute from undirected sign-aware edges.
    Extracts LCC; if larger than max_nodes, takes a max_nodes-node
    BFS-induced subgraph from highest-degree node for visualisability.
    Returns (G, neg_frac, n_full_lcc, e_full_lcc, nf_full_lcc)
    """
    G = nx.Graph()
    for (u, v), s in edges.items():
        G.add_edge(u, v, sign=s)

    # largest connected component
    lcc = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(lcc).copy()

    # stats for the full LCC
    n_full = len(G_lcc)
    e_full = G_lcc.number_of_edges()
    nf_full = (sum(1 for _, _, d in G_lcc.edges(data=True) if d['sign'] < 0)
               / e_full if e_full > 0 else 0.0)

    if len(G_lcc) <= max_nodes:
        G_sub = G_lcc
    else:
        # BFS from highest-degree node, take first max_nodes
        degrees = dict(G_lcc.degree())
        root = max(degrees, key=degrees.get)
        bfs_nodes = list(nx.bfs_tree(G_lcc, root).nodes())[:max_nodes]
        G_sub = G_lcc.subgraph(bfs_nodes).copy()

    # reindex nodes to 0..N-1 for clean adjacency matrix
    nodes = list(G_sub.nodes())
    mapping = {n: i for i, n in enumerate(nodes)}
    G_sub = nx.relabel_nodes(G_sub, mapping)

    n_neg = sum(1 for _, _, d in G_sub.edges(data=True) if d['sign'] < 0)
    n_edges = G_sub.number_of_edges()
    neg_frac = n_neg / n_edges if n_edges > 0 else 0.0

    return G_sub, neg_frac, n_full, e_full, nf_full


# ── Load & process all three networks ───────────────────────────────────

networks = []  # (name, G, neg_frac, n_full_lcc, e_full_lcc, nf_full_lcc)

# a/d — Bitcoin Alpha
path = os.path.join(DATA_DIR, "soc-sign-bitcoinalpha.csv", "soc-sign-bitcoinalpha.csv")
edges_ba = load_bitcoin(path)
G_ba, nf_ba, nf_ba_full, ef_ba_full, fnf_ba = build_signed_graph(edges_ba, max_nodes=600)
networks.append(("Bitcoin Alpha", G_ba, nf_ba, nf_ba_full, ef_ba_full, fnf_ba))

# b/e — Bitcoin OTC
path = os.path.join(DATA_DIR, "soc-sign-bitcoinotc.csv", "soc-sign-bitcoinotc.csv")
edges_otc = load_bitcoin(path)
G_otc, nf_otc, nf_otc_full, ef_otc_full, fnf_otc = build_signed_graph(edges_otc, max_nodes=600)
networks.append(("Bitcoin OTC", G_otc, nf_otc, nf_otc_full, ef_otc_full, fnf_otc))

# c/f — Wikipedia RfA
path = os.path.join(DATA_DIR, "wiki-RfA.txt", "wiki-RfA.txt")
edges_wiki = load_wikirfa(path)
G_wiki, nf_wiki, nf_wiki_full, ef_wiki_full, fnf_wiki = build_signed_graph(edges_wiki, max_nodes=600)
networks.append(("Wikipedia RfA", G_wiki, nf_wiki, nf_wiki_full, ef_wiki_full, fnf_wiki))


# ── Precompute layouts ─────────────────────────────────────────────────

layouts = []
for name, G, nf, nf_full, ef_full, fnf in networks:
    # use a soft k for open layout
    k_val = 3.0 / np.sqrt(len(G))
    pos = nx.spring_layout(G, seed=SEED, k=k_val, iterations=100)
    layouts.append(pos)


# ── Figure ──────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(11, 7.0))

panel_labels = ['a', 'b', 'c', 'd', 'e', 'f']

# Custom colormap for adjacency matrix: red (-1) -> yellow (0) -> green (+1)
cdict = {
    'red':   [(0.0, 0.9, 0.9), (0.5, 1.0, 1.0), (1.0, 0.18, 0.18)],
    'green': [(0.0, 0.22, 0.22), (0.5, 0.97, 0.97), (1.0, 0.62, 0.62)],
    'blue':  [(0.0, 0.21, 0.21), (0.5, 0.84, 0.84), (1.0, 0.27, 0.27)],
}
sign_cmap = LinearSegmentedColormap('sign_map', cdict)

for col, (name, G, nf, n_full, e_full, nf_full) in enumerate(networks):
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    # ── Row 1: network layout ────────────────────────────────────
    ax_top = axes[0, col]
    pos = layouts[col]

    # edges by sign
    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] > 0]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d['sign'] < 0]

    # node sizes and colors (degree) — use cool tones to not clash with green/red edges
    degrees = np.array([d for _, d in G.degree()])
    node_colors = np.log1p(degrees)  # log-scale for visibility of small-degree nodes

    nx.draw_networkx_edges(G, pos, edgelist=pos_edges, edge_color=GREEN_POS,
                           width=0.4, alpha=0.5, ax=ax_top)
    nx.draw_networkx_edges(G, pos, edgelist=neg_edges, edge_color=RED_NEG,
                           width=0.4, alpha=0.65, ax=ax_top)
    sc = nx.draw_networkx_nodes(G, pos, node_size=8,
                                node_color=node_colors, cmap='BuPu',
                                ax=ax_top, alpha=0.95, linewidths=0.3,
                                edgecolors='#333333')

    ax_top.set_title(f"{name}\nLCC: N={n_full:,}, E={e_full:,}, "
                     f"$f_{{neg}}$={nf_full:.3f}",
                     fontsize=9, fontweight='bold')
    ax_top.axis('off')

    # panel label
    ax_top.text(-0.12, 1.05, panel_labels[col], transform=ax_top.transAxes,
                fontsize=12, fontweight='bold', va='top')

    # ── Row 2: signed adjacency matrix ────────────────────────────
    ax_bot = axes[1, col]
    n = n_nodes
    adj = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        adj[u, v] = d['sign']
        adj[v, u] = d['sign']

    # sort by degree for visual structure
    deg_order = np.argsort(-degrees)
    adj_sorted = adj[np.ix_(deg_order, deg_order)]

    im = ax_bot.imshow(adj_sorted, cmap=sign_cmap, vmin=-1, vmax=1,
                       interpolation='nearest', aspect='auto')
    ax_bot.set_xlabel('node index (sorted by degree)', fontsize=8)
    ax_bot.set_ylabel('node index', fontsize=8)
    ax_bot.tick_params(labelsize=7)

    # panel label
    ax_bot.text(-0.12, 1.05, panel_labels[col + 3], transform=ax_bot.transAxes,
                fontsize=12, fontweight='bold', va='top')

# Shared colorbar for edge sign (bottom row)
fig.subplots_adjust(right=0.92)
cbar_ax = fig.add_axes([0.935, 0.15, 0.015, 0.3])
cbar = fig.colorbar(im, cax=cbar_ax, ticks=[-1, 0, 1])
cbar.ax.set_yticklabels(['−1\n(neg)', '0', '+1\n(pos)'], fontsize=7)
cbar.set_label('edge sign', fontsize=8, labelpad=2)

# Legend for network layouts: green = positive, red = negative
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color=GREEN_POS, lw=1.5, label='positive edge (+1)'),
    Line2D([0], [0], color=RED_NEG, lw=1.5, label='negative edge (−1)'),
]
axes[0, 2].legend(handles=legend_elements, loc='upper right',
                  fontsize=7, bbox_to_anchor=(1.0, 1.02))

plt.tight_layout(rect=[0, 0, 0.92, 1])

# Save
out_base = os.path.join(OUT_DIR, "si_figS2_real_networks")
fig.savefig(f"{out_base}.pdf", bbox_inches='tight')
fig.savefig(f"{out_base}.png", dpi=300, bbox_inches='tight')
print(f"Saved: {out_base}.pdf / .png")
