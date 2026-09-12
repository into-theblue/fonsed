"""Figure S1 — synthetic signed opinion networks (WS/BA/ER). SI 1.3."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import networkx as nx
import numpy as np

apply_publication_style(font_size=8)

N = 100
k = 6
f_neg = 0.2
SEED = 0

def build_network(topo):
    if topo == "WS":
        G = nx.watts_strogatz_graph(N, k if k % 2 == 0 else k + 1, 0.5, seed=SEED)
    elif topo == "BA":
        m = int(round(k / 2))
        G = nx.barabasi_albert_graph(N, m, seed=SEED)
    else:  # ER
        G = nx.erdos_renyi_graph(N, k / (N - 1), seed=SEED)
    # deterministic sign assignment: fraction f_neg flipped to -1
    rng = np.random.RandomState(SEED + 7)
    edges = list(G.edges())
    n_neg = int(round(f_neg * len(edges)))
    neg_idx = rng.choice(len(edges), n_neg, replace=False)
    sign = {e: -1 if i in set(neg_idx.astype(int)) else +1 for i, e in enumerate(edges)}
    return G, sign

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
topos = ["WS", "BA", "ER"]
titles = ["Watts–Strogatz ( $r{=}0.5$ )", "Barabási–Albert ( $m{=}3$ )", "Erdős–Rényi ( $p{=}k/(N{-}1)$ )"]
to_RGBA = lambda c: np.array([int(c[i:i+2], 16) / 255 for i in (1, 3, 5)])
pos_e = to_RGBA(PALETTE["green_3"]); pos_e = (*pos_e, 0.9)
neg_e = to_RGBA(PALETTE["red_strong"]); neg_e = (*neg_e, 0.95)

for j, topo in enumerate(topos):
    G, sign = build_network(topo)
    pos = nx.spring_layout(G, seed=SEED, k=0.6 / np.sqrt(N), iterations=80)
    ax = axes[0, j]
    for e, s in sign.items():
        ec = pos_e if s == +1 else neg_e
        ax.plot([pos[e[0]][0], pos[e[1]][0]], [pos[e[0]][1], pos[e[1]][1]],
                color=ec, lw=0.4, zorder=1)
    op = np.random.RandomState(SEED).rand(N)
    ax.scatter(*zip(*pos.values()), c=op, cmap='RdYlBu_r', s=14, vmin=0, vmax=1, zorder=3,
               edgecolors='none')
    ax.set_title(titles[j], fontsize=7.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    add_panel_label(ax, "abcd"[j])

    # signed adjacency heatmap
    A = np.zeros((N, N))
    for (u, v), s in sign.items():
        A[u, v] = A[v, u] = s
    ax2 = axes[1, j]
    im = ax2.imshow(A[:50, :50], cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto',
                    interpolation='nearest')
    ax2.set_title(f"$f_{{\\mathrm{{neg}}}}$={f_neg}, E={G.number_of_edges()}", fontsize=7)
    ax2.set_xlabel("node", fontsize=7)
    ax2.set_ylabel("node", fontsize=7)
    ax2.tick_params(labelsize=5)
    add_panel_label(ax2, "efg"[j], fontsize=8)

# edges legend
axes[0,1].plot([], [], color=pos_e, lw=2, label="positive edge")
axes[0,1].plot([], [], color=neg_e, lw=2, label="negative edge")
axes[0,1].legend(loc='upper right', fontsize=7, bbox_to_anchor=(1.0, 0.9))
cbar = fig.colorbar(im, ax=axes[1,:], fraction=0.025, aspect=40, pad=0.02)
cbar.set_ticks([-1, 0, 1]); cbar.set_ticklabels(["-1", "0", "+1"])
out = os.path.join(os.path.dirname(__file__), "..", "si_figS1_synthetic_networks")
finalize(fig, out, dpi=400)
print("saved", os.path.abspath(out))