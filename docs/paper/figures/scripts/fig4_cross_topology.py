"""Fig.4 — Cross-topology generalization heatmap (7 models x 6 train->test).

Core conclusion: 7/7 models transfer; WS-trained cells are near-perfect; the two
weak cells are FJ (ER-trained) and RA (BA-trained), single-config noise.
Evidence: results/cross_topology_v3.csv.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as fs

ct = pd.read_csv(fs.RESULTS / "cross_topology_v3.csv")
order = ["altafini", "friedkin_johnsen", "bc_repulsion", "degroot_friedkin",
         "continuous_deffuant", "hk", "relative_agreement"]
ct["model"] = pd.Categorical(ct.model, categories=order, ordered=True)
pairs = [f"{tr}->{te}" for tr in ("WS", "BA", "ER") for te in ("WS", "BA", "ER")
         if tr != te]
piv = ct.pivot_table(index="model", columns="train_topo", values="r2",
                     aggfunc="mean")[["WS", "BA", "ER"]]

# Build 7 x 6 matrix: for each model, entries of (train,test) r2 with train col
mat = np.empty((len(order), 6))
col_label = []
k = 0
for tr in ("WS", "BA", "ER"):
    for te in ("WS", "BA", "ER"):
        if tr == te:
            continue
        mat[:, k] = piv[tr].reindex(order).values  # mean over the 3 test triplicates? careful
        col_label.append(f"{tr} $\\rightarrow$ {te}")
        k += 1

# Actually store per-cell: train->test specific values (each model has exactly one row per pair)
pt = ct.pivot(index="model", columns=["train_topo", "test_topo"], values="r2")
mat2 = np.empty((len(order), 6))
for j, (tr, te) in enumerate([(a, b) for a in ("WS", "BA", "ER") for b in ("WS", "BA", "ER") if a != b]):
    mat2[:, j] = [pt.loc[m][(tr, te)] for m in order]

cmap = LinearSegmentedColormap.from_list("gcast", ["#C44E52", "#FFF7E8", "#55A868"])
fig, ax = plt.subplots(figsize=(4.6, 2.9))
im = ax.imshow(mat2.T, cmap=cmap, vmin=0.90, vmax=1.0, aspect="auto")
ax.set_yticks(range(6)); ax.set_yticklabels([f"{a}$\\to${b}" for a, b in
    [("WS", "BA"), ("WS", "ER"), ("BA", "WS"), ("BA", "ER"), ("ER", "WS"), ("ER", "BA")]])
ax.set_xticks(range(len(order)))
short = ["Altafini", "FJ", "bc-rep.", "DeGroot", "Deff.", "HK", "RA"]
ax.set_xticklabels(short, fontsize=7, rotation=20, ha="right")
for j in range(6):
    for i in range(len(order)):
        v = mat2[i, j]
        ax.text(i, j, f"{v:.3f}", ha="center", va="center", fontsize=5.2,
                color="#111111")
ax.set_title("test R$^2$ by (train $\\to$ test) topology", fontsize=8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("R$^2$", fontsize=7)
plt.tight_layout()
fs.save_pub_py(fig, "fig4_cross_topology")