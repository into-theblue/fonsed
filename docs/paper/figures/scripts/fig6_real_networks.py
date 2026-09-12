"""Fig.6 — Real signed network validation (Part A generalization, Part B direct).

Core conclusion: signed Laplacian + repulsion families generalize bidirectionally
(Part A 18/21 cells R2>=0.999, 17 exact; Part B clean recovery in 11/21 with the
linear families exact everywhere), with Deffuant the single honest weak family.
Evidence: results/validation/real_network_partA_v3.csv / partB_v3.csv.

Design: one colour carries status only (green = pass, red = weak cell); network
identity is read from bar position (left = Alpha, mid = OTC, right = RfA at each
model) and from the heatmap row axis. The bar legend is kept OUT of the axes, as
a standalone strip at the figure bottom (also keying the red weak cell).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as fs

IN, SG, AC, RD, GR = fs.IN, fs.SG, fs.AC, fs.RD, fs.GR

ORDER = ["altafini", "friedkin_johnsen", "bc_repulsion", "degroot_friedkin",
         "hk", "continuous_deffuant", "relative_agreement"]
short = {"altafini": "Altafini", "friedkin_johnsen": "FJ", "bc_repulsion": "bc-rep.",
         "degroot_friedkin": "DeGroot", "hk": "HK", "continuous_deffuant": "Deffuant",
         "relative_agreement": "RA"}
NETS = ["bitcoinalpha", "bitcoinotc", "wikirfa"]

pa = pd.read_csv(fs.RESULTS / "validation" / "real_network_partA_v3.csv")
pb = pd.read_csv(fs.RESULTS / "validation" / "real_network_partB_v3.csv")
pa["model"] = pd.Categorical(pa.model, categories=ORDER, ordered=True)
pb["model"] = pd.Categorical(pb.model, categories=ORDER, ordered=True)
pivA = pa.pivot(index="model", columns="real_network", values="r2").reindex(ORDER)[NETS]
pivB = pb.pivot(index="model", columns="real_network", values="r2").reindex(ORDER)[NETS]

cmap = LinearSegmentedColormap.from_list("ra", ["#C44E52", "#FFF7E8", "#55A868"])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.35})
axa, axb = axes

# ---- Part A: grouped bars; colour = status only (green pass / red weak)
x = np.arange(len(ORDER))
width = 0.29
for j, net in enumerate(NETS):
    vals = pivA[net].values
    cols = [fs.AC if v >= 0.999 else fs.RD for v in vals]
    axa.bar(x + (j-1)*width, vals, width=width, color=cols, alpha=0.9,
            edgecolor="#333333", linewidth=0.3)
axa.axhline(0.999, color="#888888", lw=0.8, ls="--")
axa.text(6.4, 0.9993, "R$^2$=0.999", fontsize=6, color="#555555", ha="right")
axa.set_xticks(x)
axa.set_xticklabels([short[m] for m in ORDER], fontsize=6.6, rotation=25, ha="right")
axa.set_ylim(0.55, 1.02)
axa.set_ylabel("test R$^2$ (no retrain)", fontsize=7)
axa.set_title("(a) Part A — synthetic $\\to$ real", fontsize=8)

# ---- Part B: heatmap
im = axb.imshow(pivB.values.T, cmap=cmap, vmin=0.85, vmax=1.0, aspect="auto")
axb.set_xticks(range(len(ORDER)))
axb.set_xticklabels([short[m] for m in ORDER], fontsize=6.6, rotation=25, ha="right")
axb.set_yticks(range(3))
axb.set_yticklabels(["Bitcoin Alpha", "Bitcoin OTC", "Wikipedia RfA"], fontsize=6.6)
for j in range(3):
    for i in range(len(ORDER)):
        v = pivB.values[i, j]
        axb.text(i, j, f"{v:.3f}", ha="center", va="center", fontsize=5.4)
axb.set_title("(b) Part B — direct discovery", fontsize=8)
cb = fig.colorbar(im, ax=axb, fraction=0.046, pad=0.02)
cb.set_label("R$^2$", fontsize=7)
axb.text(-0.9, -0.85, "3/3 exact: Altafini / FJ / bc-repulsion",
         fontsize=6, color="#333333", transform=axb.transData)

# ---- standalone legend strip (outside the axes) for the bar panel
handles = [plt.Rectangle((0, 0), 1, 1, fc=AC, ec="#333333", lw=0.4),
           plt.Rectangle((0, 0), 1, 1, fc=AC, ec="#333333", lw=0.4),
           plt.Rectangle((0, 0), 1, 1, fc=AC, ec="#333333", lw=0.4),
           plt.Rectangle((0, 0), 1, 1, fc=RD, ec="#333333", lw=0.4)]
fig.legend(handles,
           ["Bitcoin Alpha (left bar)", "Bitcoin OTC (mid bar)",
            "Wikipedia RfA (right bar)", "weak cell (Deffuant)"],
           loc="lower center", ncol=4, frameon=False, fontsize=6.6,
           handlelength=1.1, handletextpad=0.4, columnspacing=1.4)

fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.22)
fs.save_pub_py(fig, "fig6_real_networks")