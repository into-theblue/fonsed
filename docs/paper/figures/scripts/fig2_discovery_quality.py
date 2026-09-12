"""Fig.2 — Discovery quality on the full 4,104-configuration space (TS-SPIND Fig.-3 style).

Replaces the previous single bar chart with a two-panel composite:
  (a) violin distribution of family-level WSC per model over all 4,104 configs
      (median dots; pass line; HK/RA honest weak cells in red);
  (b) recovery showcase: certified identity -> recovered equation + median WSC
      badge per model (two honest weak cells flagged in red).

Evidence: results/fonsed/rescored_all.csv (family-level rescoring).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import figstyle as fs

IN, SG, AC, RD, GR = fs.IN, fs.SG, fs.AC, fs.RD, fs.GR

r = pd.read_csv(fs.RESULTS / "fonsed" / "rescored_all.csv")
order = ["altafini", "friedkin_johnsen", "bc_repulsion", "degroot_friedkin",
         "continuous_deffuant", "hk", "relative_agreement"]
labels = ["Altafini", "F–J", "bc-rep.", "DeGroot", "Deffuant", "HK", "rel.agr."]
weak   = {5: True, 6: True}                      # HK, RA
med = r.groupby("model")["wsc_family"].median().reindex(order).values

# --- certified / recovered equation pairs (verified, Sec. 3.1 main text)
pairs = [
    (r"$\mathrm{d}x = L_s$",
     r"$\mathrm{d}x = +1.0000\,L_s$",                      0),
    (r"$\mathrm{d}x = 0.70\,L_s + 0.30\,(x_0-x)$",
     r"$\mathrm{d}x = +0.7000\,L_s - 0.3000\,x + 0.3000\,x_0$",  1),
    (r"$\mathrm{d}x = 0.50\,L_{\mathrm{rep}}$",
     r"$\mathrm{d}x = +0.5000\,L_{\mathrm{rep},0.300}$",    2),
    (r"$\mathrm{d}x = L_s\,(1-|2x-1|)$",
     r"$\mathrm{d}x = +1.0000\,L_s\,(1-|2x-1|)$",           3),
    (r"$\mathrm{d}x = L_{\varepsilon s}$",
     r"$\mathrm{d}x = +1.0000\,L_{\varepsilon s,\,0.100}$",  5),
    (r"$\mathrm{d}x = 0.5\,L_{w,\mathrm{deff}} - L_{w,\mathrm{deff,neg}}$",
     r"$0.5\,L_{w,\mathrm{deff}} - L_{w,\mathrm{deff,neg}}$  (family)",  4),
    (r"$\mathrm{d}x = 0.5\,L_{w,\mathrm{ra}}$",
     r"$0.5\,L_{w,\mathrm{ra}}$  + small spurious terms",  6),
]

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2),
                         gridspec_kw={"width_ratios": [1.02, 1.50], "wspace": 0.62})

# ------------------------- (a) violin distribution of family WSC
ax = axes[0]
dset = [r[r["model"] == m]["wsc_family"].astype(float).values for m in order]
vp = ax.violinplot(dset, positions=np.arange(len(order)), widths=0.78,
                   showmeans=False, showmedians=False, showextrema=True)
for i, b in enumerate(vp["bodies"]):
    b.set_facecolor(RD if weak.get(i) else IN)
    b.set_edgecolor("#333333"); b.set_alpha(0.55); b.set_linewidth(0.6)
for part in ("cbars", "cmins", "cmaxes"):
    vp[part].set_color("#555555"); vp[part].set_linewidth(0.6)
for xi, mv in enumerate(med):
    col = RD if weak.get(xi) else "#FFFFFF"
    ax.plot(xi, mv, "o", ms=4.5, mec="#111111", mew=0.5, mfc=col, zorder=5)
ax.axhline(0.5, color=RD, lw=0.8, ls="--", zorder=1)
ax.text(len(order) - 0.35, 0.505, "pass", color=RD, fontsize=6, ha="right")
ax.set_xticks(np.arange(len(order)))
ax.set_xticklabels(labels, fontsize=6.0, rotation=45, ha="right")
ax.set_ylabel("family WSC", fontsize=7)
ax.set_ylim(0, 1.08)
for xi, mv in enumerate(med):
    ax.text(xi, 1.035, f"{mv:.3f}", ha="center", va="bottom", fontsize=5.8,
            color=(RD if weak.get(xi) else "#222222"))
ax.set_title("(a) distribution over 4,104 configs", fontsize=7, loc="left")

# ------------------------- (b) recovery showcase cards
ax = axes[1]
ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.text(1.0, 96.0, "(b) certified identity behind each recovering config", fontsize=7, ha="left")
cxs = 2.5
cw = 97.0
nrow = len(pairs)
start, stop = 93.0, 5.0
yh = (start - stop) / nrow - 0.6
for i, (cert, rec, midx) in enumerate(pairs):
    ytop = start - i * ((start - stop) / nrow)
    weak_i = weak.get(midx, False)
    fc = "#F6ECEC" if weak_i else "#EFF4FB"
    ec = RD if weak_i else IN
    ax.add_patch(FancyBboxPatch((cxs, ytop - yh), cw, yh, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=0.7, alpha=0.92))
    if weak_i:
        ax.text(cxs + 16.0, ytop - 0.9, "(honest weak cell)", fontsize=5.2,
                ha="left", va="top", color=RD, style="italic")
    # model tag (top-left), badge (top-right)
    ax.text(cxs + 1.2, ytop - 0.9, labels[midx], fontsize=6.6, fontweight="bold",
            color=(RD if weak_i else "#222222"), va="top")
    ax.text(cxs + cw - 1.0, ytop - 0.9, f"median WSC {med[midx]:.3f}",
            fontsize=5.6, ha="right", va="top",
            color=(RD if weak_i else "#333333"))
    # certified (grey) / recovered (colored) stacked lines, well separated
    ax.text(cxs + 1.2, ytop - 3.7, cert, fontsize=5.6, ha="left", va="top",
            color="#777777")
    ax.text(cxs + 1.2, ytop - 6.2, r"$\rightarrow$", fontsize=6.4, ha="left",
            va="top", color="#999999")
    ax.text(cxs + 6.0, ytop - 6.2, rec, fontsize=5.9, ha="left", va="top",
            color=(RD if weak_i else IN))

fig.subplots_adjust(left=0.065, right=0.97, top=0.92, bottom=0.17)
fs.save_pub_py(fig, "fig2_discovery_quality")