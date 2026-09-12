"""Fig.3 — Baseline comparison over 1,771 shared rows (7 methods).

Core conclusion: FONSED leads on every fidelity and structure axis; network
baselines trail, polynomial baselines fail on network dynamics.
Evidence: results/baseline_comparison_v4.csv (FONSED rows at family-level).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import figstyle as fs

b = pd.read_csv(fs.RESULTS / "baseline_comparison_v4.csv")
methods = ["FONSED", "SINDy_net", "E-SINDy_net", "TP-SINDy_net",
           "SINDy_poly", "E-SINDy_poly", "TP-SINDy"]
m = b.groupby("method").agg(
    r2=("r2", "mean"), wsc=("weighted_structural_consistency", "mean"),
    sc=("structural_consistency", "mean")).reindex(methods)

metrics = [("r2", "R$^2$ (fidelity)", "#4C72B0"),
           ("wsc", "WSC (structure)", "#DD8452"),
           ("sc", "SC (term set)", "#55A868")]
xpos = np.arange(len(methods))

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=False)
for ax, (key, lab, col) in zip(axes, metrics):
    vals = m[key]
    ax.bar(xpos, vals, width=0.66, color=col, alpha=0.85,
           edgecolor="#333333", linewidth=0.4)
    ax.set_xticks(xpos)
    ax.set_xticklabels([s.replace("_", "-") if s != "FONSED" else "FONSED"
                        for s in methods], rotation=35, ha="right", fontsize=6.2)
    ax.set_ylabel(lab, fontsize=7)
    ax.set_ylim(0, 1.08)
    for xi, v in enumerate(vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6)
    # accent FONSED bar
    ax.get_children()[xpos.searchsorted(0)].set_edgecolor("k")
    ax.patches[0].set_facecolor("#333333")
    ax.patches[0].set_hatch("///"); ax.patches[0].set_alpha(1.0)
plt.tight_layout()
fs.save_pub_py(fig, "fig3_baselines")