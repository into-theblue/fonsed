"""Fig.5 — Noise robustness (derivative-noise scenario).

Core conclusion: structure decays with sigma in a model-dependent order tracking
operator continuity: FJ and bc-repulsion robust to sigma=4, Altafini to 0.5,
threshold models (HK/Deffuant) fragile from 0.5; derivative fidelity decays for all.
Evidence: results/validation/noise_robustness_v3.csv (dx scenario).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import figstyle as fs

n = pd.read_csv(fs.RESULTS / "validation" / "noise_robustness_v3.csv")
n = n[n.noise_target == "dx"]
ORDER = ["altafini", "friedkin_johnsen", "bc_repulsion", "degroot_friedkin",
         "hk", "continuous_deffuant", "relative_agreement"]
STYLE = {"altafini": ("Altafini", fs.IN, "-o", True),
         "friedkin_johnsen": ("FJ", "#7A68A6", "-s", True),
         "bc_repulsion": ("bc-rep.", "#CC6677", "-^", True),
         "degroot_friedkin": ("DeGroot", fs.SG, "-d", False),
         "hk": ("HK", "#88CCAA", "-v", False),
         "continuous_deffuant": ("Deffuant", fs.RD, "-P", False),
         "relative_agreement": ("RA", "#888888", "-X", False)}
sig = sorted(n.sigma_rel.unique())

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)
for model, (lab, col, mk, robust) in STYLE.items():
    sub = n[n.model == model].groupby("sigma_rel").mean(numeric_only=True).reindex(sig)
    axes[0].plot(sig, sub.struct_jaccard, mk, color=col, ms=4, lw=1.3,
                 label=lab, alpha=0.9)
    axes[1].plot(sig, sub.r2_full, mk, color=col, ms=4, lw=1.3, label=lab)
axes[0].set_xscale("log"); axes[1].set_xscale("log")
axes[0].set_xticks(sig); axes[1].set_xticks(sig)
axes[0].set_xticklabels([f"{s:.2f}".rstrip("0").rstrip(".") if s < 1 else f"{s:.0f}" for s in sig], fontsize=6.2)
axes[1].set_xticklabels([f"{s:.2f}".rstrip("0").rstrip(".") if s < 1 else f"{s:.0f}" for s in sig], fontsize=6.2)
axes[0].set_xlabel("derivative noise $\\sigma$ (rel. to std(dx))", fontsize=7)
axes[1].set_xlabel("derivative noise $\\sigma$ (rel. to std(dx))", fontsize=7)
axes[0].set_ylabel("structural consistency", fontsize=7)
axes[1].set_ylabel("R$^2$ (fidelity)", fontsize=7)
axes[0].axhline(0.5, color=fs.RD, lw=0.7, ls="--")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=6.4,
           bbox_to_anchor=(0.5, -0.02), frameon=False)
plt.tight_layout()
fs.save_pub_py(fig, "fig5_noise")