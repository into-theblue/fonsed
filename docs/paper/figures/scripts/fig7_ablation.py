"""Fig.7 — Ablation as paired-difference forest plots (replaces 3-panel bars).

For each removed component (A2, A3, A4, A5, A7, A8) the delta vs the full
pipeline (A6) is computed per configuration over 253 configs; mean and 95% CI
(mean +/- 1.96 SEM of paired differences) are drawn as dot-and-whisker rows.
Panels: structural consistency SC, smape_active, forward-finite fraction.
Significance stars from the direction-aware paired Wilcoxon test file.

Message: A4 (no-NN) drives SC, A8 (no-decomposition) drives smape_active,
A5 (no-forward) kills forward finiteness; A2/A3/A7 are null guards.
Evidence: results/ablation/ablation_v2_all.csv, ablation_wilcoxon.csv.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import figstyle as fs

IN, SG, AC, RD, GR = fs.IN, fs.SG, fs.AC, fs.RD, fs.GR

a = pd.read_csv(fs.RESULTS / "ablation" / "ablation_v2_all.csv")
w = pd.read_csv(fs.RESULTS / "ablation" / "ablation_wilcoxon.csv")

COMP = ["A2_no_l1_norm", "A3_no_stability", "A4_no_nn", "A5_no_forward",
        "A7_skip_const", "A8_no_decompose"]
CLAB = ["A2 no-L1", "A3 no-stab.", "A4 no-NN", "A5 no-fwd",
        "A7 skip-c", "A8 no-decomp"]

a["fwd_finite"] = a["forward_nrmse"].apply(lambda v: np.isfinite(v) if pd.notna(v) else False)

def metric_col(m):
    return {"sc": "structural_consistency", "smape": "smape_active",
            "ff": "fwd_finite"}[m]

# per-config paired delta vs A6
piv = a[a["stage"].isin(COMP + ["A6_full"])].pivot_table(
    index="config_id", columns="stage",
    values=["structural_consistency", "smape_active", "fwd_finite"],
    aggfunc="first")
cfg = piv.index

def deltas(m):
    mc = metric_col(m)
    out = {}
    for c in COMP:
        out[c] = piv.loc[cfg, (mc, c)].astype(float) - piv.loc[cfg, (mc, "A6_full")].astype(float)
    return out

# significance lookup: (off_stage, metric) -> p
sig = {}
for _, row in w[w["group"] == "all"].iterrows():
    sig[(row["off_stage"], row["metric"])] = row["wilcoxon_p"]

def stars(c, metric):
    p = sig.get((c, metric))
    if p is None or pd.isna(p):
        return ""
    return "*" if p < 0.05 else ""

def forest(ax, ms, xlab, scale=1.0, bigbad=None):
    d = deltas(ms)
    means = np.array([d[c].mean() for c in COMP]) * scale
    sems  = np.array([d[c].std(ddof=1) / np.sqrt(len(d[c])) for c in COMP]) * scale
    ypos  = np.arange(len(COMP))[::-1]
    err = [1.96 * s for s in sems]
    cols  = [RD if c == bigbad else IN for c in COMP]
    for ci, m, s, yi, col in zip(COMP, means, sems, ypos, cols):
        ax.errorbar([m], [yi], xerr=[1.96 * s], fmt="o", ms=5, lw=1.0,
                    capsize=3.2, color=col, ecolor="#555555", elinewidth=0.9,
                    zorder=3)
    ax.axvline(0, color="#444444", lw=1.0, zorder=2)
    for m, ci, ei in zip(means, COMP, err):
        st = stars(ci, metric_col(ms))
        if st:
            yi = len(COMP) - 1 - COMP.index(ci)
            ax.text(m + ei + 0.35, yi, st, fontsize=6.6,
                    va="center", ha="left", color="#333333")
    ax.set_yticks(ypos)
    ax.set_yticklabels(CLAB, fontsize=6.6)
    ax.set_xlabel(xlab, fontsize=6.8)

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.35))

forest(axes[0], "sc",    r"$\Delta$ SC vs full (A6) [×0.01]",   scale=100, bigbad="A4_no_nn")
axes[0].set_title("(a) structural consistency", fontsize=6.8, loc="left")
axes[0].set_xlim(-32, 40)

forest(axes[1], "smape", r"$\Delta$ smape$_{\mathrm{act}}$ [×0.01]", scale=100, bigbad="A8_no_decompose")
axes[1].set_title("(b) active-window error (up = worse)", fontsize=6.8, loc="left")
axes[1].set_xlim(-45, 560)

forest(axes[2], "ff",    r"$\Delta$ fwd.-finite [pp]", scale=100, bigbad="A5_no_forward")
axes[2].set_title("(c) forward finiteness", fontsize=6.8, loc="left")
axes[2].set_xlim(-112, 20)

# annotate the dominant effect magnitudes
da = deltas("smape")["A8_no_decompose"]
axes[1].annotate(f"{da.mean():+.2f}", xy=(da.mean()*100, 0.0), va="center",
                 ha="left", fontsize=6.0, color=RD)
df = deltas("ff")["A5_no_forward"]
axes[2].annotate(f"{df.mean()*100:.0f} pp", xy=(df.mean()*100 + 2, 1.0), va="center",
                 ha="left", fontsize=6.0, color=RD)

fig.subplots_adjust(left=0.105, right=0.99, top=0.86, bottom=0.16, wspace=0.42)
fs.save_pub_py(fig, "fig7_ablation")