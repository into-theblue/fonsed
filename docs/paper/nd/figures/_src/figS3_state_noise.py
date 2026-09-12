"""
Fig S3 — State-observation noise robustness: R² and structural consistency per model
at σ = 0.001 relative to RMS(x), with Savitzky-Golay smoothing.

Left:  R² (fidelity)
Right: structural consistency (SC, Jaccard)

Models are ordered by family:
  signed-Laplacian (smooth): Altafini, F--J, DeGroot-censored, bc-repulsion
  bounded-confidence (hard threshold): HK, Cont. Deffuant, Rel. agreement
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── MANDATORY: editable SVG / PDF text ──────────────────────────────────
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
# ── Style ───────────────────────────────────────────────────────────────
plt.rcParams['font.size'] = 10
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['legend.frameon'] = False

BASE_DIR = r"C:\Users\HONOR\Desktop\Opinion Polarization"
OUT_DIR  = os.path.join(BASE_DIR, r"docs\paper\nd\figures")

# ── Color palette (NMI pastel-inspired) ────────────────────────────────
# Signed-Laplacian / smooth family = cool blues
# Bounded-confidence / hard-threshold family = warm reds
C_SMOOTH = '#3775BA'   # blue for smooth operators
C_HARD   = '#E53935'   # red for hard-threshold operators

# Model display names and family assignment
MODEL_INFO = [
    # (key_in_csv,  display_name,         family)
    ('altafini',              'Altafini',           'smooth'),
    ('friedkin_johnsen',      'Friedkin--Johnsen',  'smooth'),
    ('degroot_friedkin',      'DeGroot (cens.)',    'smooth'),
    ('bc_repulsion',          'bc-repulsion',       'hard'),
    ('hk',                    'Hegselmann--Krause', 'hard'),
    ('continuous_deffuant',   'Cont. Deffuant',     'hard'),
    ('relative_agreement',    'Rel. agreement',     'hard'),
]

# ── Load data ───────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(
    BASE_DIR, "results", "validation", "noise_robustness_state_v3.csv"))

# Aggregate: mean per model (over 3 configs × 2 repeats = 6 rows per model)
stats = {}
for key, name, family in MODEL_INFO:
    sub = df[df['model'] == key]
    stats[key] = {
        'name': name,
        'family': family,
        'r2_mean': sub['r2_full'].mean(),
        'r2_std':  sub['r2_full'].std(),
        'sc_mean': sub['struct_jaccard'].mean(),
        'sc_std':  sub['struct_jaccard'].std(),
        'n': len(sub),
    }

# ── Figure ──────────────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9, 4.0))

n_models = len(MODEL_INFO)
x = np.arange(n_models)
bar_w = 0.65

colors = [C_SMOOTH if info[2] == 'smooth' else C_HARD for info in MODEL_INFO]
names = [info[1] for info in MODEL_INFO]

# ── Panel a: R² ─────────────────────────────────────────────────────────
r2_vals = [stats[k]['r2_mean'] for k, _, _ in MODEL_INFO]
r2_errs = [stats[k]['r2_std']  for k, _, _ in MODEL_INFO]

bars_a = ax_a.bar(x, r2_vals, bar_w, color=colors,
                  yerr=r2_errs, capsize=3, error_kw={'lw': 0.8, 'capthick': 0.8},
                  edgecolor='white', linewidth=0.5)

ax_a.set_ylabel('$R^2$ (fidelity)', fontsize=10)
ax_a.set_ylim(0, 1.15)
ax_a.set_xticks(x)
ax_a.set_xticklabels(names, rotation=30, ha='right', fontsize=8.5)
ax_a.axhline(1.0, color='gray', lw=0.5, ls=':', alpha=0.5)

# value labels — placed above the error bar (bar top + err + small offset)
for i, (v, e) in enumerate(zip(r2_vals, r2_errs)):
    y_pos = v + e + 0.025
    ax_a.text(i, y_pos, f'{v:.2f}', ha='center', va='bottom',
              fontsize=7.5, color='#333333')

ax_a.text(-0.12, 1.08, 'a', transform=ax_a.transAxes,
          fontsize=13, fontweight='bold', va='top')

# ── Panel b: structural consistency ─────────────────────────────────────
sc_vals = [stats[k]['sc_mean'] for k, _, _ in MODEL_INFO]
sc_errs = [stats[k]['sc_std']  for k, _, _ in MODEL_INFO]

bars_b = ax_b.bar(x, sc_vals, bar_w, color=colors,
                  yerr=sc_errs, capsize=3, error_kw={'lw': 0.8, 'capthick': 0.8},
                  edgecolor='white', linewidth=0.5)

ax_b.set_ylabel('Structural consistency (SC)', fontsize=10)
ax_b.set_ylim(0, 1.15)
ax_b.set_xticks(x)
ax_b.set_xticklabels(names, rotation=30, ha='right', fontsize=8.5)
ax_b.axhline(1.0, color='gray', lw=0.5, ls=':', alpha=0.5)

# value labels — placed above the error bar (bar top + err + small offset)
for i, (v, e) in enumerate(zip(sc_vals, sc_errs)):
    y_pos = max(v + e + 0.025, 0.08)  # keep short bars readable
    ax_b.text(i, y_pos, f'{v:.2f}', ha='center', va='bottom',
              fontsize=7.5, color='#333333')

ax_b.text(-0.12, 1.08, 'b', transform=ax_b.transAxes,
          fontsize=13, fontweight='bold', va='top')

# ── Shared legend: family groups ────────────────────────────────────────
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=C_SMOOTH, label=r'signed-Laplacian (smooth, no $\epsilon$)'),
    Patch(facecolor=C_HARD,   label=r'bounded-confidence (hard threshold, $\epsilon$-dep.)'),
]
fig.legend(handles=legend_elements, loc='lower center',
           ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.02),
           frameon=False)

# ── Title annotation ────────────────────────────────────────────────────
fig.text(0.5, 1.02,
         'State-observation noise (σ = 0.001 × RMS(x), Savitzky–Golay smoothed)',
         ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout(rect=[0, 0.06, 1, 0.98])

# Save
out_base = os.path.join(OUT_DIR, "si_figS3_state_noise")
fig.savefig(f"{out_base}.pdf", bbox_inches='tight')
fig.savefig(f"{out_base}.png", dpi=300, bbox_inches='tight')
print(f"Saved: {out_base}.pdf / .png")
