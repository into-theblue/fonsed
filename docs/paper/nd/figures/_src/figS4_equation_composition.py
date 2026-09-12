"""
Fig S4 — Operator-family composition of recovered equations on real networks
(honest-superposition models: DeGroot-censored, HK, Cont. Deffuant, Rel. agreement).

Layout: 2 rows x 2 cols, one panel per model.  Each panel shows 3 stacked bars
(three real networks).  Each bar normalises to 1.0; annotations give R² and
term count.
"""

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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

BASE_DIR = r"C:\Users\HONOR\Desktop\Opinion Polarization"
OUT_DIR  = os.path.join(BASE_DIR, r"docs\paper\nd\figures")

# ── Palette: one colour per operator family ────────────────────────────
FAMILY_COLORS = {
    'L_bc':         '#3775BA',   # blue    — hard-threshold BC
    'L_eps':        '#2E9E44',   # green   — epsilon-neighbourhood (HK)
    'L_w_rep':      '#E53935',   # red     — triangular kernel / repulsion
    'L_Ls':         '#9A4D8E',   # violet  — Laplacian signed/unsigned
    'self_nonlin':  '#FFB74D',   # orange  — self / nonlinear transforms
}

FAMILY_LABELS = {
    'L_bc':         r'$L_{\mathrm{bc}}$ (hard-threshold BC)',
    'L_eps':        r'$L_{\varepsilon(s)}$ (hard-threshold HK)',
    'L_w_rep':      r'$L_w$ / $L_{\mathrm{rep}}$ (triangular kernel)',
    'L_Ls':         r'$L$, $L_s$ (Laplacian)',
    'self_nonlin':  r'self-dyn. / nonlinear',
}

family_order = ['L_bc', 'L_eps', 'L_w_rep', 'L_Ls', 'self_nonlin']

MODELS = [
    ('degroot_friedkin',    'DeGroot (censored)'),
    ('hk',                  'Hegselmann–Krause'),
    ('continuous_deffuant', 'Continuous Deffuant'),
    ('relative_agreement',  'Relative agreement'),
]

NETWORKS = [
    ('bitcoinalpha', 'Bitcoin Alpha'),
    ('bitcoinotc',   'Bitcoin OTC'),
    ('wikirfa',      'Wikipedia RfA'),
]


# ── Parse equation string into family-coefficient mapping ──────────────

def parse_equation(eq_str):
    eq = eq_str.strip()
    if not eq.startswith('+') and not eq.startswith('-'):
        eq = '+' + eq
    eq = eq.replace('-', '+-')
    terms = [t.strip() for t in eq.split('+') if t.strip()]

    family_abs = {f: 0.0 for f in FAMILY_COLORS}

    for term in terms:
        if '*' not in term:
            continue
        parts = term.split('*', 1)
        try:
            coeff = float(parts[0])
        except ValueError:
            continue
        op = parts[1].strip()
        abs_c = abs(coeff)

        if any(k in op for k in ['L_bc']):
            family_abs['L_bc'] += abs_c
        elif any(k in op for k in ['L_eps', 'L_epss']):
            family_abs['L_eps'] += abs_c
        elif any(k in op for k in ['L_w', 'L_repel', 'repel',
                                     'deff_neg', 'ra_neg']):
            family_abs['L_w_rep'] += abs_c
        elif op in ('L', 'L_s') or op.startswith('L_s') or \
             (op.startswith('L') and len(op) <= 3):
            family_abs['L_Ls'] += abs_c
        elif 'x' in op or 'tanh' in op or 'sig(' in op or \
             '1-' in op or op == '1':
            family_abs['self_nonlin'] += abs_c
        else:
            if any(c in op for c in ['x', 'tanh', 'sig', 'exp', 'abs']):
                family_abs['self_nonlin'] += abs_c
            else:
                family_abs['L_Ls'] += abs_c

    return family_abs


# ── Load data ───────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(
    BASE_DIR, "results", "validation", "real_network_partB_v3.csv"))

# Build composition lookup
comp = {}
for model_key, model_name in MODELS:
    for net_key, net_name in NETWORKS:
        row = df[(df['model'] == model_key) &
                 (df['real_network'] == net_key)]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        fam = parse_equation(row['equation'])
        total = sum(fam.values())
        if total == 0:
            continue
        comp[(model_key, net_key)] = {
            'r2': row['r2'],
            'n_terms': int(row['n_terms']),
            **{f: v / total for f, v in fam.items()},
        }


# ── Figure: 2x2 panels, one model per panel ────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))
axes = axes.flatten()

panel_labels = ['a', 'b', 'c', 'd']

for pidx, (m_key, m_name) in enumerate(MODELS):
    ax = axes[pidx]
    bar_w = 0.6
    x_pos = np.arange(len(NETWORKS))

    bottoms = np.zeros(len(NETWORKS))
    for fam in family_order:
        vals = np.array([comp.get((m_key, nk), {}).get(fam, 0.0)
                         for nk, _ in NETWORKS])
        if vals.sum() < 1e-9:
            continue
        ax.bar(x_pos, vals, bar_w, bottom=bottoms,
               color=FAMILY_COLORS[fam],
               edgecolor='white', linewidth=0.5,
               label=FAMILY_LABELS[fam])
        bottoms += vals

    # Annotations: R² and n_terms on top of each bar
    for i, (nk, nn) in enumerate(NETWORKS):
        d = comp.get((m_key, nk))
        if d is None:
            continue
        ax.text(i, 1.02,
                f"$R^2$={d['r2']:.3f}\nn={d['n_terms']}",
                ha='center', va='bottom', fontsize=7.5,
                color='#333333')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([nn for _, nn in NETWORKS],
                       fontsize=8.5, rotation=15, ha='right')
    ax.set_ylim(0, 1.22)
    ax.set_ylabel('operator-family share', fontsize=8.5)
    ax.set_title(m_name, fontsize=10, fontweight='bold')
    ax.yaxis.grid(True, ls='--', alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)

    # Panel label
    ax.text(-0.12, 1.05, panel_labels[pidx],
            transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top')

# ── Shared legend ───────────────────────────────────────────────────────
legend_handles = [Patch(facecolor=FAMILY_COLORS[f], label=FAMILY_LABELS[f])
                  for f in family_order]
fig.legend(handles=legend_handles,
           loc='lower center',
           ncol=3, fontsize=8.5,
           bbox_to_anchor=(0.5, -0.01),
           title='operator family', title_fontsize=9,
           frameon=False)

fig.suptitle('Operator-family composition of recovered equations '
             'on real networks\n(honest-superposition models)',
             fontsize=12, fontweight='bold', y=0.99)

plt.tight_layout(rect=[0, 0.06, 1, 0.95])

# Save
out_base = os.path.join(OUT_DIR, "si_figS4_equation_composition")
fig.savefig(f"{out_base}.pdf", bbox_inches='tight')
fig.savefig(f"{out_base}.png", dpi=300, bbox_inches='tight')
print(f"Saved: {out_base}.pdf / .png")
