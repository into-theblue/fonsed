"""Shared Nature-style styling for FONSED SI figures (Python backend, skill api.md)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

PALETTE = {
    "blue_main":      "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1":   "#F6CFCB", "red_2":   "#E9A6A1", "red_strong": "#B64342",
    "neutral_light": "#CFCECE", "neutral_mid": "#767676", "neutral_dark": "#4D4D4D",
    "neutral_black": "#272727",
    "teal": "#42949E", "violet": "#9A4D8E",
}
DEFAULT_COLORS = [PALETTE["blue_main"], PALETTE["green_3"], PALETTE["red_strong"],
                  PALETTE["teal"], PALETTE["violet"], PALETTE["neutral_light"]]

MODEL_PALETTE = {
    "Altafini":            PALETTE["blue_main"],
    "DeGroot (cens.)":     PALETTE["blue_secondary"],
    "F--J":                PALETTE["teal"],
    "HK":                  PALETTE["violet"],
    "Cont.\ Deff":         PALETTE["green_3"],
    "Rel.\ agr.":          "#E28E2C",
    "bc-repulsion":        PALETTE["red_strong"],
}
# map model-key as used in CSVs -> display label
MODEL_LABEL = {
    "altafini": "Altafini",
    "degroot_friedkin": "DeGroot (cens.)",
    "friedkin_johnsen": "F--J",
    "hk": "HK",
    "continuous_deffuant": "Cont. Deff",
    "relative_agreement": "Rel. agr.",
    "bc_repulsion": "bc-repulsion",
}

def apply_publication_style(font_size=8, axes_linewidth=1.0):
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.size'] = font_size
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.linewidth'] = axes_linewidth
    plt.rcParams['legend.frameon'] = False
    plt.rcParams['figure.dpi'] = 110

def add_panel_label(ax, label, x=-0.05, y=1.02, fontsize=9):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight='bold', ha='left', va='bottom')

def finalize(fig, out, formats=("png", "pdf"), dpi=300, pad=1.5, close=True):
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.tight_layout(pad=pad)
    saved = []
    for fmt in formats:
        p = f"{out}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches='tight')
        saved.append(p)
    if close:
        plt.close(fig)
    return saved