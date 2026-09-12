"""Shared publication style for FONSED paper figures (Python/matplotlib).

Backend contract per nature-figure skill: Python only, white background,
restrained palette, editable text (TrueType in PDF), 600 dpi raster export.
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[4]          # repo root  (docs/paper/figures/scripts -> 4 up from scripts = root)
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parents[2] / "figures"   # docs/paper/figures

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "pdf.fonttype": 42,           # editable TrueType text in PDF
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "0.88",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 600,
})

# restrained palette: neutral + signal + accent (per stance)
IN = "#4C72B0"    # neutral blue
SG = "#DD8452"    # signal orange
AC = "#55A868"    # green (gains)
RD = "#C44E52"    # red (drops / weak cells)
GR = "#CCCCCC"    # grey


def save_pub_py(fig, name):
    """Export PDF (for LaTeX) + PNG (preview) at 600 dpi."""
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT / name}.pdf/.png")


def ccv(df, y):
    """Return a column that may be list"""
    return df[y]