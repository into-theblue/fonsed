"""Fig.1 — FONSED pipeline: advanced composite schematic (TS-SPIND Fig.-2 style).

Layout (canvas 100 x 50):
  [input panel] -> (i)..(vi) stage boxes, each embedding a schematic glyph of its
                   core idea (operator icons, NN + gradient relevance rho_k,
                   sparse path, bootstrap/BIC, active window + blocked folds,
                   forward rollout), -> [output panel]
  bottom ribbon: certified identity -> recovered equation example with badges.

All text stays strictly inside its panel box (auto-audited in _audit.py).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
import figstyle as fs

IN, SG, AC, RD, GR = fs.IN, fs.SG, fs.AC, fs.RD, fs.GR

fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

# ---------------------------------------------------------------- helpers
def box(x, y, w, h, fc, alpha=0.16, lw=0.8, ec="#444444"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.30",
                       fc=fc, ec=ec, lw=lw, alpha=alpha)
    ax.add_patch(p); return p

def arrow(x1, y1, x2, y2, color="#444444", ms=9, style="-|>", arc=None):
    kw = dict(arrowstyle=style, mutation_scale=ms, color=color, lw=1.1,
              shrinkA=0, shrinkB=0)
    if arc is not None:
        kw["connectionstyle"] = f"arc3,rad={arc}"
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), **kw))

def chip(x, y, w, h, text, fc, fs_=5.0, color="#111111", alpha=0.9):
    box(x, y, w, h, fc, alpha=alpha, lw=0.5)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs_,
            color=color)

# ---------------------------------------------------------------- layout
SX0, SW, SGAP = 10.6, 11.0, 1.7
XS = [SX0 + i * (SW + SGAP) for i in range(6)]        # left edges of stage boxes
YB, YH = 13.5, 32.0                                   # stage box ybase / height

# ---------------- input panel (signed graph + trajectory + chips)
IX0, IW = 0.6, 8.9
box(IX0, 9.5, IW, 43, fs.IN, alpha=0.10)
ax.text(IX0 + IW/2, 52.15, "INPUTS", fontsize=7.2, ha="center", va="top",
        fontweight="bold")
# signed graph: triangle of nodes with +/-
nodes = [(6.8, 46.8), (3.4, 38.2), (8.6, 38.2)]
for a, b, sg in [(0, 1, "+"), (1, 2, "-"), (0, 2, "+")]:
    ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]],
            color="#555555", lw=1.0, zorder=2)
    mx, my = (nodes[a][0]+nodes[b][0])/2, (nodes[a][1]+nodes[b][1])/2
    ax.text(mx, my, sg, fontsize=8, color=RD, ha="center", va="center", zorder=5)
for (nx, ny) in nodes:
    ax.add_patch(Circle((nx, ny), 0.9, fc="white", ec="#333333", lw=0.9, zorder=6))
# trajectory + dx arrow, label tucked into left-lower area (clear of arrow)
tt = np.linspace(0, 6.5, 80)
for k, (amp, ph, col) in enumerate([(2.6, 0.6, IN), (1.9, 2.4, SG)]):
    ax.plot(1.6 + tt*0.95, 26.5 + amp*np.exp(-0.18*tt)*np.sin(tt*1.1 + ph) + 0.4*k,
            color=col, lw=1.1, zorder=3)
arrow(1.9, 24.6, 6.1, 21.0, color=RD, style="-|>", ms=7)
ax.text(2.2, 19.0, r"$x_t,\ \mathrm{d}x_t$", fontsize=5.0, color="#222222")
# input chips (short enough to stay inside their chips and the panel)
chip(0.9, 14.6, 8.2, 3.2, "signed graph\n(A, S)", fs.IN, fs_=5.0)
chip(0.9, 11.0, 8.2, 3.2, r"true bound  $\varepsilon$", fs.IN, fs_=5.0)
# connector: INPUT -> stage (i)
arrow(9.55, YB + YH/2, XS[0] - 0.25, YB + YH/2, color="#444444", ms=10)

# ---------------- stage boxes (titles fully INSIDE the box)
stage_titles = ["(i) Network\noperators", "(ii) NN-guided\nlibrary",
                "(iii) Sparse\nregression", "(iv) Model\nselection",
                "(v) Time-aware\nvalidation", "(vi) Forward\nscoring"]
footers      = ["ops + true $\\varepsilon$", "relevance $\\rho_k$",
                "$\\lambda$-grid $\\to$ BIC", "stability + BIC",
                "exclude $\\mathrm{d}x\\approx 0$", "20-step rollout"]

def stage_title(cx, txt):
    ax.text(cx, YB + YH - 0.35, txt, ha="center", va="top", fontsize=6.2,
            color="#111111", fontweight="bold")

# (i) operator icons
x = XS[0]; cx = x + SW/2
box(x, YB, SW, YH, GR, alpha=0.10)
stage_title(cx, stage_titles[0])
chip(cx-4.3, 32.5, 3.7, 4.6, r"$L\,x$", GR, fs_=6.6)
chip(cx+0.6, 32.5, 3.7, 4.6, r"$L_s\,x$", GR, fs_=6.6)
# hard-threshold step function
xs = np.array([0, 1, 1, 2, 2, 3]) + (cx-4.5)
ys = np.array([0.6, 0.6, 2.1, 2.1, 0.9, 0.9]) * 1.3 + 20.6
ax.plot(xs[:2], ys[:2], color=IN, lw=1.5); ax.plot(xs[2:4], ys[2:4], color=IN, lw=1.5)
ax.plot(xs[4:], ys[4:], color=IN, lw=1.5)
ax.axvline(cx-3.5, 20.4, 23.8, color=RD, lw=0.8, ls="--")
ax.text(13.7, 19.2, r"$\mathbf{1}(\|\Delta\|<\varepsilon)$", fontsize=4.9,
        color="#222222", ha="center")
# kernel triangle (shifted up so its label clears the stage footer)
ax.add_patch(Polygon([(cx+0.9, 20.3), (cx+2.5, 22.9), (cx+4.1, 20.3)],
                     closed=True, fc=SG, ec="#555555", lw=0.7, alpha=0.85))
ax.text(cx+2.5, 19.4, r"$K_\varepsilon$", fontsize=6.0, ha="center", color="#222222")

# (ii) NN + gradient relevance
x = XS[1]; cx = x + SW/2
box(x, YB, SW, YH, IN, alpha=0.12)
stage_title(cx, stage_titles[1])
inp = [(cx-4.6, y) for y in (37.5, 34.2, 31.0, 27.9)]
hid = [(cx-2.2, y) for y in (36.6, 33.3, 30.1, 27.2)]
out = (cx+3.7, 30.5)
for (nx, ny) in inp:
    for (mx_, my_) in hid:
        ax.plot([nx, mx_], [ny, my_], color="#BBBBBB", lw=0.5, zorder=1)
for (nx, ny) in hid:
    ax.plot([nx, out[0]], [ny, out[1]], color="#BBBBBB", lw=0.5, zorder=1)
for grp, col in [(inp, "#888888"), (hid, "#666666")]:
    for (nx, ny) in grp:
        ax.add_patch(Circle((nx, ny), 0.55, fc=col, ec="none", zorder=2))
ax.add_patch(Circle(out, 0.7, fc=IN, ec="none", zorder=2))
# rho formula sits ABOVE the relevance bars (bars top ~21.8)
ax.text(cx, 23.9, r"$\rho_k=\frac{1}{n}\sum_r|\partial f_\theta/\partial z_{r,k}|$",
        fontsize=4.8, color="#111111", ha="center")
bx0 = cx - 4.2
for j, h in enumerate([0.55, 1.0, 0.8, 0.28, 0.95, 0.5, 0.62, 0.2]):
    col = AC if h >= 0.8 else ("#999999" if h >= 0.2 else "#CCCCCC")
    ax.plot([bx0+j*1.08, bx0+j*1.08], [18.6, 18.6 + h*3.4], color=col, lw=2.2, solid_capstyle="round")
ax.axhline(18.6 + 0.2*3.4, bx0-0.3, bx0+8.5, color=RD, lw=0.7, ls="--")
ax.text(cx + 4.9, 18.6 + 0.2*3.4 + 0.5, "0.2", fontsize=5.0, color=RD, ha="right")

# (iii) STRidge: normalization + coefficient path
x = XS[2]; cx = x + SW/2
box(x, YB, SW, YH, GR, alpha=0.10)
stage_title(cx, stage_titles[2])
gx0, gy0 = cx - 5.3, 31.5
for rw in range(5):
    for cl in range(4):
        ax.add_patch(plt.Rectangle((gx0+cl*1.05, gy0-rw*1.05), 0.92, 0.92,
                     fc=(AC if cl == 2 else "#DEDEDE"), ec="#999999", lw=0.4))
lx = np.linspace(0, 1, 40)
for k, (c0, col) in enumerate([(2.2, IN), (1.6, SG), (0.9, GR), (0.4, "#BBBBBB")]):
    ax.plot(gx0+5.6 + lx*4.4, 33.5 - k*1.35 - c0*np.where(0.55+0.45*lx < 0.55+(0.1+0.08*k), 0.0, lx),
            color=col, lw=1.1)
ax.axvspan(gx0+5.6+0.08*4.4, gx0+5.6+1.0*4.4, ymin=0., ymax=1., color=IN, alpha=0.06)
ax.text(cx, 24.8, r"$\lambda\in[0.02,0.20]$", fontsize=4.8, color="#222222", ha="center")
ax.text(cx, 22.7, "L1 norm, STRidge", fontsize=4.7,
        color="#333333", ha="center")
ax.text(cx, 20.6, r"$\Theta\,/\,\|\Theta_{:,k}\|_1$", fontsize=4.4,
        color="#222222", ha="center")

# (iv) bootstrap -> pi ticks -> BIC / forward
x = XS[3]; cx = x + SW/2
box(x, YB, SW, YH, IN, alpha=0.12)
stage_title(cx, stage_titles[3])
for j, yy in enumerate([36.0, 33.6, 31.2]):
    ax.add_patch(Circle((cx-4.3, yy), 0.7, fc="#AAAAAA", ec="none"))
arrow(cx-3.5, 35.0, cx-0.4, 34.4, color="#666666", ms=6)
arrow(cx-3.5, 32.6, cx-0.4, 34.0, color="#666666", ms=6)
arrow(cx-3.5, 30.2, cx-0.4, 33.6, color="#666666", ms=6)
bx0 = cx - 0.2
for j, h in enumerate([0.42, 0.72, 0.95, 0.5, 0.62]):
    col = AC if h >= 0.6 else "#B0B0B0"
    ax.plot([bx0+j*1.28, bx0+j*1.28], [21.4, 21.4 + 2.9*h*3.6], color=col,
            lw=2.0, solid_capstyle="round")
ax.axhline(21.4 + 0.6*2.9*3.6, bx0-0.3, bx0+6.5, color=RD, lw=0.7, ls="--")
ax.text(x + SW - 0.4, 21.4 + 0.6*2.9*3.6 + 0.35, "0.6", fontsize=5.2, color=RD, ha="right")
ax.text(cx-4.2, 19.6, r"$\pi_k=\frac{\#\{b:\ k\in S_b\}}{B}$",
        fontsize=4.8, color="#111111", ha="left")
chip(cx+1.0, 29.6, 4.3, 4.4, "BIC", AC, fs_=6.2)
chip(cx-5.1, 29.6, 4.8, 4.4, "NRMSE", SG, fs_=4.7)

# (v) active window + blocked folds
x = XS[4]; cx = x + SW/2
box(x, YB, SW, YH, GR, alpha=0.10)
stage_title(cx, stage_titles[4])
ttx = np.linspace(0, 6.4, 90)
tr = 33.0 + 5.0*np.exp(-0.5*ttx)*np.sin(3.1*ttx)
ax.plot(cx-4.3 + ttx*1.28, tr - 12.0, color=IN, lw=1.2)
ax.axvspan(cx-4.3+1.9*1.28, cx-4.3+4.3*1.28, ymin=0.25, ymax=0.55, color=AC, alpha=0.16)
for ff in [0, 1.9, 4.3, 6.4]:
    ax.plot([cx-4.3+ff*1.28]*2, [14.0, 29.6], color="#999999", lw=0.7, ls=":")
ax.text(cx, 31.6, "blocked folds", fontsize=5.3, color="#222222", ha="center")
ax.text(cx, 14.6, r"$|\mathrm{d}x_t|\geq\tau_{\mathrm{act}}$",
        fontsize=5.0, color="#111111", ha="center")

# (vi) forward rollout: true vs predicted
x = XS[5]; cx = x + SW/2
box(x, YB, SW, YH, IN, alpha=0.12)
stage_title(cx, stage_titles[5])
ttx = np.linspace(0, 6.4, 60)
tr0 = 30.5 + 5.0*np.exp(-0.45*ttx)*np.sin(2.6*ttx)
tr1 = 30.5 + 5.0*np.exp(-0.45*ttx)*np.sin(2.6*ttx)*(1 + 0.03*ttx)
ax.plot(cx-4.3 + ttx*1.28, tr0, color=IN, lw=1.3)
ax.plot(cx-4.3 + ttx*1.28, tr1, color=SG, lw=1.1, ls="--")
ax.plot([cx-4.3, cx-4.3+6.4*1.28], [30.5, 30.5], color="#999999", lw=0.8, ls=":")
ax.text(XS[5]+0.6, 40.9, "true", fontsize=5.0, color=IN, ha="left", va="top")
ax.text(XS[5]+0.6, 39.3, "pred", fontsize=5.0, color=SG, ha="left", va="top")
ax.text(x + SW - 0.5, 24.8, "score =", fontsize=5.0,
        ha="right", va="top", color="#222222")
ax.text(x + SW - 0.5, 23.1, r"$R^2-\mathrm{NRMSE}/2$", fontsize=5.0,
        ha="right", va="top", color="#222222")

# arrows between stage boxes
for i in range(5):
    arrow(XS[i] + SW + 0.15, YB + YH/2, XS[i+1] - 0.15, YB + YH/2, ms=10)
# short footers under each box
for i, ft in enumerate(footers):
    ax.text(XS[i] + SW/2, 17.8, ft, fontsize=5.0, color="#333333", ha="center", va="top")

# ---------------- output panel: equation + badges
OX0, OW = 86.6, 12.9
box(OX0, 9.5, OW, 43, fs.AC, alpha=0.10)
ax.text(OX0 + OW/2, 52.15, "OUTPUT", fontsize=7.2, ha="center", va="top",
        fontweight="bold")
ax.text(OX0 + OW/2, 48.8, r"$\mathrm{d}x_i=\sum_k \hat{c}_k\,\mathrm{op}_k$",
        fontsize=6.2, ha="center", va="top", color="#111111")
ax.text(OX0 + OW/2, 44.6, r"$(x,\,A,\,S,\,\varepsilon)_i$",
        fontsize=5.6, ha="center", va="top", color="#333333")
YDV = 41.4                                  # divider row (clear of eq and metrics)
ax.add_patch(Circle((OX0+1.2, YDV), 0.55, fc=IN, ec="none"))
ax.add_patch(Circle((OX0+OW-1.2, YDV), 0.55, fc=IN, ec="none"))
ax.plot([OX0+1.9, OX0+OW-1.9], [YDV, YDV], color="#777777", lw=1.0)
ax.text(OX0+0.8, 39.6, "recovered (Altafini):", fontsize=5.0, ha="left", va="top",
        color="#666666")
ax.text(OX0+0.8, 37.6, r"$\mathrm{d}x = +1.0000\,L_s$", fontsize=6.0, ha="left",
        va="top", color="#111111")
# metric rows: stacked, each fits the panel width on its own (no side-by-side)
ax.text(OX0+0.8, 35.0, "R$^2$  = 0.9984", fontsize=5.4, ha="left", va="top", color="#333333")
ax.text(OX0+0.8, 32.4, "WSC = 0.864", fontsize=5.4, ha="left", va="top", color="#333333")
ax.text(OX0+0.8, 29.8, "forward-finite 100%", fontsize=5.4, ha="left", va="top", color="#333333")
ax.text(OX0+0.8, 27.2, "4,104 configs", fontsize=5.4, ha="left", va="top", color="#333333")
arrow(85.5, 24.7, 86.3, 24.7, color="#444444", ms=9)

# ---------------- bottom ribbon: example certified -> recovered
BY0, BH = 2.0, 7.0
box(10.6, BY0, 74.0, BH, fs.AC, alpha=0.08, lw=0.6)
ax.text(11.4, BY0 + BH - 1.0, r"Example (Altafini, $N$=50, WS):   certified  $\mathrm{d}x=L_s$", fontsize=5.7,
        color="#333333", ha="left", va="top")
ax.text(45.0, BY0 + BH - 1.0, r"$\rightarrow$  recovered  $\mathrm{d}x=+1.0000\,L_s$", fontsize=6.0,
        color="#111111", ha="left", va="top")
ax.text(11.4, BY0 + 0.9, r"R$^2$=1.0000 · SC$_{\mathrm{family}}$=0.990 · coeff.\ err.\ $5\times10^{-4}$",
        fontsize=5.6, color="#333333", ha="left", va="bottom")

fs.save_pub_py(fig, "fig1_pipeline")