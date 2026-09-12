"""Definitive ink-level collision checks (all artists except test texts disabled)."""
import sys, io
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import figstyle as fs
fs.save_pub_py = lambda fig, name: None
SCRIPTS = Path(r"C:\Users\HONOR\Desktop\Opinion Polarization\docs\paper\figures\scripts")
sys.path.insert(0, str(SCRIPTS))

def run(name):
    g = {"__name__": "fa", "__file__": str(SCRIPTS / name)}
    src = (SCRIPTS / name).read_text(encoding="utf-8")
    exec(compile(src, name, "exec"), g)
    for v in g.values():
        if isinstance(v, matplotlib.figure.Figure):
            return v

def render(fig, keep, dpi=220):
    doff = []
    for ax in fig.axes:
        doff += ax.texts + ax.lines + ax.patches + list(getattr(ax, "collections", []))
        for lbl in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if lbl is not None:
                doff.append(lbl)
        doff += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        for sp in ax.spines.values():
            doff.append(sp)
        for tick in ax.xaxis.majorTicks + ax.yaxis.majorTicks:
            doff.append(tick.gridline)
    for artist in doff:
        artist.set_visible(artist in keep)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    a = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    return a.sum(axis=2) < 400

def collide(fig, a, b, label):
    ma = render(fig, [a])
    mb = render(fig, [b])
    inter = (ma & mb).sum()
    print(f"  {label}: inkA={ma.sum()} inkB={mb.sum()} INTERSECT={inter}")
    if inter:
        print("  >>> GLYPH-PIXEL COLLISION CONFIRMED")
    else:
        print("  ok: no ink overlap")
    return inter

# ---------------- FIG1: stage titles (i) x (ii) ----------------
f1 = run("fig1_pipeline.py"); ax1 = f1.axes[0]
t1 = [t for t in ax1.texts if "(i) Network operators" in t.get_text()]
t2 = [t for t in ax1.texts if "(ii) NN-guided library" in t.get_text()]
collide(f1, t1[0], t2[0], "fig1 titles (i)x(ii)")
print("  title bboxes in data:", t1[0].get_window_extent.__doc__ is None)
print()

# ---------------- FIG1: adjacent title pairs 5x ----------------
pairs = [("(ii)","(iii)"), ("(iii)","(iv)"), ("(iv)","(v)"), ("(v)","(vi)")]
for a, b in pairs:
    ta = [t for t in ax1.texts if a in t.get_text()]
    tb = [t for t in ax1.texts if b in t.get_text()]
    collide(f1, ta[0], tb[0], f"fig1 titles {a}x{b}")

# ---------------- FIG2: certified vs recovered per card ----------------
f2 = run("fig2_discovery_quality.py"); ax2 = f2.axes[1]
texts = ax2.texts
def find(sub):
    return [t for t in texts if sub in t.get_text()]
print()
print("fig2 card-line collisions (cert = subscript formula, rec = recovered string):")
cert_rec_pairs = [
    ("$\\mathrm{d}x = L_s$", "+1.0000\\,L_s$"),
    ("0.70\\,L_s + 0.30", "+0.7000"),
    ("0.50\\,L_{\\mathrm{rep}}", "+0.5000"),
    ("L_s\\,(1-|2x-1|)$", "(1-|2x-1|)$"),
    ("0.5\\,L_{w,\\mathrm{deff}}", "deff$"),
    ("L_{\\varepsilon s}", "+1.0000\\,L_{\\varepsilon"),
    ("0.5\\,L_{w,\\mathrm{ra}}", "ra}$"),
]
for csub, rsub in cert_rec_pairs:
    cc = find(csub); rr = find(rsub)
    if cc and rr:
        collide(f2, cc[0], rr[0], f"fig2 cert[{csub[:18]}] rec[{rsub[:18]}]")

# tag vs certified (each card)
print()
tags = ["Altafini", "F\xe2\x80\x93J", "bc-rep.", "DeGroot", "HK", "Deffuant", "rel.agr."]
cert_only = [t for t in texts if t.get_text().startswith("$") and not t.get_text().startswith("$\\rightarrow") and "median" not in t.get_text() and "certified" not in t.get_text()]
print("cert-only candidates:", len(cert_only))
# map per card: cards sorted by descending y: certified strings in order
cert_by_card = sorted([t for t in texts if "median" not in t.get_text() and "(b)" not in t.get_text() and t.get_text()!="$\\rightarrow$" and "honest" not in t.get_text() and "family" not in t.get_text() and t.get_text().startswith("$")], key=lambda t: -t.get_window_extent(f2.canvas.get_renderer()).y0)
# note: recovered strings also start with '$' and sorted separately? Let's just do certified by position.

# honest weak cell annotations vs everything on their cards
for ann in [t for t in texts if "honest" in t.get_text()]:
    for other in [t for t in texts if t is not ann and "median" not in t.get_text() and "(b)" not in t.get_text() and t.get_text() != "$\\rightarrow$" and "honest" not in t.get_text()]:
        ma = render(f2, [ann]); mb = render(f2, [other])
        inter = (ma & mb).sum()
        if inter > 0:
            print(f"  annotation '{ann.get_text()}' x text '{other.get_text()[:22]}' INTERSECT={inter}")