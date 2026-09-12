"""Fig2: precise per-card tag/certified/recovered/annotation overlap (glyph rows)."""
import sys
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

DPI = 320
def render_mask(fig, keep):
    doff = []
    for ax in fig.axes:
        doff += ax.texts + ax.lines + ax.patches + list(getattr(ax, "collections", []))
        for lbl in (ax.title, ax.xaxis.label, ax.yaxis.label):
            if lbl is not None: doff.append(lbl)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            doff.append(lbl)
        for tick in ax.xaxis.majorTicks + ax.yaxis.majorTicks:
            doff.append(tick.gridline)
        for sp in ax.spines.values():
            doff.append(sp)
    for a in doff:
        a.set_visible(a in keep)
    import io
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=DPI); buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    return (im.sum(axis=2) < 400)

f2 = run("fig2_discovery_quality.py")
f2.canvas.draw()
ax2 = f2.axes[1]
bg = render_mask(f2, [])
def true_mask(text):
    return render_mask(f2, [text]) & ~bg

tex = list(ax2.texts)
def ydata_rows(text):
    m = true_mask(text)
    if not np.any(m): return None, 0
    r, c = np.where(m)
    return (r.min(), r.max()), m.sum()

order = ["Altafini", "F–J", "bc-rep.", "DeGroot", "HK", "Deffuant", "rel.agr."]
# find tag objects
tags = {}
for t in tex:
    s = t.get_text()
    if s in order:
        tags[s] = t
print("tags matched:", list(tags.keys()))
# for each card: find cert & rec = the two 'dx =' formula lines nearest below the tag
import io
for tag_name in order:
    if tag_name not in tags:
        continue
    ttag = tags[tag_name]
    bbt = ttag.get_window_extent(f2.canvas.get_renderer())
    ytop = ax2.transData.inverted().transform((0, bbt.y1))[1]  # tag bottom data y
    # candidate formulas: texts starting with '$' below the tag (skip arrow/annotation/badges/title)
    cands = []
    for t in tex:
        s = t.get_text()
        if not (s.startswith("$") or s.startswith("0.5")):
            continue
        if "$\\rightarrow" in s:
            continue
        bb = t.get_window_extent(f2.canvas.get_renderer())
        inv = ax2.transData.inverted()
        d = inv.transform((bb.x0, bb.y0)); d2 = inv.transform((bb.x1, bb.y1))
        yc = (min(d[1],d2[1]) + max(d[1],d2[1]))/2
        if yc < ytop:   # below the tag
            cands.append((yc, t, s))
    cands.sort(key=lambda z: -z[0])
    if len(cands) < 2:
        print(tag_name, "cands:", len(cands)); continue
    cert, rec = cands[0][1], cands[1][1]  # highest two = cert then rec
    rtag, _ = ydata_rows(ttag)
    rcert, _c = ydata_rows(cert)
    rrec, _r = ydata_rows(rec)
    def ov(a, b):
        if not a or not b: return 0
        return min(a[1], b[1]) - max(a[0], b[0])
    print(f"\n{tag_name:10s} tag rows {rtag} cert rows {rcert} rec rows {rrec}")
    print(f"         tag vs cert overlap {ov(rtag,rcert):+d}px   cert vs rec overlap {ov(rcert,rrec):+d}px")

# annotations vs tags/badges/certs
print("\n-- annotations --")
def ov(a, b):
    if not a or not b: return 0
    return min(a[1], b[1]) - max(a[0], b[0])
anns = [t for t in tex if "honest" in t.get_text()]
for ann in anns:
    rann, _ = ydata_rows(ann)
    print("annotation 'honest weak cell' rows", rann)
    for t in tex:
        s = t.get_text()
        if s in order or "median WSC" in s or (s.startswith("$") and s != "$\\rightarrow$"):
            rr, _ = ydata_rows(t)
            o = ov(rann, rr)
            if o > 0:
                print(f"    overlaps {s[:20]!r} by {o}px")