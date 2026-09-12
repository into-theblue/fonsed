"""Debug: what pixels survive full artist disable in fig2?"""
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

f2 = run("fig2_discovery_quality.py")
def ink(fig, dpi=220):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
    a = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    return a.sum(axis=2) < 400, a
# disable every conceivable artist
for ax in f2.axes:
    for artist in (ax.texts + ax.lines + ax.patches + list(getattr(ax, "collections", []))):
        artist.set_visible(False)
    for lbl in (ax.title, ax.xaxis.label, ax.yaxis.label):
        if lbl is not None: lbl.set_visible(False)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_visible(False)
    for tick in ax.xaxis.majorTicks + ax.yaxis.majorTicks:
        tick.gridline.set_visible(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
m, a = ink(f2)
print("all-off ink px:", m.sum())
ys, xs = np.where(m)
if len(ys):
    print("residual bbox px:", xs.min(), ys.min(), xs.max(), ys.max(),
          "counts cols", len(set(list(xs))), "rows", len(set(list(ys))))
    # sample colors
    from collections import Counter
    px = Counter(map(tuple, a[m]))
    print("top colors:", px.most_common(5))
else:
    print("nothing survives -> isolation is clean")