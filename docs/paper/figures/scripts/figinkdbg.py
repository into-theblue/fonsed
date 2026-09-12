"""Debug: does set_visible isolation actually work?"""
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

def ink(fig, dpi=220):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
    a = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    return (a.sum(axis=2) < 400), a.shape, a

f2 = run("fig2_discovery_quality.py")
ax2 = f2.axes[1]
tags = [t for t in ax2.texts if t.get_text() == "Altafini"]
print("found tag:", len(tags))

# full render
m, shp, a = ink(f2)
print("full ink px:", m.sum(), "shape:", shp)

# all text off -> should be near zero (only patches/lines remain)
for ax in f2.axes:
    for t in ax.texts:
        t.set_visible(False)
m, shp, a = ink(f2)
print("all-text-off ink px:", m.sum())

# only tag on
tags[0].set_visible(True)
m, shp, a = ink(f2)
print("tag-only ink px:", m.sum())

# locate tag pixels
ys, xs = np.where(m)
print("tag ink bbox px (x0,y0,x1,y1):", xs.min(), ys.min(), xs.max(), ys.max())