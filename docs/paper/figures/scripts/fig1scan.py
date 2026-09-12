"""Fig1: full text/text overlap scan + pixel check for input->stage(i) arrow."""
import sys, io
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

f1 = run("fig1_pipeline.py")
f1.canvas.draw(); r = f1.canvas.get_renderer()
ax = f1.axes[0]
inv = ax.transData.inverted()
T = []
for i, t in enumerate(ax.texts):
    s = t.get_text()
    if not s.strip():
        continue
    bb = t.get_window_extent(r)
    d = inv.transform((bb.x0, bb.y0)); d2 = inv.transform((bb.x1, bb.y1))
    x0, x1 = min(d[0], d2[0]), max(d[0], d2[0])
    y0, y1 = min(d[1], d2[1]), max(d[1], d2[1])
    T.append((i, s[:34], (x0, y0, x1, y1)))
print("== fig1 text/text overlaps (data coords), area>5 ==")
for ia in range(len(T)):
    for ib in range(ia+1, len(T)):
        a = T[ia][2]; b = T[ib][2]
        ox = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        oy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        if ox * oy > 5:
            print(f"  {ox*oy:7.1f}u2 : {T[ia][0]:2d} {T[ia][1]!r:36s} x {T[ib][0]:2d} {T[ib][1]!r:36s}")

# ---- input->stage(i) arrow pixels on a fresh render (non-tight) at 220 dpi
DPI = 220
buf = io.BytesIO()
f1.savefig(buf, format="png", dpi=DPI)
buf.seek(0)
arr = np.asarray(Image.open(buf).convert("RGB")).astype(int)
sc = DPI / f1.dpi
# data -> buffer px
def coord(xd, yd):
    px, py = ax.transData.transform((xd, yd))
    return int(px*sc), int(arr.shape[0] - py*sc)
# region between input panel right (9.8) and stage(i) left (10.3), in y 26.5..32.5
x0, y0 = coord(9.4, 32.5); x1, y1 = coord(11.2, 26.5)
sub = arr[y0:y1, x0:x1]
dark = (sub[:, :, 0] < 120) & (sub[:, :, 1] < 120) & (sub[:, :, 2] < 120)
print("\n== arrow zone pixel scan (input panel->stage(i)) ==")
print("  region px", (x0, x1), (y0, y1), "dark px:", int(dark.sum()))
# also check for the horizontal connector: y band around 29.5 (row with many dark px)
ys, xs_ = np.where(dark)
if len(ys):
    print("  dark rows: %s  cols: %s" % (str(sorted(set(ys)))[:60], str(sorted(set(xs_)))[:60]))
# vertical profile each column dark count
for col in range(0, sub.shape[1], max(1, sub.shape[1]//40)):
    c = dark[:, col].sum()
    if c:
        print(f"   col {col}: {c}")