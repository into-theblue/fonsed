"""Fig2 panel (b) card line geometry: exact bboxes in data and px for
tag / certified / arrow / recovered / badge / annotation; also render crops
and measure ink gaps along a column slice through card rows."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
f2.canvas.draw(); r = f2.canvas.get_renderer()
ax = f2.axes[1]
inv = ax.transData.inverted()
print("== fig2 panel (b) card text bboxes (data + px) ==")
for i, t in enumerate(ax.texts):
    s = t.get_text()
    if not s.strip():
        continue
    bb = t.get_window_extent(r)
    d = inv.transform((bb.x0, bb.y0)); d2 = inv.transform((bb.x1, bb.y1))
    print(f"{i:2d} px x {bb.x0:7.1f}..{bb.x1:7.1f} y {bb.y0:7.1f}..{bb.y1:7.1f}   data x {min(d[0],d2[0]):6.2f}..{max(d[0],d2[0]):6.2f} y {min(d[1],d2[1]):6.2f}..{max(d[1],d2[1]):6.2f}  {s[:26]!r}")

# measure text heights in data units (runtime: y-overlap per card)
# cards: ytop_i = 93 - i*88/7, yh=12.57-0.6
rows = [93 - i*(88/7) for i in range(7)]
print("\ncard top rows (data):", [round(x,2) for x in rows])

# render at 220 dpi and slice one column x=10 (data) through the cards
import io
from PIL import Image
DPI = 220
buf = io.BytesIO(); f2.savefig(buf, format="png", dpi=DPI); buf.seek(0)
arr = np.asarray(Image.open(buf).convert("RGB")).astype(int)
sc = DPI/f2.dpi
px, py = ax.transData.transform((8.0, 5.0))   # any point to get scale
print("panel b bbox display px (dpi100):", ax.bbox)
# vertical profile at data x=20 (through certified/recovered starts)
xdata = 12.0
px0 = ax.transData.transform((xdata, 0.0))[0]*sc
col = arr[int(px0), :, :].astype(int)
# map rows to data y
yarr = np.arange(arr.shape[0])
ydata = (ax.get_ylim()[1] - (arr.shape[0]-1-yarr) / sc / ax.transData.get_matrix()[1,1]) # placeholder
print("skip placeholder")