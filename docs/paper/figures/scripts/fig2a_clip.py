"""fig2(a): median value labels (data y=1.035) vs axes top (1.08) - any clipping?
fig1: chip text overflow verified at 600 dpi; equation vs output panel bbox."""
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
f2.canvas.draw()
ax = f2.axes[0]
ylim = ax.get_ylim()
print("fig2(a) ylim:", ylim)
inv = ax.transData.inverted()
r = f2.canvas.get_renderer()
# axes top in display px
axbb = ax.get_window_extent(r)
print("axes0 top display y:", axbb.y1)
for t in ax.texts:
    s = t.get_text()
    if not s.strip(): continue
    bb = t.get_window_extent(r)
    tbytext_top = inv.transform((0, bb.y1))[1]
    flag = "  <-- ABOVE AXES TOP (clipped)" if tbytext_top > ylim[1] + 0.002 else ""
    print(f"  label {s!r:22s} top data y {tbytext_top:6.3f} (ylim {ylim[1]:.2f}){flag}")