"""Crop specific regions of fig1/fig2/fig7 for visual confirmation.
Renders full canvas (no tight bbox) at dpi=220 and crops via transData."""
import sys, io
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import figstyle as fs
fs.save_pub_py = lambda fig, name: None
SCRIPTS = Path(r"C:\Users\HONOR\Desktop\Opinion Polarization\docs\paper\figures\scripts")
sys.path.insert(0, str(SCRIPTS))
OUTC = Path(r"C:\Users\HONOR\Desktop\Opinion Polarization\docs\paper\figures\_qa_crops")
OUTC.mkdir(exist_ok=True)

def run(name):
    g = {"__name__": "fa", "__file__": str(SCRIPTS / name)}
    src = (SCRIPTS / name).read_text(encoding="utf-8")
    exec(compile(src, name, "exec"), g)
    for v in g.values():
        if isinstance(v, matplotlib.figure.Figure):
            return v

DPI = 220

def full_array(fig, dpi=DPI):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))

def crop_save(arr, name, ax, xr, yr, fig=None):
    """xr/yr in data coords of ax; arr from full-canvas render."""
    H_px = arr.shape[0]; W_px = arr.shape[1]
    fig = fig if fig is not None else ax.figure
    sc = DPI / fig.dpi
    p1 = ax.transData.transform((xr[0], yr[0]))
    p2 = ax.transData.transform((xr[1], yr[1]))
    px0 = int(min(p1[0], p2[0]) * sc); px1 = int(max(p1[0], p2[0]) * sc)
    py0 = int(min(p1[1], p2[1]) * sc); py1 = int(max(p1[1], p2[1]) * sc)
    py0, py1 = H_px - py1, H_px - py0
    px0 = max(0, px0); px1 = min(W_px, px1)
    py0 = max(0, py0); py1 = min(H_px, py1)
    if px1 <= px0 or py1 <= py0:
        print("skip", name); return
    im = Image.fromarray(arr[py0:py1, px0:px1])
    fp = OUTC / name
    im.save(fp)
    print("wrote", fp, im.size)

f1 = run("fig1_pipeline.py")
a1 = full_array(f1)
ax1 = f1.axes[0]
crop_save(a1, "f1_titles.png", ax1, (5, 95), (44.0, 46.8), f1)
crop_save(a1, "f1_chips_in.png", ax1, (-4, 15), (10.2, 19.2), f1)
crop_save(a1, "f1_chips_out.png", ax1, (78, 106), (23.0, 40.5), f1)
crop_save(a1, "f1_arrow.png", ax1, (7.5, 12.5), (26.5, 32.5), f1)
crop_save(a1, "f1_footers.png", ax1, (10, 88), (14.0, 18.2), f1)
crop_save(a1, "f1_all.png", ax1, (0, 100), (0, 54), f1)

f2 = run("fig2_discovery_quality.py")
a2 = full_array(f2)
crop_save(a2, "f2_panelb_all.png", f2.axes[1], (0, 100), (30, 100), f2)
crop_save(a2, "f2_panelb_bottom.png", f2.axes[1], (0, 100), (0, 40), f2)
crop_save(a2, "f2_panelb_weak.png", f2.axes[1], (0, 100), (75, 100), f2)

f7 = run("fig7_ablation.py")
a7 = full_array(f7)
for i, ax in enumerate(f7.axes):
    crop_save(a7, f"f7_panel{i}.png", ax, (ax.get_xlim()[0], ax.get_xlim()[1]), (0, 1.4), f7)
print("done")