"""Definitive ink-level collision checks:
render figure with ONLY the two suspect texts visible, intersect dark-pixel masks."""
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

def render(fig, visible_set, dpi=220, name=""):
    """visible_set: iterable of Text objects to keep; everything else off."""
    for ax in fig.axes:
        for t in ax.texts:
            t.set_visible(t in visible_set)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return (np.asarray(Image.open(buf).convert("RGB")).astype(int).sum(axis=2) < 400)

DPI = 220

# ---------------- FIG1 titles (i) and (ii) collision ----------------
f1 = run("fig1_pipeline.py")
ax1 = f1.axes[0]
titles = [t for t in ax1.texts if "(i)" in t.get_text() or "(ii)" in t.get_text()]
print("fig1 titles (i),(ii):", [t.get_text() for t in titles])
m_i = render(f1, [titles[0]])
m_ii = render(f1, [titles[1]], name="fi1")
inter = (m_i & m_ii).sum()
print("  title(i) ink px:", m_i.sum(), " title(ii) ink px:", m_ii.sum(),
      " INTERSECT px:", inter)
if inter: print("  >> TITLE OVERLAP CONFIRMED (glyph pixels collide)")
print()

# ---------------- FIG1 input chip label vs chip ----------------
# chip is a FancyBboxPatch; test label text vs its own chip bbox region
f1b = run("fig1_pipeline.py")
ax1b = f1b.axes[0]
labels = [t for t in ax1b.texts if "$(A,S)$" in t.get_text() or "confidence bound" in t.get_text()]
m_all = render(f1b, [labels[0]])
# chip region: draw region using a big rect? measure label extent beyond chip via earlier numbers
print("input chip label0 extent data x -1.70..11.90 (chip 1.0..9.2) => overflows both sides")
print()

# ---------------- FIG2 certified vs recovered overlap (F-J row) ----------------
f2 = run("fig2_discovery_quality.py")
ax2 = f2.axes[1]
cert = [t for t in ax2.texts if "0.70" in t.get_text() and "L_s" in t.get_text()]
rec = [t for t in ax2.texts if "+0.7000" in t.get_text()]
print("cert:", cert[0].get_text()[:40], " rec:", rec[0].get_text()[:40])
m_c = render(f2, [cert[0]], name="cert")
m_r = render(f2, [rec[0]], name="rec")
inter2 = (m_c & m_r).sum()
print("  certified ink px:", m_c.sum(), " recovered ink px:", m_r.sum(),
      " INTERSECT px:", inter2)
if inter2: print("  >> CERTIFIED/RECOVERED OVERLAP CONFIRMED")
print()

# ---------------- FIG2 tag vs certified (Altafini row) ----------------
f2c = run("fig2_discovery_quality.py")
ax2c = f2c.axes[1]
tag = [t for t in ax2c.texts if t.get_text() == "Altafini"]
certA = [t for t in ax2c.texts if "$\\mathrm{d}x = L_s$" == t.get_text()]
m_t = render(f2c, [tag[0]], name="tag")
m_cA = render(f2c, [certA[0]], name="certA")
inter3 = (m_t & m_cA).sum()
print("  tag 'Altafini' vs certified 'dx=Ls': INTERSECT px:", inter3)

# ---------------- FIG2 honst weak cell annotation vs certified (Deffuant row) ----
f2d = run("fig2_discovery_quality.py")
ax2d = f2d.axes[1]
ann = [t for t in ax2d.texts if "honest weak cell" in t.get_text()][0]
certD = [t for t in ax2d.texts if "0.5" in t.get_text() and "deff" in t.get_text()][0]
m_a = render(f2d, [ann], name="ann")
m_cD = render(f2d, [certD], name="certD")
inter4 = (m_a & m_cD).sum()
print("  annotation vs Deffuant certified: INTERSECT px:", inter4)