"""Definitive fig2 panel-b: subtract background from each isolated text mask,
then measure true glyph collisions AND the vertical ink gap between card lines."""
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

OUTC = Path(r"C:\Users\HONOR\Desktop\Opinion Polarization\docs\paper\figures\_qa_crops")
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
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=DPI); buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB")).astype(int)
    return (im.sum(axis=2) < 400)

f2 = run("fig2_discovery_quality.py")
ax2 = f2.axes[1]
bg = render_mask(f2, [])                      # residual background mask
bgcount = bg.sum()
print("background mask px:", bgcount)
# per-text true glyph mask = textmask minus bg
def true_mask(text):
    m = render_mask(f2, [text])
    return m & ~bg

tex = ax2.texts
# identify card lines
import numpy as np
texts_data = []
for t in tex:
    s = t.get_text()
    if not s.strip(): continue
    bbox = t.get_window_extent(f2.canvas.get_renderer())
    inv = ax2.transData.inverted()
    d = inv.transform((bbox.x0, bbox.y0)); d2 = inv.transform((bbox.x1, bbox.y1))
    texts_data.append((t, s, (min(d[0],d2[0]), min(d[1],d2[1]), max(d[0],d2[0]), max(d[1],d2[1]))))
order = ["Altafini", "F\xe2\x80\x93J", "bc-rep.", "DeGroot", "HK", "Deffuant", "rel.agr."]
# convert 'F–J' properly
for t, s, bb in texts_data:
    if s.startswith("$mathrm") or s.startswith("$\\mathrm") or s.startswith("0.5"):
        pass
# group by card: tag text top-y determines card
cards = {}
for t, s, bb in texts_data:
    if s in order:
        cards.setdefault(round(bb[3], 1), {"tag": s, "lines": []})
    elif "median WSC" in s:
        pass
    elif "(b)" in s:
        pass
    elif "honest" in s:
        pass
    else:
        # a formula line
        if s != "$\\rightarrow$":
            # assign to nearest card above
            best = None; bestd = 1e9
            for key, card in cards.items():
                ddd = key - bb[3]
                if 0 <= ddd < bestd:
                    bestd = ddd; best = key
            if best is not None:
                cards[best]["lines"].append((t, s, bb))
print("\nPer card: tag | line glyphs | vertical ink gaps between consecutive lines")
for key in sorted(cards, reverse=True):
    card = cards[key]
    lines = sorted(card["lines"], key=lambda L: -L[2][3])
    print(f"\n  card {card['tag']!r} lines: {[L[1][:14] for L in lines]}")
    # compute true ink masks row ranges per line
    for L in lines:
        m = true_mask(L[0])
        if not np.any(m):
            print("    no ink?"); continue
        r, c = np.where(m)
        print(f"    {L[1][:16]!r:20s} ink rows {r.min()+1:4d}..{r.max():4d}  (true px {m.sum()})")
    # vertical gaps between consecutive lines (ink row extents)
    exts = []
    for L in lines:
        m = true_mask(L[0])
        r, c = np.where(m)
        exts.append((r.min(), r.max()) if len(r) else None)
    for i in range(len(lines)-1):
        if exts[i] and exts[i+1]:
            gap = exts[i+1][0] - exts[i][1]
            ov = exts[i][1] - exts[i+1][0]
            status = "OK gap" if gap >= 0 else f"OVERLAP {max(0,-gap)}px"
            print(f"    between line {i} ({lines[i][1][:12]}) and line {i+1} ({lines[i+1][1][:12]}): {status} (gap/overlap {gap:+d}px)")