"""Analysis script."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_figures import INK, JOINT

MS = HERE.parent / "02_manuscript"
V = {}
for f in ("values.tex", "supp_values.tex", "values_extra.tex"):
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (MS / f).read_text(encoding="utf-8")):
        V.setdefault(m.group(1), m.group(2))

KAPPA = [("random\nweights", "xKappaDThreeMed"), ("classifier", "xKappaDOneMed"), ("global\nmean", "xKappaDTwoMed")]
kv = [float(V[k]) for _, k in KAPPA]
GREY, LIGHT, SKY, LOLLI = "#555555", "#BBBBBB", "#56B4E9", "#444444"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.fallback": None,
    "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 8})

W, H = 13.0, 5.2
CM = 1 / 2.54
fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")
canvas = fig.add_axes([0, 0, 1, 1])
canvas.set_xlim(0, W)
canvas.set_ylim(0, H)
canvas.axis("off")
R = fig.canvas.get_renderer()
PT = 2.54 / 72


def text(x, y, s, size=8, **kw):
    return canvas.text(x, y, s, fontsize=size, **kw)


def headline(xc, lines, color=INK):
    for k, line in enumerate(lines):
        text(xc, 4.95 - 0.905 * 9 * PT - k * 1.15 * 9 * PT, line, 9, fontweight="bold", color=color, ha="center", va="baseline")


def arrow(xa, xb, y=2.75):
    canvas.add_patch(FancyArrowPatch((xa, y), (xb, y), arrowstyle="-|>", mutation_scale=9, lw=1.2, color=INK, shrinkA=0, shrinkB=0))


C1, C2, C3 = 2.15, 7.0, 11.0

headline(C1, ["Correlated", "feature-estimation errors"])
xs = np.linspace(0, 22, 80)
for k, c in enumerate((JOINT, SKY, "#8C8C8C")):
    ymm = 46 - 6 * k + 1.6 * np.sin(np.radians(40 * xs + 70 * k)) + 0.8 * np.sin(np.radians(110 * xs))
    canvas.plot(0.65 + xs / 22 * 1.25, 2.05 + (ymm - 31.6) / 16.8 * 1.25, color=c, lw=1.0, solid_capstyle="round")
canvas.add_patch(FancyArrowPatch((2.02, 2.68), (2.38, 2.68), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=INK, shrinkA=0, shrinkB=0))
jr, jg, jb = (int(JOINT[i:i + 2], 16) / 255 for i in (1, 3, 5))
n, side, x0, ytop = 6, 1.25, 2.5, 3.3
cell = side / n
for i in range(n):
    for j in range(n):
        v = 1.0 if i == j else (abs(np.sin(np.radians(53 * i + 37 * j))) * 0.65 + 0.12)
        canvas.add_patch(Rectangle((x0 + i * cell, ytop - (j + 1) * cell), cell * 0.94, cell * 0.94,
                                   fc=(1 - v * (1 - jr), 1 - v * (1 - jg), 1 - v * (1 - jb)), ec="none"))

arrow(4.3, 4.85)

headline(C2, ["uHAC:", "covariance-aware propagation"], color=JOINT)
EQ = r"$\kappa(\mathbf{w})=\dfrac{\mathbf{w}^{\mathrm{T}}\,\Sigma\,\mathbf{w}}{\mathbf{w}^{\mathrm{T}}D\,\mathbf{w}}$"
text(C2, 3.0, EQ, 12, ha="center", va="center")
text(C2, 2.1, r"$\Sigma$: error covariance", 8, color=GREY, ha="center", va="center")
text(C2, 1.72, r"$D$ = diag($\Sigma$)", 8, color=GREY, ha="center", va="center")
text(C2, 1.28, r"computed without forming $\Sigma$", 8, color=INK, ha="center", va="center")

arrow(8.78, 9.2)

headline(C3, ["Decision-dependent", "amplification"])
text(C3, 3.97, V["nFinal"] + " participants", 8, color=GREY, ha="center", va="center")
text(C3, 3.65, "repeat brain scans", 8, color=GREY, ha="center", va="center")
L, B, Rr, T = 10.35, 1.58, 12.6, 3.35
ax = fig.add_axes([L / W, B / H, (Rr - L) / W, (T - B) / H])
yy = [2, 1, 0]
ax.set_xscale("log")
ax.set_xlim(0.35, 1300)
ax.set_ylim(-0.45, 2.6)
for y, k in zip(yy, kv):
    ax.plot([1, k], [y, y], color=LOLLI, lw=1.6, solid_capstyle="butt", zorder=2)
ax.plot(kv, yy, ls="none", marker="o", ms=5.5, color=LOLLI, zorder=3)
for y, (nm, key), k in zip(yy, KAPPA, kv):
    ax.text(k, y + 0.22, V[key], fontsize=8, fontweight="bold", ha="center", va="bottom")
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1000"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_yticks(yy)
ax.set_yticklabels([nm for nm, _ in KAPPA], linespacing=1.05)
ax.tick_params(axis="y", length=0, pad=3)
ax.tick_params(axis="x", length=2.5, pad=1.5)
ax.set_xlabel("median \u03ba (log scale)", labelpad=1.5)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.patch.set_alpha(0)
TAG = ax.text(1.0, 1.0, "exploratory", fontsize=8, color=GREY, ha="right", va="top", style="italic", transform=ax.transAxes)

MSG = ["Joint propagation improves the uncertainty scale (prespecified test);",
       "absolute calibration still requires repeat measurements."]
for k, line in enumerate(MSG):
    text(W / 2, 0.52 - k * 1.15 * 9 * PT, line, 9, ha="center", va="baseline", color=INK)


def check():
    fig.canvas.draw()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
    small = [(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < 8]
    assert not small, small
    dots = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(dots) == 1 and np.allclose(dots[0].get_xdata(), kv)
    boxes = [(t.get_text(), t.get_window_extent(renderer=R)) for t in texts]
    over = [(a[0][:28], b[0][:28]) for i, a in enumerate(boxes) for b in boxes[i + 1:] if a[1].overlaps(b[1])]
    r = dots[0].get_markersize() / 2 * fig.dpi / 72 + 0.5
    for x, y in ax.transData.transform(np.column_stack([dots[0].get_xdata(), dots[0].get_ydata()])):
        over += [("marker", nm[:28]) for nm, tb in boxes if tb.x0 - r <= x <= tb.x1 + r and tb.y0 - r <= y <= tb.y1 + r]
    arrows = [pt.get_window_extent(renderer=R) for pt in canvas.patches if isinstance(pt, FancyArrowPatch)]
    over += [("arrow", nm[:28]) for bb in arrows for nm, tb in boxes if bb.overlaps(tb)]
    fb = fig.bbox
    outside = [nm[:28] for nm, bb in boxes if bb.x0 < fb.x0 + 1 or bb.y0 < fb.y0 + 1 or bb.x1 > fb.x1 - 1 or bb.y1 > fb.y1 - 1]
    words = sum(len(re.findall(r"[A-Za-z][A-Za-z-]*", re.sub(r"\$[^$]*\$", " ", t.get_text()))) for t in texts)
    return over, outside, words


if __name__ == "__main__":
    over, outside, words = check()
    fig.savefig(HERE / "graphical_abstract.pdf", facecolor="white")
    fig.savefig(HERE / "graphical_abstract_rgba.png", dpi=300, facecolor="white")
    im = Image.open(HERE / "graphical_abstract_rgba.png").convert("RGB")
    (HERE / "graphical_abstract_rgba.png").unlink()
    im.save(HERE / "graphical_abstract.png", dpi=(300, 300))
    im.save(HERE / "graphical_abstract.tif", compression="tiff_lzw", dpi=(300, 300))
    print("size px", im.size, "| words", words, "| overlaps:", over or "none", "| outside canvas:", outside or "none")
    print("median kappa:", dict(zip([nm.replace(chr(10), " ") for nm, _ in KAPPA], kv)))
