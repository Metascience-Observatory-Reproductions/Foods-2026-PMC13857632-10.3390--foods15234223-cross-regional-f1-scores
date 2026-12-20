"""Read the plotted dots of Figure 6 (PDF page 22) out of the article PDF and convert them to F1-score (%).

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--foods15234223.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts of this repository read:

  axes.csv     the y-axis tick marks of Figure 6 (PDF y coordinate and tick label) and the
               x-axis tick of each method (PDF x coordinate and method name)
  boxes.csv    the box of each method read off the y axis: lower and upper box edge, median
               line and the two whisker caps (F1-score, %)
  <name>.csv   one row per plotted item: kind (dot, or the white diamond each box draws at
               its mean), method, dot number, drawing order, PDF x and y (pt), the value
               read off the y axis (F1-score, %) and the sideways offset from the method's
               x tick in category units (1 = the distance between two methods)

How it works: every dot is a filled circle (eight Bezier curves, 3.3 pt wide); its centre is the
centre of its bounding box. The white diamonds (four lines, 3.4 pt) are the box plots' mean
markers. The y axis is calibrated from its seven tick marks (a short horizontal line next to a
label 60, 65, ..., 90): value = a + b * y_pt, fitted by least squares over the ticks (the largest
tick residual is printed). Each dot belongs to the method whose x-axis tick is nearest. Dots are
numbered in the order in which the PDF draws them.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--foods15234223.pdf"
NAME = "Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores"
OUT = HERE / f"{NAME}.csv"
AXES = HERE / "axes.csv"
PAGE = 22
# x-axis labels in the order of the axis (two-line labels joined)
METHODS = ["LBP+SVM", "ResNet-50", "EfficientNet-B0", "ViT-B/16", "BiLSTM", "Temporal Transformer",
           "Concat+MLP", "Cross-Attention Fusion", "DANN-based Multimodal", "Proposed Method"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    words = page.get_text("words")
    dots, diamonds, yticks, xticks = [], [], [], []
    boxes, hlines = [], []      # box bodies (filled four-line patches) and horizontal box lines
    order = 0
    for d in page.get_drawings():
        order += 1
        r, ops = d["rect"], "".join(it[0] for it in d["items"])
        if d.get("type") == "fs" and ops == "c" * 8 and 3.0 < r.width < 3.6 and abs(r.width - r.height) < 0.05:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d.get("type") == "fs" and ops == "llll" and 3.0 < r.width < 3.6 and d.get("fill") == (1.0, 1.0, 1.0):
            diamonds.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d.get("type") == "fs" and ops == "l" and r.height == 0 and 1 < r.width < 2.5:
            yticks.append((r.x0, r.y0))
        elif d.get("type") == "fs" and ops == "l" and r.width == 0 and 1 < r.height < 2.5:
            xticks.append(r.x0)
        elif d.get("type") == "f" and ops == "llll" and 18 < r.width < 19.5:
            boxes.append({"x": (r.x0 + r.x1) / 2, "top": r.y0, "bottom": r.y1})
        elif d.get("type") == "s" and ops == "l" and r.height == 0 and 8 < r.width < 19.5:
            hlines.append({"x": (r.x0 + r.x1) / 2, "y": r.y0, "kind": "median" if r.width > 15 else "cap"})

    # y ticks with their numeric label (the word just left of the tick, at the same height)
    ticks = []
    for x, y in yticks:
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and x - 20 < w[2] < x + 1
               and re.fullmatch(r"\d+", w[4])]
        if lab:
            ticks.append((y, float(lab[0])))
    ticks.sort()
    ty = np.array([t[0] for t in ticks])
    tv = np.array([t[1] for t in ticks])
    b, a = np.polyfit(ty, tv, 1)
    print(f"Figure 6: {len(ticks)} y ticks ({tv.min():g}-{tv.max():g}), value = {a:.6f} + {b:.7f} * y_pt, "
          f"largest tick residual {np.abs(a + b * ty - tv).max():.6f} percentage points")

    xticks.sort()
    assert len(xticks) == len(METHODS), xticks

    spacing = float(np.mean(np.diff(xticks)))   # pt per category (one method)
    print(f"x axis: {len(xticks)} method ticks, {spacing:.4f} pt apart "
          f"(spread of the spacing {np.ptp(np.diff(xticks)):.4f} pt)")

    def method_of(x):
        return METHODS[int(np.argmin([abs(x - t) for t in xticks]))]

    rows = []
    count = {}
    for kind, items in (("dot", dots), ("mean marker", diamonds)):
        for d in sorted(items, key=lambda d: d["order"]):
            m = method_of(d["x"])
            count[(kind, m)] = count.get((kind, m), 0) + 1
            rows.append({"kind": kind, "method": m, "dot": count[(kind, m)], "draw_order": d["order"],
                         "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                         "F1-score (%)": f"{a + b * d['y']:.6f}",
                         "x offset (methods)": f"{(d['x'] - xticks[METHODS.index(m)]) / spacing:.7f}"})
    rows.sort(key=lambda r: (r["kind"] != "dot", METHODS.index(r["method"]), r["dot"]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "position_pt", "label"])
        for y, v in ticks:
            w.writerow(["y", f"{y:.4f}", f"{v:g}"])
        for x, m in zip(xticks, METHODS):
            w.writerow(["x", f"{x:.4f}", m])
    # box plot elements of each method, converted to F1-score: box edges (quartiles), median line,
    # whisker caps (lowest and highest)
    brow = []
    for m in METHODS:
        bx = [q for q in boxes if method_of(q["x"]) == m]
        med = [q["y"] for q in hlines if q["kind"] == "median" and method_of(q["x"]) == m]
        caps = sorted(q["y"] for q in hlines if q["kind"] == "cap" and method_of(q["x"]) == m)
        assert len(bx) == 1 and len(med) == 1 and len(caps) == 2, (m, bx, med, caps)
        v = lambda y: f"{a + b * y:.6f}"
        brow.append({"method": m, "q1": v(bx[0]["bottom"]), "median": v(med[0]), "q3": v(bx[0]["top"]),
                     "whisker_low": v(caps[1]), "whisker_high": v(caps[0])})
    with open(HERE / "boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(brow[0]))
        w.writeheader()
        w.writerows(brow)
    n = {m: count.get(("dot", m), 0) for m in METHODS}
    print(f"wrote {OUT.name}: {len(dots)} dots ({sorted(set(n.values()))} per method) and "
          f"{len(diamonds)} mean markers; wrote {AXES.name} and boxes.csv")


if __name__ == "__main__":
    main()
