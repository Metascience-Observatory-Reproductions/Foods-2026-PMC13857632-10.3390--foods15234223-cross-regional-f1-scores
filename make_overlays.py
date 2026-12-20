"""Overlay the generated values on Figure 6 of the article PDF.

Left: the figure as published. Right: the same figure with
  - every dot that replay.py reproduces (both coordinates) circled in red,
  - the generated dot as a black cross: x = method tick + seed-123 uniform jitter, y = the seed-42
    normal draw, both converted to PDF coordinates with the figure's own tick marks (axes.csv),
  - dots that are not reproduced circled in grey (there are none in this figure),
  - each method labelled with its stream positions and constants.

Writes overlays/figure_6_overlay.png. Needs PyMuPDF, NumPy and matplotlib, and the article PDF in
sources/. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import T_975_4, TABLE8_F1, N_DOTS, TOL_X, TOL_Y  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--foods15234223.pdf"
DOTS = HERE / "Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
PAGE = 22


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    axes_rows = list(csv.DictReader(open(HERE / "axes.csv")))
    yt = [(float(r["position_pt"]), float(r["label"])) for r in axes_rows if r["axis"] == "y"]
    xt = {r["label"]: float(r["position_pt"]) for r in axes_rows if r["axis"] == "x"}
    spacing = float(np.mean(np.diff(sorted(xt.values()))))
    b, a = np.polyfit([v for _, v in yt], [p for p, _ in yt], 1)     # y_pt = a + b * value (ticks only)

    comp = {(r["method"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    d = []
    for r in csv.DictReader(open(DOTS)):
        if r["kind"] != "dot":
            continue
        c = comp.get((r["method"], r["dot"]))
        rec = {"method": r["method"], "x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": False}
        if c is not None:
            dy = float(c["F1-score (%)_published"]) - float(c["F1-score (%)_generated"])
            dx = float(c["x offset (methods)_published"]) - float(c["x offset (methods)_generated"])
            rec["ok"] = abs(dy) <= TOL_Y and abs(dx) <= TOL_X
            rec["dy"] = abs(dy)
            rec["x_gen"] = xt[r["method"]] + float(c["x offset (methods)_generated"]) * spacing
            rec["y_gen"] = a + b * float(c["F1-score (%)_generated"])
        d.append(rec)

    page = fitz.open(PDF)[PAGE - 1]
    clip = fitz.Rect(160, 85, 560, 290)          # Figure 6: plot frame, axis labels and method names
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    sim = [r for r in d if r["ok"]]
    other = [r for r in d if not r["ok"]]

    w_in = 7.5
    h_in = 7.5 * clip.height / clip.width + 0.9
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=200)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 6 as published", fontsize=11)
    axes[1].set_title(f"Figure 6: {len(sim)} of {len(d)} dots reproduced by np.random.seed(42); normal()\n"
                      f"(F1-score) and np.random.seed(123); uniform(-0.16, 0.16) (sideways position)", fontsize=10)
    ax = axes[1]
    if other:
        ax.scatter([r["x"] for r in other], [r["y"] for r in other], s=18, facecolors="none",
                   edgecolors="0.55", linewidths=0.6)
    ax.scatter([r["x"] for r in sim], [r["y"] for r in sim], s=18, facecolors="none", edgecolors="#d62728",
               linewidths=0.6)
    ax.scatter([r["x_gen"] for r in sim], [r["y_gen"] for r in sim], s=7, marker="+", color="black",
               linewidths=0.45)
    for k, (m, mean, ci) in enumerate(TABLE8_F1):
        col = [r for r in sim if r["method"] == m]
        if not col:
            continue
        label = f"draws {N_DOTS * k}-{N_DOTS * k + N_DOTS - 1}\n{mean:g} + {ci * np.sqrt(5) / T_975_4:.3f} z"
        ax.annotate(label, (xt[m], max(r["y"] for r in col) + 5), ha="center", va="top", fontsize=4.3,
                    color="#d62728",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#d62728", lw=0.3, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated dot (Table 8 mean + SD z; tick + jitter)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.055, f"max |published - generated| in this figure: {max(r['dy'] for r in sim):.1e} F1 points "
             f"(SD = Table 8 95% CI x sqrt(5) / t(0.975, 4))", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.03)
    fig.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
