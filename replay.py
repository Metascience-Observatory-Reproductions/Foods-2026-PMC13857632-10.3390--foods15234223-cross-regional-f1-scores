"""Regenerate the 120 dots of Figure 6 (both coordinates) with NumPy's legacy seeded generator.

Paper: Chen Y, et al. "Cross-Regional Food Spoilage Monitoring with Weakly Supervised Learning from
Images and Environmental Sensors". Foods 15(23), 4223 (2026). https://doi.org/10.3390/foods15234223

The dots are read from the vector graphics of the article PDF by extract_figure_points.py and
written to the CSV next to this script (F1-score in %, and the sideways offset from the method's
x tick in category units). This script regenerates them with NumPy only:

    np.random.seed(42)
    for each method, in the order of the x axis:
        F1 dots = np.random.normal(mean, ci * sqrt(5) / t, 12)
    np.random.seed(123)
    sideways offsets of the 120 dots, in drawing order = np.random.uniform(-0.16, 0.16, 120)

where mean and ci are the method's "F1-Score (%)" in Table 8 (mean +/- 95% confidence interval
"over five runs") and t = 2.7764451051977987 is the 97.5% quantile of Student's t with 4 degrees
of freedom (scipy.stats.t.ppf(0.975, 4)), so ci * sqrt(5) / t is the SD that gives that CI for
n = 5.

A dot position in a PDF has no printed digits. The figure's coordinates are stored to 0.001 pt,
which is 0.000205 F1 points on the y axis and 0.000028 methods on the x axis. The comparison
uses half of that step as the tolerance: TOL_Y = 0.0001 F1 points and TOL_X = 0.000014 methods.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores.csv"
TOL_Y = 0.0001       # F1 points: half of 0.001 pt (0.000205 F1 points)
TOL_X = 0.000014     # methods: half of 0.001 pt (0.001 / 35.958 = 0.000028 methods)

T_975_4 = 2.7764451051977987   # scipy.stats.t.ppf(0.975, 4)
# Table 8, column "F1-Score (%)": mean and 95% confidence interval, in the order of Figure 6's x axis
TABLE8_F1 = [
    ("LBP+SVM", 62.1, 1.3),
    ("ResNet-50", 73.2, 0.9),
    ("EfficientNet-B0", 75.2, 0.8),
    ("ViT-B/16", 76.9, 0.8),
    ("BiLSTM", 75.9, 0.8),
    ("Temporal Transformer", 78.2, 0.7),
    ("Concat+MLP", 81.5, 0.6),
    ("Cross-Attention Fusion", 85.0, 0.5),
    ("DANN-based Multimodal", 85.9, 0.5),
    ("Proposed Method", 89.2, 0.4),
]
N_DOTS = 12


def generate():
    """Return {method: 12 F1 values} and the 120 sideways offsets, as the recipe draws them."""
    np.random.seed(42)
    f1 = {}
    for method, mean, ci in TABLE8_F1:
        sd = ci * np.sqrt(5) / T_975_4
        f1[method] = np.random.normal(mean, sd, N_DOTS)
    np.random.seed(123)
    jitter = np.random.uniform(-0.16, 0.16, N_DOTS * len(TABLE8_F1))
    return f1, jitter


def fmt(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    f1, jitter = generate()
    dots = [r for r in csv.DictReader(open(DATA, encoding="utf-8")) if r["kind"] == "dot"]
    dots.sort(key=lambda r: int(r["draw_order"]))
    assert len(dots) == N_DOTS * len(TABLE8_F1), len(dots)
    order = [m for m, _, _ in TABLE8_F1]
    out, n_y, n_x, worst_y, worst_x = [], 0, 0, 0.0, 0.0
    per_method = {}
    for k, r in enumerate(dots):            # k = position in drawing order = jitter draw
        m, i = r["method"], int(r["dot"]) - 1
        assert order.index(m) * N_DOTS + i == k, "dots are drawn method by method, in axis order"
        py, gy = float(r["F1-score (%)"]), float(f1[m][i])
        px, gx = float(r["x offset (methods)"]), float(jitter[k])
        dy, dx = py - gy, px - gx
        ok_y, ok_x = abs(dy) <= TOL_Y, abs(dx) <= TOL_X
        n_y += ok_y
        n_x += ok_x
        per_method[m] = per_method.get(m, 0) + (ok_y and ok_x)
        worst_y, worst_x = max(worst_y, abs(dy)), max(worst_x, abs(dx))
        out.append({"method": m, "dot": r["dot"], "draw_order": r["draw_order"],
                    "f1_stream_position": order.index(m) * N_DOTS + i, "jitter_stream_position": k,
                    "y_pt": r["y_pt"], "x_pt": r["x_pt"],
                    "F1-score (%)_published": r["F1-score (%)"], "F1-score (%)_generated": repr(gy),
                    "F1-score (%)_diff": fmt(dy),
                    "x offset (methods)_published": r["x offset (methods)"], "x offset (methods)_generated": repr(gx),
                    "x offset (methods)_diff": fmt(dx)})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for m in order:
        print(f"{m:24s} {per_method[m]:2d} of {N_DOTS} dots reproduced on both axes")
    print(f"F1-score (y): {n_y} of {len(dots)} within {TOL_Y} F1 points; largest |published - generated| = {worst_y:.1e}")
    print(f"sideways offset (x): {n_x} of {len(dots)} within {TOL_X} methods; largest |published - generated| = {worst_x:.1e}")
    total = n_y + n_x
    print(f"\n{total} of {2 * len(dots)} Figure 6 dot coordinates reproduced by np.random.seed(42) normal() "
          f"(F1-score) and np.random.seed(123) uniform() (jitter)")
    sys.exit(0 if total == 2 * len(dots) else 1)


if __name__ == "__main__":
    main()
