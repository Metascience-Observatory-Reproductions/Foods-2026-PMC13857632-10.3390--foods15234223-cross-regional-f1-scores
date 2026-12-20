"""Supporting observations for Figure 6 (needs numpy and scipy; reads the CSVs written by
extract_figure_points.py, and the replay kit's published_values.csv if present).

Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

from replay import DATA, N_DOTS, TABLE8_F1, TOL_X, TOL_Y, generate

HERE = Path(__file__).resolve().parent
ROWS = list(csv.DictReader(open(DATA, encoding="utf-8")))
DOTS = sorted((r for r in ROWS if r["kind"] == "dot"), key=lambda r: int(r["draw_order"]))
MEANS = {r["method"]: float(r["F1-score (%)"]) for r in ROWS if r["kind"] == "mean marker"}
BOXES = {r["method"]: {k: float(v) for k, v in r.items() if k != "method"}
         for r in csv.DictReader(open(HERE / "boxes.csv", encoding="utf-8"))}
AXES = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
ORDER = [m for m, _, _ in TABLE8_F1]
Y = {m: np.array([float(r["F1-score (%)"]) for r in DOTS if r["method"] == m]) for m in ORDER}
X = np.array([float(r["x offset (methods)"]) for r in DOTS])
T = stats.t.ppf(0.975, 4)


def section(n, title):
    print(f"\n{n}. {title}")


# 1 ------------------------------------------------------------------------------------------
section(1, "Reading the PDF")
yt = [(float(a["position_pt"]), float(a["label"])) for a in AXES if a["axis"] == "y"]
xt = [float(a["position_pt"]) for a in AXES if a["axis"] == "x"]
b, a = np.polyfit([p for p, _ in yt], [v for _, v in yt], 1)
res = max(abs(a + b * p - v) for p, v in yt)
print(f"   {len(DOTS)} dots ({N_DOTS} per method) and {len(MEANS)} mean markers read from Figure 6 (page 22).")
print(f"   y axis: {len(yt)} ticks 60-90, {1 / -b:.4f} pt per F1 point, largest tick residual {res:.1e} F1 points.")
print(f"   x axis: {len(xt)} method ticks {np.mean(np.diff(xt)):.4f} pt apart (spread {np.ptp(np.diff(xt)):.1e} pt).")
print("   The dots are drawn method by method in axis order (drawing order = method, then dot).")

# 2 ------------------------------------------------------------------------------------------
section(2, "Unconstrained fit of each method's 12 dots to its 12 draws of the seed-42 normal stream")
rs = np.random.RandomState(42)
z = rs.standard_normal(120)
print(f"   {'method':24s} {'intercept':>10s} {'Table 8 mean':>12s} {'slope':>9s} {'Table 8 CI':>10s} {'slope / CI':>10s}")
ratios = []
for k, (m, mean, ci) in enumerate(TABLE8_F1):
    s, i = np.polyfit(z[12 * k:12 * k + 12], Y[m], 1)
    ratios.append(s / ci)
    print(f"   {m:24s} {i:10.5f} {mean:12.1f} {s:9.5f} {ci:10.1f} {s / ci:10.6f}")
print(f"   slope / CI ranges {min(ratios):.6f}-{max(ratios):.6f}; sqrt(5) / t(0.975, 4) = {np.sqrt(5) / T:.6f} "
      f"(t = {T:.10f}).")
print("   So each method's dots have the Table 8 F1 mean as centre and, as SD, the SD that turns the printed")
print("   95% CI back into a sample SD for n = 5 (CI = t(0.975, 4) * SD / sqrt(5)).")

# 3 ------------------------------------------------------------------------------------------
section(3, "Other ways of turning the CI into an SD")
for label, k in [("t = 2.7764451 (scipy)", np.sqrt(5) / T), ("t rounded to 2.776", np.sqrt(5) / 2.776),
                 ("t rounded to 2.78", np.sqrt(5) / 2.78), ("z = 1.96, n = 5", np.sqrt(5) / 1.96),
                 ("SD = CI", 1.0), ("SD = CI / 1.96", 1 / 1.96)]:
    worst = max(np.abs(Y[m] - (mean + ci * k * z[12 * j:12 * j + 12])).max() for j, (m, mean, ci) in enumerate(TABLE8_F1))
    n_ok = sum(int((np.abs(Y[m] - (mean + ci * k * z[12 * j:12 * j + 12])) <= TOL_Y).sum())
               for j, (m, mean, ci) in enumerate(TABLE8_F1))
    print(f"   {label:24s} largest |published - generated| = {worst:.1e}; {n_ok:3d} of 120 within {TOL_Y}")

# 4 ------------------------------------------------------------------------------------------
section(4, "Controls: other stream positions and seeds")
long = np.random.RandomState(42).standard_normal(3120)
best_pos = 0
for start in range(1, 3001):
    n_ok = 0
    for j, (m, mean, ci) in enumerate(TABLE8_F1):
        g = mean + ci * np.sqrt(5) / T * long[start + 12 * j:start + 12 * j + 12]
        n_ok += int((np.abs(Y[m] - g) <= TOL_Y).sum())
    best_pos = max(best_pos, n_ok)
best_seed = 0
for seed in range(0, 1001):
    if seed == 42:
        continue
    zz = np.random.RandomState(seed).standard_normal(120)
    n_ok = sum(int((np.abs(Y[m] - (mean + ci * np.sqrt(5) / T * zz[12 * j:12 * j + 12])) <= TOL_Y).sum())
               for j, (m, mean, ci) in enumerate(TABLE8_F1))
    best_seed = max(best_seed, n_ok)
print(f"   F1-score: seed 42 from position 0 reproduces 120 of 120. Starting at any of positions 1-3000")
print(f"   instead, at most {best_pos} of 120; any other seed 0-1000 from position 0, at most {best_seed} of 120.")
best_j = 0
for seed in range(0, 1001):
    if seed == 123:
        continue
    u = np.random.RandomState(seed).uniform(-0.16, 0.16, 120)
    best_j = max(best_j, int((np.abs(X - u) <= TOL_X).sum()))
_, jit = generate()
print(f"   Jitter: seed 123 reproduces {int((np.abs(X - jit) <= TOL_X).sum())} of 120 offsets; any other seed 0-1000, "
      f"at most {best_j}.")
print(f"   Offsets range {X.min():.4f} to {X.max():.4f} methods (uniform(-0.16, 0.16)).")

# 5 ------------------------------------------------------------------------------------------
section(5, "The boxes and mean markers are drawn from the same 12 dots")
wm = max(abs(MEANS[m] - Y[m].mean()) for m in ORDER)
print(f"   Mean marker (white diamond) vs mean of the 12 dots: largest difference {wm:.1e} F1 points (10 methods).")
wq = 0.0
fl = {}
for m in ORDER:
    q1, med, q3 = np.percentile(Y[m], [25, 50, 75])
    wq = max(wq, abs(q1 - BOXES[m]["q1"]), abs(med - BOXES[m]["median"]), abs(q3 - BOXES[m]["q3"]))
    iqr = q3 - q1
    inside = Y[m][(Y[m] >= q1 - 1.5 * iqr) & (Y[m] <= q3 + 1.5 * iqr)]
    wq = max(wq, abs(inside.min() - BOXES[m]["whisker_low"]), abs(inside.max() - BOXES[m]["whisker_high"]))
    if len(inside) < N_DOTS:
        fl[m] = sorted(round(float(v), 3) for v in Y[m] if v not in inside)
print(f"   Box edges (25th/75th percentile), median and whisker ends (furthest dot within 1.5 IQR) vs the 12 dots:")
print(f"   largest difference {wq:.1e} F1 points (10 methods x 5 elements).")
print(f"   Dots beyond the whiskers (the figure draws no separate outlier markers): "
      + "; ".join(f"{m} {v}" for m, v in fl.items()))

# 6 ------------------------------------------------------------------------------------------
section(6, "The 12 dots compared with Table 8 (\"mean +/- 95% confidence interval over five runs\")")
print(f"   {'method':24s} {'Table 8':>11s} {'dots: n':>8s} {'mean':>8s} {'SD':>6s} {'95% CI (n=12)':>14s}")
for m, mean, ci in TABLE8_F1:
    v = Y[m]
    sd = v.std(ddof=1)
    print(f"   {m:24s} {mean:5.1f} +/- {ci:.1f} {len(v):8d} {v.mean():8.3f} {sd:6.3f} {stats.t.ppf(0.975, 11) * sd / np.sqrt(12):14.3f}")
diff = [Y[m].mean() - mean for m, mean, _ in TABLE8_F1]
print(f"   Each box has 12 dots, not five. The dot means differ from the Table 8 means by {min(diff):+.3f} to {max(diff):+.3f}")
print(f"   F1 points. Twelve dots per method cannot be the five runs that Table 8 summarises.")

# 7 ------------------------------------------------------------------------------------------
section(7, "The screen's replay kit")
kit = HERE / "rngdetect_replay_kit" / "published_values.csv"
if kit.exists():
    kv = [float(r["published"]) for r in csv.DictReader(open(kit, encoding="utf-8"))]
    ypt = np.array([float(r["y_pt"]) for r in DOTS])
    found = sum(np.abs(ypt - v).min() < 1e-4 for v in kv)
    print(f"   {found} of the kit's {len(kv)} values (PDF y coordinates, pt) are among the {len(DOTS)} y coordinates")
    print(f"   read here (within 1e-4 pt).")
else:
    print("   rngdetect_replay_kit/published_values.csv not present; skipped.")
