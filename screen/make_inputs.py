"""Write the inputs of the independent rngdetect screens of Figure 6 (run from the repository root):

  screen/figure6_x_offsets.csv   the horizontal offset of every dot from its method's x tick (pt),
                                 in drawing order, one column with all 120 and one per method
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
NAME = "Foods-2026-PMC13857632-10.3390--foods15234223-cross-regional-f1-scores"
dots = [r for r in csv.DictReader(open(HERE / f"{NAME}.csv")) if r["kind"] == "dot"]
xt = {r["label"]: float(r["position_pt"]) for r in csv.DictReader(open(HERE / "axes.csv")) if r["axis"] == "x"}
dots.sort(key=lambda r: int(r["draw_order"]))
off = [round(float(r["x_pt"]) - xt[r["method"]], 4) for r in dots]
with open(HERE / "screen" / "figure6_x_offsets.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x_offset_all"])
    for v in off:
        w.writerow([f"{v:.4f}"])
print(len(off), "offsets written")
