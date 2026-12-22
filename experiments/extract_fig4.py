"""Read the plotted points of Figure 4 out of the paper's PDF.

    pip install pdfplumber
    python experiments/extract_fig4.py path/to/1707.04491v4.pdf

Figure 4 is vector art, so the line vertices carry the plotted values. The PDF drops
vertices that lie on a straight line between neighbours; those are interpolated back.
"""
import sys
from pathlib import Path
import numpy as np
import pdfplumber

COLOURS = [(1, 0, 0), (0, .501953, 0), (0, 0, 1), (0, .450928, .740234)]  # x1..x4
LEFT, RIGHT, TOP, BOTTOM = 345.485, 544.691, 70.381, 226.9  # axes box, PDF points
K_MAX, Y_MIN, Y_MAX = 30, -2.0, 10.0

page = pdfplumber.open(sys.argv[1]).pages[9]
states = np.empty((K_MAX + 1, 4))
for agent, colour in enumerate(COLOURS):
    match = [c for c in page.curves
             if c["x0"] > 300 and c["top"] < 270 and len(c["pts"]) >= 16
             and np.allclose(c["stroking_color"], colour)]
    if len(match) != 1:
        sys.exit(f"expected one curve for agent {agent + 1}, found {len(match)}")
    px, py = np.array(match[0]["pts"]).T
    k = (px - LEFT) / (RIGHT - LEFT) * K_MAX
    y = Y_MIN + (BOTTOM - py) / (BOTTOM - TOP) * (Y_MAX - Y_MIN)
    if abs(k - np.round(k)).max() > 0.01:
        sys.exit("line vertices do not fall on whole time steps")
    states[:, agent] = np.interp(np.arange(K_MAX + 1), np.round(k), y)

out = Path(__file__).resolve().parents[1] / "results" / "fig4_points.csv"
np.savetxt(out, np.c_[np.arange(K_MAX + 1), states], delimiter=",", comments="",
           header="k,x1,x2,x3,x4", fmt=["%d"] + ["%.5f"] * 4)
print("wrote", out)
