"""Read the plotted points of Figure 12 (six Raspberry Pi boards) out of the PDF.

    pip install pdfplumber
    python experiments/extract_fig12.py path/to/1707.04491v4.pdf

The state axis is calibrated from the six starting values, which the caption gives.
"""
import sys
from pathlib import Path

import numpy as np
import pdfplumber

COLOURS = [(1, 0, 0), (.638672, .0778809, .179932), (0, 0, 1),
           (.48999, .179932, .560547), (0, .501953, 0), (0, .450928, .740234)]  # x1..x6
START = np.array([777, 168, 788, 242, 610, 899])
K_MAX = 30

page = pdfplumber.open(sys.argv[1]).pages[12]
curves = []
for agent, colour in enumerate(COLOURS):
    match = [c for c in page.curves
             if c["x0"] < 310 and 280 < c["top"] < 480 and len(c["pts"]) >= 14
             and np.allclose(c["stroking_color"], colour)]
    if len(match) != 1:
        sys.exit(f"expected one curve for agent {agent + 1}, found {len(match)}")
    curves.append(np.array(match[0]["pts"]))

first = np.array([c[0, 1] for c in curves])
slope, offset = np.polyfit(first, START, 1)
if abs(slope * first + offset - START).max() > 0.01:
    sys.exit("the starting points do not match the caption")
left, right = curves[0][0, 0], max(c[-1, 0] for c in curves)

states = np.empty((K_MAX + 1, 6))
for agent, points in enumerate(curves):
    k = (points[:, 0] - left) / (right - left) * K_MAX
    if abs(k - np.round(k)).max() > 0.02:
        sys.exit("line vertices do not fall on whole time steps")
    states[:, agent] = np.interp(np.arange(K_MAX + 1), np.round(k), slope * points[:, 1] + offset)

out = Path(__file__).resolve().parents[1] / "results" / "fig12_points.csv"
np.savetxt(out, np.c_[np.arange(K_MAX + 1), states], delimiter=",", comments="",
           header="k,x1,x2,x3,x4,x5,x6", fmt=["%d"] + ["%.4f"] * 6)
print("wrote", out)
