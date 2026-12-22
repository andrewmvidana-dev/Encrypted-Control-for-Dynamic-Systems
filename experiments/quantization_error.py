"""How far does rounding to whole numbers move the result?

    python experiments/quantization_error.py

Runs the plain and whole-number versions with the same random factors, for several
scales Q. Writes results/quantization_error.csv and results/quantization_error.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from consensus import RING, draw_run, simulate
from consensus_quantized import Q_PAPER, error_bound, simulate_quantized

SCALES = [10**p for p in range(1, 9)]
RUNS, STEPS = 200, 30


def measure():
    """Largest error over agents, shape (scales, runs, steps+1), and the proven limit."""
    error = np.empty((len(SCALES), RUNS, STEPS + 1))
    limit = np.empty_like(error)
    for seed in range(RUNS):
        plain, _ = simulate(seed=seed, steps=STEPS)
        factors = draw_run(seed, STEPS, len(RING))
        for s, scale in enumerate(SCALES):
            rounded, _ = simulate_quantized(seed=seed, steps=STEPS, scale=scale)
            error[s, seed] = abs(rounded - plain).max(axis=1)
            limit[s, seed] = error_bound(plain, RING, factors, scale)
    return error, limit


def make_figure(error, limit):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    a.plot(SCALES, limit.max(axis=(1, 2)), color="0.35", ls="--", lw=1.2,
           label="Proven limit, largest of all runs")
    a.plot(SCALES, error.max(axis=(1, 2)), color="#D55E00", marker="o", ms=4, lw=1.2,
           label="Largest error seen")
    a.set(xscale="log", yscale="log", xlabel="Scale Q", ylabel="Error in state",
          title="Ten times the scale, a tenth of the error", ylim=(1e-9, 1e3),
          xticks=SCALES[::2])
    a.legend(loc="lower left")

    s = SCALES.index(Q_PAPER)
    k = np.arange(STEPS + 1)
    b.plot(k[1:], limit[s, :, 1:].max(axis=0), color="0.35", ls="--", lw=1.2,
           label="Proven limit, largest of all runs")
    b.plot(k[1:], error[s, :, 1:].max(axis=0), color="#D55E00", marker="o", ms=3, lw=1.2,
           label="Largest error seen")
    b.plot(k[1:], np.median(error[s, :, 1:], axis=0), color="#0072B2", marker="s", ms=3,
           lw=1.2, label="Median error")
    b.set(yscale="log", xlabel="Time step", ylabel="Error in state",
          title="At the paper's scale, Q = 100,000", ylim=(1e-7, 2e-2))
    b.legend(loc="upper right")
    for ax, letter in zip((a, b), "ab"):
        ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    error, limit = measure()
    rows = [(q, e.max(), np.median(e.max(axis=1)), e[:, -1].max(), l.max())
            for q, e, l in zip(SCALES, error, limit)]
    np.savetxt(ROOT / "results" / "quantization_error.csv", rows, delimiter=",",
               comments="", fmt=["%d"] + ["%.3e"] * 4,
               header="scale,largest_error,median_run_error,largest_error_at_step_30,proven_limit")
    make_figure(error, limit).savefig(ROOT / "results" / "quantization_error.png", dpi=300)
