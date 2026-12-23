"""The six-board case: which ring fits Figure 12, and do our versions reach 580.67?

    python experiments/six_agents.py

Needs results/fig12_points.csv (see extract_fig12.py). Writes
results/fig12_ring_check.csv, results/fig12_step_check.csv and results/fig12_comparison.png.
"""
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from consensus import BOARD_RING, BOARD_X0, EPS, simulate
from consensus_quantized import simulate_quantized
from weight_check import best_fit, smallest_max_weight

COLOURS = ["#D55E00", "#009E73", "#0072B2", "#7B3294", "#B8860B", "#444444"]
MARKERS = ["X", "o", "P", "v", "D", "s"]
FIT_STEPS = range(1, 16)  # after step 15 the states are too close together to test


def ring_check(paper):
    """Worst misfit of eq. 3 for each of the 60 rings, with any positive weights.

    Step 0 is left out, because its weights may be negative and then every ring fits.
    The size of the weights is left free, so the unknown step size does not matter.
    """
    rows = []
    for rest in itertools.permutations(range(1, 6)):
        if rest[0] > rest[-1]:
            continue  # the same ring, read backwards
        order = (0,) + rest
        edges = [(order[i], order[(i + 1) % 6]) for i in range(6)]
        worst = max(best_fit(paper[k], paper[k + 1], edges, EPS, 0, None)[0]
                    for k in FIT_STEPS)
        rows.append((worst, "-".join(str(a + 1) for a in order)))
    return sorted(rows)


def make_figure(paper, ours):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", sharey=True)
    k = np.arange(31)
    titles = ("Paper, Figure 12 (points read from the PDF)", "Whole-number version (seed 0)")
    for ax, x, title, letter in zip(axes, (paper, ours), titles, "ab"):
        ax.axhline(BOARD_X0.mean(), color="0.35", ls="--", lw=1, label="Average, 580.67")
        for i in range(6):
            ax.plot(k, x[:, i], color=COLOURS[i], marker=MARKERS[i], ms=3.5, lw=1.1,
                    label=f"Agent {i + 1}")
        ax.set(title=title, xlabel="Time step", xlim=(-0.6, 30.6))
        ax.text(-0.1, 1.03, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    axes[0].set(ylabel="State", ylim=(50, 1000))
    axes[0].legend(loc="lower right", ncols=2)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    paper = np.loadtxt(ROOT / "results" / "fig12_points.csv", delimiter=",", skiprows=1)[:, 1:]
    with open(ROOT / "results" / "fig12_ring_check.csv", "w") as f:
        f.write("ring_order,worst_misfit\n")
        for worst, name in ring_check(paper):
            f.write(f"{name},{worst:.4f}\n")

    # The paper's rule keeps every factor below 1 / sqrt(eps * most neighbours), so
    # eps * weight must stay below 1 / 2 for a ring, whatever eps is.
    with open(ROOT / "results" / "fig12_step_check.csv", "w") as f:
        f.write("k,smallest_possible_largest_eps_times_weight,rule_limit\n")
        for k in range(16):
            need = EPS * smallest_max_weight(paper[k], paper[k + 1], BOARD_RING, EPS, tol=0.01)
            f.write(f"{k},{need:.3f},0.5\n")

    ours, _ = simulate_quantized(x0=BOARD_X0, edges=BOARD_RING)
    make_figure(paper, ours).savefig(ROOT / "results" / "fig12_comparison.png", dpi=300)

    average = BOARD_X0.mean()
    error = np.array([abs(simulate(x0=BOARD_X0, edges=BOARD_RING, steps=60, seed=s)[0] - average)
                      .max(axis=1) for s in range(1000)])
    print("largest distance from the average at step 13:")
    print(f"  paper {abs(paper[13] - average).max():.1f}, our median {np.median(error[:, 13]):.1f}, "
          f"share of our runs at least as close {np.mean(error[:, 13] <= abs(paper[13] - average).max()):.3f}")
