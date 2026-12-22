"""Compare the plain simulation with Figure 4 of Ruan 2019.

    python experiments/compare_fig4.py

Needs results/fig4_points.csv (see extract_fig4.py). Writes results/fig4_comparison.png
and results/fig4_step_check.csv.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from consensus import A_HIGH, A_LOW, EPS, RING, X0, simulate
from weight_check import best_fit, smallest_max_weight, step_matrix

SEED, RUNS, TOL = 0, 10_000, 2e-4
W_LOW, W_HIGH = A_LOW**2, A_HIGH**2  # range of a product of two factors
COLOURS = ["#D55E00", "#009E73", "#0072B2", "#7B3294"]
MARKERS = ["X", "o", "P", "s"]


def step_check(paper, steps=12):
    """For each step of Figure 4: does eq. 3 fit it with weights in the stated range?"""
    rows = []
    for k in range(steps):
        misfit, _ = best_fit(paper[k], paper[k + 1], RING, EPS, W_LOW, W_HIGH)
        biggest = smallest_max_weight(paper[k], paper[k + 1], RING, EPS, TOL)
        rows.append((k, misfit, biggest))
    return np.array(rows)


def make_figure(paper):
    ours, _ = simulate(seed=SEED)
    runs = np.array([simulate(seed=s)[0] for s in range(RUNS)])
    error = abs(runs - 3.75).max(axis=2)
    k = np.arange(31)
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.2, 6.2), layout="constrained")

    for ax, x, title in ((a, paper, "Paper, Figure 4 (points read from the PDF)"),
                         (b, ours, f"This simulation (seed {SEED})")):
        ax.axhline(3.75, color="0.35", ls="--", lw=1, label="Average, 3.75")
        for i in range(4):
            ax.plot(k, x[:, i], color=COLOURS[i], marker=MARKERS[i], ms=4, lw=1.2,
                    label=f"Agent {i + 1}")
        ax.set(title=title, xlabel="Time step", ylabel="State", xlim=(-0.6, 20.6),
               ylim=(-1.2, 9.2), xticks=range(0, 21, 5))
    a.legend(loc="upper right", ncols=1)

    lo, mid, hi = np.percentile(error, [5, 50, 95], axis=0)
    c.fill_between(k, lo, hi, color="0.82", lw=0, label=f"Middle 90% of {RUNS:,} runs")
    c.plot(k, mid, color="0.35", lw=1.4, label="Median run")
    c.plot(k, abs(paper - 3.75).max(axis=1), color=COLOURS[0], marker="o", ms=3.5,
           lw=1.2, label="Paper, Figure 4")
    c.set(yscale="log", title="The paper's run settles faster than most",
          xlabel="Time step", ylabel="Largest distance from 3.75",
          xlim=(-0.4, 14.6), ylim=(3e-4, 40), xticks=range(0, 15, 2))
    c.legend(loc="lower left")

    B = step_matrix(X0, RING, EPS)
    low = X0 + W_HIGH * np.minimum(B, 0).sum(axis=1)
    high = X0 + W_HIGH * np.maximum(B, 0).sum(axis=1)
    pos = np.arange(4)
    d.vlines(pos, low, high, color="0.75", lw=12, label="Reachable, positive weights")
    d.plot(pos, X0, ls="", marker="_", ms=15, mew=2, color="black", label="Start")
    d.plot(pos, paper[1], ls="", marker="D", ms=6, color=COLOURS[0],
           label="Paper after one step")
    for i in (0, 3):
        d.annotate(f"{paper[1, i]:.2f}", (pos[i], paper[1, i]), xytext=(9, 0),
                   textcoords="offset points", va="center")
    d.set(title="First step: agents 1 and 4 leave the range", ylabel="State",
          xticks=pos, xticklabels=[f"Agent {i + 1}" for i in pos],
          xlim=(-0.6, 3.75), ylim=(-1.6, 12.8), yticks=range(0, 13, 2))
    d.legend(loc="upper left")
    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    paper = np.loadtxt(ROOT / "results" / "fig4_points.csv", delimiter=",", skiprows=1)[:, 1:]
    np.savetxt(ROOT / "results" / "fig4_step_check.csv", step_check(paper), delimiter=",",
               comments="", fmt=["%d", "%.5f", "%.3f"],
               header="k,misfit_with_stated_range,smallest_possible_largest_weight")
    fig = make_figure(paper)
    fig.savefig(ROOT / "results" / "fig4_comparison.png", dpi=300)
