"""How well does the Theorem 4 spy guess Alice's starting state?

    python experiments/theorem4_attack.py

Uses the whole-number version, which unlocks the same messages as the encrypted one.
Writes results/theorem4_attack.csv and results/theorem4_attack.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attacks import collect_view, theorem4_guess
from consensus import EPS, RING, X0, draw_run
from consensus_quantized import Q_PAPER, simulate_quantized

ALICE, EVE = 0, 1
NETWORKS = {"only": [(0, 1), (1, 2), (2, 3)],  # Alice - Eve - 3 - 4
            "second": RING}  # Alice also has agent 4
RUNS, STEPS = 200, 200


def measure():
    """Eve's guesses, shape (runs, steps+1), for each network."""
    out = {}
    for name, edges in NETWORKS.items():
        guesses = []
        for seed in range(RUNS):
            states, replies = simulate_quantized(edges=edges, steps=STEPS, seed=seed)
            view = collect_view(states, draw_run(seed, STEPS, len(edges)), replies, edges,
                                EVE, ALICE, Q_PAPER, EPS)
            guesses.append(theorem4_guess(view))
        out[name] = np.array(guesses)
    return out


def make_figure(guesses):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained", sharey=True)
    titles = ("Eve is Alice's only neighbor", "Alice has a second neighbor")
    k = np.arange(STEPS + 1)
    for ax, name, title, letter in zip(axes, NETWORKS, titles, "ab"):
        low, mid, high = np.percentile(guesses[name], [5, 50, 95], axis=0)
        ax.fill_between(k, low, high, color="0.82", lw=0, label=f"Middle 90% of {RUNS} runs")
        ax.plot(k, mid, color="#D55E00", lw=1.6, label="Median guess")
        ax.axhline(X0[ALICE], color="black", ls="--", lw=1, label="Alice's true start, 1")
        ax.set(title=title, xlabel="Steps Eve has watched", xlim=(0, 60))
        ax.text(-0.1, 1.03, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    axes[0].set(ylabel="Eve's guess of Alice's start", ylim=(0, 6))
    axes[0].legend(loc="upper right")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    guesses = measure()
    rows = []
    for name in NETWORKS:
        error = abs(guesses[name] - X0[ALICE])
        for k in (0, 10, 20, 50, 100, 200):
            rows.append((name, k, np.median(error[:, k]), error[:, k].max()))
    with open(ROOT / "results" / "theorem4_attack.csv", "w") as f:
        f.write("eve_is,steps,median_error,largest_error\n")
        for name, k, median, worst in rows:
            f.write(f"{name}_neighbor,{k},{median:.6f},{worst:.6f}\n")
    make_figure(guesses).savefig(ROOT / "results" / "theorem4_attack.png", dpi=300)
