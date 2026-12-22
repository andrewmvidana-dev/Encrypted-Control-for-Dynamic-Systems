"""What does differential privacy cost in accuracy, and what does it buy?

    python experiments/privacy_noise.py

Alice, Eve, agent 3 and agent 4 sit in a chain, starting at 1, 2, 4, 8. Each adds noise
once to its starting state. Eve then runs the Theorem 4 attack.
Writes results/privacy_noise.csv and results/privacy_noise.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attacks import collect_view, theorem4_guess
from consensus import EPS, X0, draw_run
from consensus_quantized import Q_PAPER, simulate_quantized
from noise_consensus import average_error_std, noise_scale, simulate_noisy

CHAIN = [(0, 1), (1, 2), (2, 3)]
DELTA = 1.0  # ASSUMED: a change of 1 in a starting state must stay hidden
EPSILONS = [0.1, 0.3, 1.0, 3.0, 10.0]
RUNS, STEPS = 300, 200


def one_run(scale_b, seed):
    """Returns (error of the agreed average, error of Eve's guess of Alice's start)."""
    _, noisy = simulate_noisy(scale_b, edges=CHAIN, steps=0, seed=seed)
    states, replies = simulate_quantized(x0=noisy, edges=CHAIN, steps=STEPS, seed=seed)
    view = collect_view(states, draw_run(seed, STEPS, len(CHAIN)), replies, CHAIN,
                        1, 0, Q_PAPER, EPS)
    return abs(states[-1] - X0.mean()).max(), abs(theorem4_guess(view)[-1] - X0[0])


def make_figure(average_error, spy_error):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    eps = np.array(EPSILONS)
    low, mid, high = np.percentile(average_error, [5, 50, 95], axis=1)
    a.fill_between(eps, low, high, color="0.82", lw=0, label=f"Middle 90% of {RUNS} runs")
    a.plot(eps, mid, color="#D55E00", marker="o", ms=4, lw=1.2, label="Median error")
    a.plot(eps, average_error_std(DELTA / eps, 4), color="black", ls="--", lw=1,
           label="Theory, standard deviation")
    a.set(xscale="log", yscale="log", xlabel="Privacy level epsilon (smaller is more private)",
          ylabel="Error in the agreed average", title="More privacy costs accuracy",
          ylim=(1e-3, 500))
    a.legend(loc="upper right")

    x = DELTA / eps
    b.plot(x, np.median(spy_error, axis=1), color="#0072B2", marker="s", ms=4, lw=1.2,
           label="Eve's guess of Alice's start")
    b.plot(x, np.median(average_error, axis=1), color="#D55E00", marker="o", ms=4, lw=1.2,
           label="Agreed average")
    b.set(xscale="log", yscale="log", xlabel="Noise scale b", ylabel="Median error",
          title="The same noise blurs both", ylim=(1e-2, 60))
    b.legend(loc="upper left")
    for ax, letter in zip((a, b), "ab"):
        ax.text(-0.13, 1.03, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", ha="left", va="bottom")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    results = np.array([[one_run(noise_scale(DELTA, e), s) for s in range(RUNS)]
                        for e in EPSILONS])
    average_error, spy_error = results[..., 0], results[..., 1]
    quiet = np.array([one_run(0, s) for s in range(RUNS)])
    with open(ROOT / "results" / "privacy_noise.csv", "w") as f:
        f.write("epsilon,noise_scale,median_average_error,p95_average_error,"
                "theory_std,median_spy_error\n")
        f.write(f"no noise,0,{np.median(quiet[:, 0]):.6f},{np.percentile(quiet[:, 0], 95):.6f},"
                f"0,{np.median(quiet[:, 1]):.6f}\n")
        for e, avg, spy in zip(EPSILONS, average_error, spy_error):
            b = noise_scale(DELTA, e)
            f.write(f"{e},{b:.3f},{np.median(avg):.4f},{np.percentile(avg, 95):.4f},"
                    f"{average_error_std(b, 4):.4f},{np.median(spy):.4f}\n")
    make_figure(average_error, spy_error).savefig(ROOT / "results" / "privacy_noise.png", dpi=300)
