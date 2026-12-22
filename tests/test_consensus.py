from pathlib import Path

import numpy as np
import pytest

from consensus import A_HIGH, A_LOW, EPS, RING, X0, draw_factors, simulate, update
from weight_check import best_fit, weight_ranges

ROOT = Path(__file__).resolve().parents[1]
FIG4 = np.loadtxt(ROOT / "results" / "fig4_points.csv", delimiter=",", skiprows=1)[:, 1:]


@pytest.mark.parametrize("step0", ["signed", "positive"])
def test_average_is_kept_and_reached(step0):
    for seed in range(200):
        x, _ = simulate(steps=200, seed=seed, step0=step0)
        assert np.allclose(x.mean(axis=1), 3.75, atol=1e-12)
        assert np.allclose(x[-1], 3.75, atol=1e-6)


def test_worked_example():
    """x1=1, x2=2, secrets 0.5 and 0.4: the weighted differences are +0.2 and -0.2."""
    assert np.allclose(update([1, 2], [(0, 1)], [0.5 * 0.4], eps=1), [1.2, 1.8])


def test_factor_ranges():
    rng = np.random.default_rng(0)
    later = draw_factors(rng, 1, 100_000)
    assert later.min() >= A_LOW and later.max() <= A_HIGH
    assert draw_factors(rng, 0, 100_000).min() < 0
    assert draw_factors(rng, 0, 100_000, "positive").min() >= A_LOW


def test_positive_weights_never_push_agent_1_down():
    for seed in range(2000):
        x, _ = simulate(steps=1, seed=seed, step0="positive")
        assert x[1, 0] >= 1 and x[1, 3] <= 8


def test_figure4_step0_needs_a_negative_weight():
    all_positive, _ = best_fit(FIG4[0], FIG4[1], RING, EPS, 0, None)
    signed, _ = best_fit(FIG4[0], FIG4[1], RING, EPS, -1, 1)
    assert all_positive > 1.5
    assert signed < 1e-3
    link_41 = weight_ranges(FIG4[0], FIG4[1], RING, EPS, -1, 1, tol=2e-4)[3]
    assert link_41[1] < 0


def theorem3_alternative(xA, xB, xE, w, xA_alt, eps):
    """Eqs. 25 and 26. w holds the six step-0 factors, keyed 'AB' for a_{A->B}."""
    xB_alt = xA + xB - xA_alt
    v = dict(w)
    v["AE"] = w["AE"] * (xE - xA) / (xE - xA_alt)
    v["BE"] = w["BE"] * (xE - xB) / (xE - xB_alt)
    v["BA"] = w["BA"] * (xB - xA) / (xB_alt - xA_alt)
    v["AB"] = (xA - xA_alt) / (eps * w["BA"] * (xB - xA)) + w["AB"]
    return xB_alt, v


def eve_view_and_next(xA, xB, xE, w, eps):
    seen = (w["AE"] * (xA - xE), w["BE"] * (xB - xE))
    prod = [w["AB"] * w["BA"], w["AE"] * w["EA"], w["BE"] * w["EB"]]
    return seen, update([xA, xB, xE], [(0, 1), (0, 2), (1, 2)], prod, eps)


def test_theorem3_two_stories_look_the_same_to_eve():
    w = dict(AE=.5, BE=.4, AB=.3, BA=.8, EA=.6, EB=.7)
    xB_alt, v = theorem3_alternative(1, 3, 2, w, 2.5, .5)
    seen, nxt = eve_view_and_next(1, 3, 2, w, .5)
    seen_alt, nxt_alt = eve_view_and_next(2.5, xB_alt, 2, v, .5)
    assert np.allclose(seen, seen_alt) and np.allclose(nxt, nxt_alt)
    assert np.allclose(nxt[:2], [1.39, 2.62])
    # Alice has moved to the other side of Eve, so her factor had to change sign.
    assert v["AE"] == pytest.approx(-1.0) and v["AE"] * v["EA"] < 0
