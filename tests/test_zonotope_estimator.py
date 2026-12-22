"""If the noise obeys its bounds, the truth must never leave the set."""

import numpy as np
import pytest

import zonotope_estimator as ze


def test_one_dimensional_example():
    # Object in [0, 10], sensor reads 7 give or take 1. Best gain is 25/26.
    c, G = ze.correct(np.array([5.0]), np.array([[5.0]]), np.eye(1), np.array([7.0]), [1.0])
    assert c[0] == pytest.approx(5 + 2 * 25 / 26)
    assert c[0] - ze.half_width(G)[0] == pytest.approx(75 / 13)   # 5.769
    assert c[0] + ze.half_width(G)[0] == pytest.approx(105 / 13)  # 8.077


def test_gain_gives_the_smallest_generator_matrix():
    rng = np.random.default_rng(0)
    G, H, r = rng.normal(size=(3, 5)), rng.normal(size=(2, 3)), np.array([0.3, 0.7])

    def size(L):
        return np.linalg.norm(np.hstack([(np.eye(3) - L @ H) @ G, L * r]))

    L = ze.gain(G, H, r)
    for _ in range(100):
        assert size(L) < size(L + 1e-2 * rng.normal(size=L.shape))


def test_reduction_never_shrinks_the_box():
    G = np.random.default_rng(0).normal(size=(3, 60))
    small = ze.reduce_order(G, 12)
    assert small.shape == (3, 12)
    assert np.allclose(ze.half_width(small), ze.half_width(G))


@pytest.mark.parametrize("seed", range(20))
def test_truth_stays_inside_when_noise_obeys_the_bounds(seed):
    rng = np.random.default_rng(seed)
    F = np.eye(3) + 0.1 * rng.normal(size=(3, 3))
    F /= max(1, np.abs(np.linalg.eigvals(F)).max())
    H, r, Q = rng.normal(size=(4, 3)), rng.uniform(0.05, 0.5, 4), 0.1 * rng.normal(size=(3, 3))
    x = rng.uniform(-7.5, 7.5, 3)
    c, G = np.zeros(3), 7.5 * np.eye(3)
    for _ in range(60):
        y = H @ x + r * rng.choice([-1, 1, rng.uniform(-1, 1)], 4)  # often at the limit
        c, G = ze.correct(c, G, H, y, r)
        assert (np.abs(x - c) <= ze.half_width(G) + 1e-9).all()
        x = F @ x + Q @ rng.choice([-1, 1, rng.uniform(-1, 1)], 3)
        c, G = ze.predict(c, G, F, Q, max_gen=40)
        assert (np.abs(x - c) <= ze.half_width(G) + 1e-9).all()


def test_noise_beyond_the_bound_is_noticed():
    # A 1 m jump against a 0.1 m bound must push the truth outside.
    Y = np.zeros((30, 1))
    Y[20] = 1.0
    c, h, _, _ = ze.run(Y, np.eye(1), [0.1], np.eye(1), 0.1 * np.eye(1), [0.0], [[7.5]])
    outside = np.abs(c[:, 0]) > h[:, 0] + 1e-9
    assert outside[20] and not outside[:20].any()
