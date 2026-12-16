import numpy as np
import pytest
import torch

torch.set_num_threads(1)


def rel_err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def lhs(n, ndim, seed, lo=-2.0, hi=2.0):
    """Latin hypercube sample: one point per stratum in every dimension."""
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((ndim, n)), axis=1).T + rng.random((n, ndim))) / n
    return lo + (hi - lo) * u


def rosenbrock(n, seed):
    """2-D Rosenbrock on [-2, 2]^2: x, y (n, 1), dy (n, 2)."""
    x = lhs(n, 2, seed)
    a, b = x[:, 0], x[:, 1]
    y = (1 - a) ** 2 + 100 * (b - a**2) ** 2
    dy = np.stack([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)], axis=1)
    return x, y[:, None], dy


@pytest.fixture(scope="module")
def quad():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 5, size=(30, 3)) * [1, 10, 0.1]  # mixed scales test normalization
    a = np.array([1.0, 0.02, 30.0])
    return x, (a * x**2).sum(1, keepdims=True) + 7.0, 2 * a * x
