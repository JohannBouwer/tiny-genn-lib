import numpy as np
import pytest
import torch

from conftest import rel_err
from tiny_genn import TorchGENN


def test_fits_quadratic(quad):
    x, y, dy = quad
    m = TorchGENN(hidden=[16, 16]).fit(x, y, dy)
    assert rel_err(m.predict_values(x), y) < 0.01
    assert rel_err(m.predict_gradients(x), dy) < 0.01


def test_grad_reduce_sum_weights_each_partial_like_the_value(quad):
    x, y, dy = quad
    kw = dict(hidden=[4], lambd=0.0, adam_iters=0, lbfgs_iters=0)
    m_mean = TorchGENN(**kw, grad_reduce="mean").fit(x, y, dy)
    m_sum = TorchGENN(**kw).fit(x, y, dy)  # default is "sum"; same seed, same weights
    m_val = TorchGENN(**kw, gamma=0.0).fit(x, y, dy)
    val = float(m_val._loss())
    grad_mean = float(m_mean._loss()) - val
    np.testing.assert_allclose(float(m_sum._loss()) - val, x.shape[1] * grad_mean, rtol=1e-12)
    with pytest.raises(ValueError):
        TorchGENN(grad_reduce="max")


def test_derivatives_match_finite_differences(quad):
    x, y, dy = quad
    m = TorchGENN(hidden=[8], adam_iters=200, lbfgs_iters=0).fit(x, y, dy)
    x0 = x[:5]
    for k in range(x.shape[1]):
        h = 1e-6 * x[:, k].std()
        xp, xm = x0.copy(), x0.copy()
        xp[:, k] += h
        xm[:, k] -= h
        fd = (m.predict_values(xp) - m.predict_values(xm)) / (2 * h)
        np.testing.assert_allclose(m.predict_derivatives(x0, k), fd, rtol=1e-5, atol=1e-8)


def test_1d_targets_and_gradients_match_column_shapes():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (30, 1))
    y, dy = np.sin(3 * x), 3 * np.cos(3 * x)
    kw = dict(hidden=[8], adam_iters=200, lbfgs_iters=20, seed=0)
    m_col = TorchGENN(**kw).fit(x, y, dy)
    m_flat = TorchGENN(**kw).fit(x, y.ravel(), dy.ravel())
    np.testing.assert_allclose(m_flat.predict_values(x), m_col.predict_values(x))

    from tiny_genn.prune import validation_error
    assert validation_error(m_col, x, y.ravel(), dy.ravel()) == pytest.approx(
        validation_error(m_col, x, y, dy)
    )



def test_fit_validates_shapes(quad):
    x, y, dy = quad
    m = TorchGENN(hidden=[4], adam_iters=0, lbfgs_iters=0)
    with pytest.raises(ValueError, match="single output"):
        m.fit(x, np.hstack([y, y]), dy)
    with pytest.raises(ValueError, match="dy"):
        m.fit(x, y, dy[:, :2])
    with pytest.raises(ValueError, match="2-D"):
        m.fit(x[:, 0], y)


def test_unfitted_model_raises_clear_error():
    m = TorchGENN()
    for call in (lambda: m.predict_values(np.zeros((1, 2))), lambda: m.n_params, m.to_module):
        with pytest.raises(RuntimeError, match="fit"):
            call()


@pytest.mark.parametrize("hidden", [[6, 5], []])
def test_to_module_matches_predictions(quad, hidden):
    x, y, dy = quad
    m = TorchGENN(hidden=hidden, adam_iters=100, lbfgs_iters=0).fit(x, y, dy)
    net = m.to_module()
    xt = torch.as_tensor(x, dtype=torch.float64).requires_grad_(True)
    out = net(xt)
    np.testing.assert_allclose(out.detach().numpy(), m.predict_values(x), rtol=1e-10)
    (g,) = torch.autograd.grad(out.sum(), xt)
    np.testing.assert_allclose(g.numpy(), m.predict_gradients(x), rtol=1e-8, atol=1e-10)
    assert sum(p.numel() for p in net.parameters()) == m.n_params
