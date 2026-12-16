import numpy as np
import pytest
import torch

from conftest import rosenbrock
from tiny_genn import TorchGENN, prune, refit, remove_neurons
from tiny_genn.prune import reinit, select_from_path as _prune_path


def test_remove_neurons_shrinks_and_matches_dead_neuron_forward(quad):
    x, y, dy = quad
    m = TorchGENN(hidden=[6, 5], adam_iters=50, lbfgs_iters=0).fit(x, y, dy)
    with torch.no_grad():  # silence neuron 2 of layer 0 so removing it is exact
        m.layers[1].weight[:, 2] = 0
    small = remove_neurons(m, {0: [2], 1: []})
    assert small.hidden == [5, 5] and small.n_params < m.n_params
    np.testing.assert_allclose(small.predict_values(x), m.predict_values(x), rtol=1e-12)


def test_prune_rosenbrock():
    xt, yt, dyt = rosenbrock(30, 0)
    xv, yv, dyv = rosenbrock(30, 1)
    wide = TorchGENN(hidden=[32, 32], group_lambd=1e-5, adam_iters=1000).fit(xt, yt, dyt)
    best, hist = prune(wide, xv, yv, dyv, n_inits=1, select="tol", tol=0.1, finetune_adam=100, debias_lbfgs=50)
    assert best.n_params < wide.n_params
    assert sum(s.selected for s in hist) == 1
    scores = [s.score for s in hist]
    chosen = next(s for s in hist if s.selected)
    assert chosen.score <= 1.1 * min(scores) + 1e-12
    assert best.predict_values(xv).shape == yv.shape


def test_prune_1se_and_refit():
    xt, yt, dyt = rosenbrock(30, 0)
    xv, yv, dyv = rosenbrock(30, 1)
    wide = TorchGENN(hidden=[16, 16], group_lambd=1e-5, adam_iters=500).fit(xt, yt, dyt)
    best, hist = prune(wide, xv, yv, dyv, n_inits=1, select="1se", finetune_adam=100, debias_lbfgs=50)
    chosen = next(s for s in hist if s.selected)
    i_best = min(range(len(hist)), key=lambda i: hist[i].score)
    assert hist[i_best].gap_se == 0.0  # gap to itself has no spread
    assert chosen.score - hist[i_best].score <= chosen.gap_se + 1e-12
    assert all(s.gap_se >= 0 for s in hist)

    xa, ya, dya = np.vstack([xt, xv]), np.vstack([yt, yv]), np.vstack([dyt, dyv])
    for warm in (True, False):
        final = refit(best, xa, ya, dya, warm_start=warm)
        assert final.hidden == best.hidden and final.group_lambd == 0.0
        assert final._xn.shape[0] == 60
    with pytest.raises(ValueError):
        prune(wide, xv, yv, dyv, select="bogus", max_rounds=0)


def test_prune_n_inits_returns_median_size_run():
    xt, yt, dyt = rosenbrock(20, 0)
    xv, yv, dyv = rosenbrock(20, 1)
    wide = TorchGENN(hidden=[8, 8], group_lambd=1e-5, adam_iters=200, lbfgs_iters=50).fit(xt, yt, dyt)
    kw = dict(finetune_adam=20, finetune_lbfgs=5, debias_lbfgs=10, max_rounds=4)
    best, hist = prune(wide, xv, yv, dyv, n_inits=3, **kw)
    sizes = sorted(
        _prune_path(wide if k == 0 else reinit(wide, wide.seed + k), xv, yv, dyv, **kw)[0].n_params
        for k in range(3)
    )
    assert best.n_params == sizes[1]
    assert next(s for s in hist if s.selected).n_params == best.n_params


def test_greedy_removes_dead_neurons_together_and_rescores(quad):
    from tiny_genn.prune import _data_loss, _greedy_neurons

    x, y, dy = quad
    m = TorchGENN(hidden=[8], adam_iters=300, lbfgs_iters=50).fit(x, y, dy)
    with torch.no_grad():
        m.layers[1].weight[:, [1, 4, 6]] = 0.0  # three neurons that do nothing
    # split the most important live neuron k into two half-weight copies (k and 7):
    # either copy alone is nearly removable, both together are not
    base = _data_loss(m)
    hurt = {j: _data_loss(remove_neurons(m, {0: [j]})) for j in (0, 2, 3, 5)}
    k = max(hurt, key=hurt.get)
    assert hurt[k] > 1.5 * base  # removing k really matters
    with torch.no_grad():
        m.layers[0].weight[7] = m.layers[0].weight[k]
        m.layers[0].bias[7] = m.layers[0].bias[k]
        m.layers[1].weight[:, k] *= 0.5
        m.layers[1].weight[:, 7] = m.layers[1].weight[:, k]
    loss0 = _data_loss(m)
    drop = _greedy_neurons(m, batch_tol=0.1, min_width=1)[0]
    assert {1, 4, 6} <= set(drop)
    assert not {k, 7} <= set(drop)
    assert _data_loss(remove_neurons(m, {0: drop})) <= 1.1 * loss0 + 1e-12
    # always at least one neuron, even when no removal is acceptable
    assert len(_greedy_neurons(remove_neurons(m, {0: [1, 4, 6]}), -1.0, 1)[0]) == 1


def test_target_selection_picks_smallest_net_meeting_the_target(quad):
    from tiny_genn import prune_path, target_error

    x, y, dy = quad
    m = TorchGENN(hidden=[8], group_lambd=1e-4, adam_iters=300, lbfgs_iters=50).fit(
        x[:22], y[:22], dy[:22])
    kw = dict(finetune_adam=50, finetune_lbfgs=10, debias_lbfgs=20)
    path = prune_path(m, x[22:], y[22:], dy[22:], **kw)
    errs = [target_error(ve, ge) for _, ve, ge, _ in path]
    for target in (0.5 * min(errs), sorted(errs)[len(errs) // 2], 10 * max(errs)):
        sel, hist = _prune_path(m, x[22:], y[22:], dy[22:], select="target",
                                target=target, **kw)
        ok = [p[0].n_params for p, e in zip(path, errs) if e <= target]
        if ok:
            assert sel.n_params == min(ok)
        else:  # nothing meets the target: fall back to the best-scoring net
            assert sel.n_params == path[int(np.argmin([p[3] for p in path]))][0].n_params
    with pytest.raises(ValueError):
        _prune_path(m, x[22:], y[22:], dy[22:], select="target", **kw)