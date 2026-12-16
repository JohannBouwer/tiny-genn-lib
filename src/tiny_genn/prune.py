"""Structured (whole-neuron) pruning for TorchGENN.

Algorithm (write-up: https://github.com/JohannBouwer/tiny-genn-lib/blob/main/docs/pruning.md):
  1. Start from a wide GENN trained with a group-lasso penalty.
  2. Greedily remove the neuron whose removal raises the training loss least, rescoring
     all neurons after each removal, until the loss has risen by ``batch_tol`` (at least
     one neuron per round; ``rank="norm"`` instead removes the lowest group-norm
     ``frac`` of neurons). Slice the weight matrices so the network really shrinks,
     then fine-tune.
  4. Repeat down to min_width (or until error > stop_factor x best), then select the
     smallest net on the path that is "as good as" the best:
       select="tol": score ≤ (1 + tol) · best score
       select="1se": score − best ≤ one paired-bootstrap standard error of that gap
  5. Repeat 1-4 for ``n_inits`` initializations of the wide net and keep the
     median-size selection (the size depends mostly on the initialization).
  6. Optionally ``refit`` the selected net on train + validation data, so no
     expensive evaluation is spent on validation only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .genn import DTYPE, TorchGENN


@dataclass
class PruneStep:
    round: int
    architecture: list[int]
    n_params: int
    value_err: float
    grad_err: float
    score: float
    selected: bool
    gap_se: float = float("nan")  # paired-bootstrap SE of (score − best score); select="1se" only


def _rel_err(pred, true) -> float:
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


# Gradients are scored w.r.t. standardized inputs (∂y/∂x_i · σ_{x_i}), the same scaling as
# the training loss. Raw components can differ by orders of magnitude (Water flow: ∂y/∂r_w
# is ~5000x the others), and then one input and a few points decide the whole score.


def paired_bootstrap_se(
    models: list[TorchGENN],
    best: int,
    x, y, dy=None,
    n_boot: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """SE of ``score(model) − score(models[best])`` for each model, by paired bootstrap.

    Every model is scored on the *same* resampled validation points in each draw, so
    noise shared by all models (e.g. a hard point in a corner) cancels in the gap.
    Uses existing predictions only, so there are no new function evaluations.
    """
    y = np.asarray(y).reshape(len(x), -1)
    # per-point squared residuals: (n_models, n_points)
    rv = np.stack([((m.predict_values(x) - y) ** 2).sum(1) for m in models])
    nv = (y**2).sum(1)
    if dy is not None:
        sx = models[best].x_std  # standardized-input gradients (see note above)
        rg = np.stack([(((m.predict_gradients(x) - dy) * sx) ** 2).sum(1) for m in models])
        ng = ((dy * sx) ** 2).sum(1)

    rng = np.random.default_rng(seed)
    n = len(x)
    w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)  # (B, n) counts
    score = np.sqrt((w @ rv.T) / (w @ nv)[:, None])  # (B, n_models)
    if dy is not None:
        score = 0.5 * (score + np.sqrt((w @ rg.T) / (w @ ng)[:, None]))
    return (score - score[:, [best]]).std(0, ddof=1)


def refit(model: TorchGENN, x, y, dy=None, warm_start: bool = True) -> TorchGENN:
    """Retrain ``model``'s architecture on new (typically train + validation) data.

    ``warm_start=True`` continues from the pruned weights, keeping the original input
    and output scaling. ``False`` trains a fresh net of the same shape. The group
    penalty is switched off either way, since its job ended with pruning.
    """
    if not warm_start:
        fresh = TorchGENN(
            hidden=model.hidden, gamma=model.gamma, lambd=model.lambd, group_lambd=0.0,
            adam_iters=model.adam_iters, lr=model.lr, lbfgs_iters=model.lbfgs_iters,
            seed=model.seed, grad_reduce=model.grad_reduce,
        )
        return fresh.fit(x, y, dy)
    new = model.copy()
    new.group_lambd = 0.0
    y = np.asarray(y, dtype=float).reshape(len(x), -1)
    new._xn, new._yn, new._dyn = new._to_norm(np.asarray(x, dtype=float), y, dy)
    new.train_steps()
    return new


def validation_error(model: TorchGENN, x, y, dy=None) -> tuple[float, float, float]:
    """(value error, gradient error, combined score); score = mean of the two.

    The gradient error is w.r.t. standardized inputs: each component times σ_x.
    """
    y = np.asarray(y, dtype=float).reshape(len(x), -1)
    ve = _rel_err(model.predict_values(x), y)
    if dy is None:
        return ve, float("nan"), ve
    dy = np.asarray(dy, dtype=float).reshape(len(x), -1)
    ge = _rel_err(model.predict_gradients(x) * model.x_std, dy * model.x_std)
    return ve, ge, 0.5 * (ve + ge)


def remove_neurons(model: TorchGENN, drop: dict[int, list[int]]) -> TorchGENN:
    """Return a copy with the given neurons removed. ``drop`` maps hidden-layer index → neuron indices."""
    new = model.copy()
    for h, idx in drop.items():
        if not idx:
            continue
        l_in, l_out = new.layers[h], new.layers[h + 1]
        keep = torch.tensor(sorted(set(range(l_in.out_features)) - set(idx)))
        new_in = nn.Linear(l_in.in_features, len(keep), dtype=DTYPE)
        new_out = nn.Linear(len(keep), l_out.out_features, dtype=DTYPE)
        with torch.no_grad():
            new_in.weight.copy_(l_in.weight[keep])
            new_in.bias.copy_(l_in.bias[keep])
            new_out.weight.copy_(l_out.weight[:, keep])
            new_out.bias.copy_(l_out.bias)
        new.layers[h], new.layers[h + 1] = new_in, new_out
        new.hidden[h] = len(keep)
    return new


def _lowest_neurons(model: TorchGENN, n_remove: int, min_width: int) -> dict[int, list[int]]:
    """Globally lowest group-norm neurons, never shrinking a layer below ``min_width``."""
    with torch.no_grad():
        cands = [
            (float(s), h, j)
            for h, norms in enumerate(model.group_norms())
            for j, s in enumerate(norms)
        ]
    cands.sort()
    drop: dict[int, list[int]] = {h: [] for h in range(len(model.hidden))}
    for _, h, j in cands:
        if sum(len(v) for v in drop.values()) >= n_remove:
            break
        if model.hidden[h] - len(drop[h]) > min_width:
            drop[h].append(j)
    return drop


def _data_loss(model: TorchGENN) -> float:
    """Training loss without weight decay or group penalty (values + gradients, if any)."""
    lambd, glambd = model.lambd, model.group_lambd
    model.lambd = model.group_lambd = 0.0
    try:
        return float(model._loss().detach())
    finally:
        model.lambd, model.group_lambd = lambd, glambd


def _greedy_neurons(model: TorchGENN, batch_tol: float, min_width: int) -> dict[int, list[int]]:
    """Neurons to remove in one round, chosen greedily by their actual effect on the loss.

    Repeatedly removes the neuron whose removal raises the training data loss least,
    rescoring all remaining neurons after every removal (no retraining in between), so
    two neurons that only look useless because each covers for the other are not both
    removed on their individual scores. A neuron is removed by zeroing its outgoing
    weights, which is exactly equivalent to slicing it out. The round ends once the loss
    has risen by more than ``batch_tol`` × its value at the start of the round; at least
    one neuron is always removed. Batches are therefore large while many neurons are
    redundant and shrink to single neurons near the knee of the pruning path.
    """
    m = model.copy()
    start = _data_loss(m)
    drop: dict[int, list[int]] = {h: [] for h in range(len(m.hidden))}
    while True:
        best = None
        for h in range(len(m.hidden)):
            if m.hidden[h] - len(drop[h]) <= min_width:
                continue
            w = m.layers[h + 1].weight
            for j in range(m.hidden[h]):
                if j in drop[h]:
                    continue
                with torch.no_grad():
                    saved = w[:, j].clone()
                    w[:, j] = 0.0
                loss = _data_loss(m)
                with torch.no_grad():
                    w[:, j] = saved
                if best is None or loss < best[0]:
                    best = (loss, h, j)
        if best is None:
            break  # every layer is at min_width
        loss, h, j = best
        if any(drop.values()) and loss - start > batch_tol * start:
            break
        with torch.no_grad():
            m.layers[h + 1].weight[:, j] = 0.0
        drop[h].append(j)
    return drop


def debias(model: TorchGENN, lbfgs_iters: int = 100) -> TorchGENN:
    """Copy of ``model`` re-fitted with the group-lasso penalty switched off.

    The penalty shrinks *all* weights, not just the ones we remove, so a model
    is scored only after this short unpenalized polish (standard lasso debiasing).
    """
    new = model.copy()
    group_lambd, new.group_lambd = new.group_lambd, 0.0
    new.train_steps(adam_iters=0, lbfgs_iters=lbfgs_iters)
    new.group_lambd = group_lambd
    return new


def reinit(model: TorchGENN, seed: int) -> TorchGENN:
    """Copy of ``model`` retrained from a fresh initialization (``seed``) on its stored data."""
    new = model.copy()
    new.seed = seed
    new._build(new.layers[0].in_features)
    new.train_steps()
    return new


def prune(
    model: TorchGENN,
    x_val: np.ndarray,
    y_val: np.ndarray,
    dy_val: np.ndarray | None = None,
    n_inits: int = 5,
    **kwargs,
) -> tuple[TorchGENN, list[PruneStep]]:
    """Prune ``n_inits`` initializations of ``model`` and return the median-size result.

    The selected size depends mostly on the wide net's initialization, not on the data
    (see the method write-up), so a single path is noisy. Initialization 0 is ``model`` itself;
    initialization k retrains the same architecture on the same stored training data
    with seed ``model.seed + k``. Each one is pruned and selected by ``select_from_path``
    (keyword arguments are passed through), and the run whose selected net has the
    median parameter count is returned with its history (lower median for even
    ``n_inits``). ``n_inits=1`` prunes ``model`` alone.
    """
    runs = []
    for k in range(n_inits):
        start = model if k == 0 else reinit(model, model.seed + k)
        runs.append(select_from_path(start, x_val, y_val, dy_val, **kwargs))
    runs.sort(key=lambda r: r[0].n_params)
    return runs[(n_inits - 1) // 2]


def prune_path(
    model: TorchGENN,
    x_val: np.ndarray,
    y_val: np.ndarray,
    dy_val: np.ndarray | None = None,
    frac: float = 0.1,
    finetune_adam: int = 300,
    finetune_lbfgs: int = 50,
    debias_lbfgs: int = 100,
    min_width: int = 1,
    max_rounds: int = 200,
    stop_factor: float = 3.0,
    patience: int = 3,
    rank: str = "greedy",
    batch_tol: float = 0.1,
) -> list[tuple[TorchGENN, float, float, float]]:
    """Prune one fitted ``model`` into a path of shrinking nets (no selection).

    Returns ``[(model, value err, grad err, score), ...]`` on the validation set, from
    the (debiased) starting model down. ``rank`` chooses which neurons a round removes:

    - ``"greedy"`` (default): one at a time by actual increase in training loss,
      rescoring after each removal, until the loss has risen by ``batch_tol`` (relative)
      — see ``_greedy_neurons``. ``frac`` is ignored.
    - ``"norm"``: the lowest group-norm ``frac`` of hidden neurons (≥ 1). On Water flow
      it gave the same accuracy as greedy but more size outliers and longer paths.

    Each round: remove neurons → fine-tune *with* the group penalty (keeps pushing
    neurons toward zero) → debias *without* it → score on the validation set. Rounds
    continue until every layer is at ``min_width``, or until ``patience`` *consecutive*
    rounds score worse than ``stop_factor`` × the best so far. Fine-tuning reuses the
    training data stored on the model by ``fit``.
    """
    if rank not in ("norm", "greedy"):
        raise ValueError(f"rank must be 'norm' or 'greedy', got {rank!r}")
    current = debias(model, debias_lbfgs)
    path = [(current, *validation_error(current, x_val, y_val, dy_val))]
    best = path[0][3]
    bad_streak = 0
    for _ in range(max_rounds):
        if rank == "greedy":
            drop = _greedy_neurons(current, batch_tol, min_width)
        else:
            n_remove = max(1, int(round(frac * sum(current.hidden))))
            drop = _lowest_neurons(current, n_remove, min_width)
        if not any(drop.values()):
            break  # every layer is at min_width
        current = remove_neurons(current, drop)
        current.train_steps(finetune_adam, finetune_lbfgs)
        current = debias(current, debias_lbfgs)
        path.append((current, *validation_error(current, x_val, y_val, dy_val)))
        best = min(best, path[-1][3])
        bad_streak = bad_streak + 1 if path[-1][3] > stop_factor * best else 0
        if bad_streak >= patience:
            break
    return path


def target_error(value_err: float, grad_err: float) -> float:
    """Error compared with an accuracy target: the worse of value and gradient error
    (value error alone when there are no gradient data)."""
    return value_err if np.isnan(grad_err) else max(value_err, grad_err)


def select_from_path(
    model: TorchGENN,
    x_val: np.ndarray,
    y_val: np.ndarray,
    dy_val: np.ndarray | None = None,
    tol: float = 0.1,
    select: str = "1se",
    target: float | None = None,
    n_boot: int = 1000,
    boot_seed: int = 0,
    **path_kwargs,
) -> tuple[TorchGENN, list[PruneStep]]:
    """Prune one fitted ``model`` along a path of shrinking nets (``prune_path``, which
    takes the remaining keyword arguments), then pick one.

    - ``select="1se"`` (default): the smallest model whose score − best ≤ SE of that
      gap, from a paired bootstrap over the validation points (``n_boot`` resamples).
      Pruning often *improves* small-data generalization, so the reference is the best
      model on the path, not the wide starting model.
    - ``select="tol"``: the smallest model with score ≤ (1 + ``tol``) · best.
    - ``select="target"``: the smallest model whose validation error (the worse of value
      and gradient error, ``target_error``) is ≤ ``target``, e.g. 0.05 for 5 %. If no
      model meets it, the best-scoring model is returned (check its history).

    Returns the selected (debiased) model and the full history.
    """
    path = prune_path(model, x_val, y_val, dy_val, **path_kwargs)
    scores = np.array([p[3] for p in path])
    i_best = int(scores.argmin())
    se = np.full(len(path), np.nan)
    if select == "tol":
        eligible = scores <= (1 + tol) * scores[i_best]
    elif select == "1se":
        se = paired_bootstrap_se(
            [p[0] for p in path], i_best, x_val, y_val, dy_val, n_boot, boot_seed
        )
        eligible = scores - scores[i_best] <= se
        eligible[i_best] = True
    elif select == "target":
        if target is None:
            raise ValueError("select='target' needs a target, e.g. target=0.05")
        eligible = np.array([target_error(ve, ge) <= target for _, ve, ge, _ in path])
        if not eligible.any():
            eligible[i_best] = True
    else:
        raise ValueError(f"select must be 'tol', '1se' or 'target', got {select!r}")
    chosen = min(np.flatnonzero(eligible), key=lambda i: path[i][0].n_params)
    history = [
        PruneStep(i, m.architecture, m.n_params, ve, ge, s, i == chosen, float(se[i]))
        for i, (m, ve, ge, s) in enumerate(path)
    ]
    return path[chosen][0], history


_prune_path = select_from_path  # backward-compatible alias
