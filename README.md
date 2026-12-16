# tiny-genn

Gradient-enhanced neural networks (GENN) in PyTorch, plus **structured pruning** that
shrinks a wide GENN to the smallest net (whole neurons removed) that keeps its value
*and* gradient accuracy. Built for surrogate models that must run on small hardware,
where parameter count and FLOPs matter as much as error.

- `TorchGENN`: tanh MLP trained on values and gradients (Sobolev loss), float64,
  Adam then L-BFGS, optional group lasso per neuron. SMT-style API
  (`predict_values`, `predict_derivatives`) plus `predict_gradients`.
- `prune`: greedy neuron removal by actual loss increase → slice → fine-tune →
  debias → validation score, repeated over several wide-net initializations; picks
  the smallest net that is as good as the best (paired-bootstrap 1-SE rule by default).
- `refit`: retrain the selected architecture on train + validation data.
- `to_module()`: export a plain `torch.nn.Sequential` (scaling folded in) for deployment.

## Install

```bash
pip install tiny-genn        # or: uv add tiny-genn
```

Requires Python ≥ 3.10, NumPy and PyTorch (CPU is enough).

## Quick start

```python
import numpy as np
import torch
from tiny_genn import TorchGENN, prune, refit

torch.set_num_threads(1)  # tiny nets: about 2x faster

# x: (n, nx), y: (n,) or (n, 1), dy: (n, nx) gradients dy/dx
wide = TorchGENN(hidden=[32, 32], group_lambd=1e-5).fit(x_train, y_train, dy_train)
small, history = prune(wide, x_val, y_val, dy_val)          # n_inits=5 by default
final = refit(small, np.vstack([x_train, x_val]), np.vstack([y_train, y_val]),
              np.vstack([dy_train, dy_val]))

print(final.architecture, final.n_params)
y_hat = final.predict_values(x_new)
dy_hat = final.predict_gradients(x_new)

net = final.to_module()  # nn.Sequential, raw x -> raw y; gradients via autograd
```

A runnable version is in [`examples/quickstart.py`](examples/quickstart.py). For an interactive
walk-through that shows the network shrinking round by round, open the marimo notebook
[`examples/quickstart_marimo.py`](examples/quickstart_marimo.py):

```bash
uv run --group notebooks marimo edit examples/quickstart_marimo.py
```

[`examples/smt_comparison.py`](examples/smt_comparison.py) compares tiny-genn with
[SMT](https://smt.readthedocs.io)'s GENN on five SMT benchmark problems (Rosenbrock,
Branin, Robot arm, Water flow, Wing weight).

[`examples/mmm/`](examples/mmm/) uses pruned GENNs as surrogates of a Bayesian
marketing-mix model (pymc-marketing) for fast, risk-aware budget optimisation. It is a
separate uv project, because pymc-marketing needs Python ≥ 3.12.

Without gradient data, call `fit(x, y)`: the same pruning then works on a value-only net.

### Selecting the pruned size

`prune(..., select=...)`:

| `select` | picks the smallest net whose validation score … |
|---|---|
| `"1se"` (default) | is within one paired-bootstrap SE of the best on the path |
| `"tol"` | is ≤ (1 + `tol`) × the best score |
| `"target"` | has value and gradient error ≤ `target` (e.g. `0.05`) |

`history` is a list of `PruneStep` (architecture, parameter count, value/gradient
error, score, which step was selected) for plotting the pruning path. Use
`prune_path` for the raw path, or `select_from_path` for a single initialization.

The method and its design choices are written up in [`docs/pruning.md`](docs/pruning.md).

## Development

```bash
uv sync
uv run pytest -q
uv build
```

## License

MIT
