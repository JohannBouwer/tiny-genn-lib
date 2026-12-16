# MMM budget optimisation with GENN surrogates

`mmm_surrogate.py` is a marimo notebook that shows **surrogate-based budget optimisation**
on a Bayesian marketing-mix model (MMM) built with
[pymc-marketing](https://www.pymc-marketing.io):

1. simulate 10-channel weekly data with known adstock / saturation / effect sizes and fit a
   pymc-marketing `MMM` (NUTS);
2. turn the MMM into a function of the weekly budget per channel that returns the posterior
   **mean** and **standard deviation** of the response over an 8-week horizon, with exact
   gradients. It uses pymc-marketing's own compiled `BudgetOptimizer` objective;
3. sample it at 225 allocations and fit one pruned GENN to each target (`tiny_genn.prune`,
   `refit`);
4. optimise on the GENNs instead of the MMM (`max μ − λσ` subject to a total budget and bounds),
   for one question, for a sweep of 36 budget × risk scenarios, and interactively.

Each result is checked against the MMM. The notebook reports surrogate accuracy, **regret**
(response lost by using the GENN's optimum, scored on the MMM), per-optimisation times and
the **break-even** number of questions once the surrogate's build cost is counted.

## Run

This folder is its own uv project, because pymc-marketing needs Python ≥ 3.12 and NumPy 2
while tiny-genn itself supports Python 3.10 and torch 2.1. It installs the local tiny-genn in
editable mode.

```bash
cd examples/mmm
uv run marimo edit mmm_surrogate.py   # or: uv run marimo run mmm_surrogate.py
```

The first run fits the MMM, samples it and runs the sweep, which takes roughly 10–20 minutes.
Results are cached in `__marimo__/mmm_cache/` (git-ignored), so later runs take seconds.
Delete that folder to start over.

Notes:
- pymc-marketing is pinned to 1.5.0 because the notebook calls the private
  `BudgetOptimizer._objective_and_grad`. The notebook checks it against the public
  `evaluate_response_distribution` and against finite differences.
- Chains are sampled in one process (`cores=1`). On Windows, PyMC's multi-process sampling
  re-imports the main module, which does not work from inside a notebook kernel.
