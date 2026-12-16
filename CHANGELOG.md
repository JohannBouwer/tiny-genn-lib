# Changelog

## 0.1.0 (unreleased)

First standalone release, split out of the tiny-genn paper repository.

- `TorchGENN`: tanh MLP fitted to values and gradients (Sobolev loss, optional group lasso, Adam then L-BFGS), SMT-style `predict_values` / `predict_derivatives`.
- Structured pruning: `prune`, `prune_path`, `select_from_path`, `refit`, `reinit`, `debias`, `remove_neurons`.
- `TorchGENN.to_module()`: standalone `nn.Sequential` with input/output scaling folded in, for deployment.
- `fit` now rejects multi-output `y` and mis-shaped `dy`; an unfitted model raises a clear `RuntimeError`.
- `examples/quickstart_marimo.py`: interactive marimo notebook of the quickstart, with plots of the pruning path and the shrinking network (`notebooks` dependency group).
- `examples/smt_comparison.py`: marimo notebook comparing tiny-genn with SMT's GENN on five SMT test problems (adds `smt` to the `notebooks` group).
- `examples/mmm/`: surrogate-based budget optimisation of a 10-channel pymc-marketing MMM with two pruned GENNs (posterior mean and std of the response), with regret, break-even timing, risk–return frontier and what-if panel. Separate uv project (Python ≥ 3.12).
