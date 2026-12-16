"""Gradient-enhanced neural network (GENN) in PyTorch.

A tanh MLP fitted to function values *and* gradients (Sobolev training):

    L = ½·mean(ŷ - y)² + γ·½·mean_i Σ_j(∂ŷ/∂x_j - ∂y/∂x_j)²   (grad_reduce="sum", default)
    L = ½·mean(ŷ - y)² + γ·½·mean(∂ŷ/∂x - ∂y/∂x)²       (grad_reduce="mean")
        + λ·Σ‖W‖²                      (weight decay)
        + λ_g·Σ_neurons ‖g_j‖₂          (group lasso, one group per hidden neuron)

where a neuron's group g_j is its incoming weight row, its bias and its outgoing
weight column. All terms are in standardized units (x and y standardized, gradients
scaled by σx/σy). With "mean" the gradient term counts as much as the value term in
total; with "sum" each partial derivative counts as much as the value
(Kilicsoy et al. 2024). "sum" is the default: on 8-10D problems it gave clearly lower
value and gradient errors at equal budget. The group-lasso term pushes whole neurons to zero, so they can be
removed afterwards (see ``tiny_genn.prune``).

The public API mirrors SMT's surrogate models (``predict_values``,
``predict_derivatives``), so it slots into the same benchmark helpers.

The model runs on CPU in float64 with a single output. For tiny nets,
``torch.set_num_threads(1)`` is often about 2x faster; the library leaves that
choice to the caller.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

DTYPE = torch.float64


class TorchGENN:
    def __init__(
        self,
        hidden: Sequence[int] = (12, 12),
        gamma: float = 1.0,
        lambd: float = 1e-6,
        group_lambd: float = 0.0,
        adam_iters: int = 2000,
        lr: float = 1e-2,
        lbfgs_iters: int = 200,
        seed: int = 0,
        grad_reduce: str = "sum",
    ):
        if grad_reduce not in ("mean", "sum"):
            raise ValueError(f"grad_reduce must be 'mean' or 'sum', got {grad_reduce!r}")
        self.hidden = list(hidden)
        self.gamma = gamma
        self.lambd = lambd
        self.group_lambd = group_lambd
        self.adam_iters = adam_iters
        self.lr = lr
        self.lbfgs_iters = lbfgs_iters
        self.seed = seed
        self.grad_reduce = grad_reduce
        self.layers: nn.ModuleList | None = None

    # ------------------------------------------------------------------ network
    def _build(self, nx: int) -> None:
        torch.manual_seed(self.seed)
        sizes = [nx, *self.hidden, 1]
        self.layers = nn.ModuleList(
            nn.Linear(a, b, dtype=DTYPE) for a, b in zip(sizes[:-1], sizes[1:])
        )

    def _check_fitted(self) -> None:
        if self.layers is None:
            raise RuntimeError("TorchGENN is not fitted yet: call fit() first")

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)

    def _forward_with_grad(self, x: torch.Tensor, create_graph: bool):
        x = x.detach().requires_grad_(True)
        y = self._forward(x)
        (dy,) = torch.autograd.grad(y.sum(), x, create_graph=create_graph)
        return y, dy

    @property
    def n_params(self) -> int:
        self._check_fitted()
        return sum(p.numel() for p in self.layers.parameters())

    @property
    def architecture(self) -> list[int]:
        self._check_fitted()
        return [self.layers[0].in_features, *self.hidden, 1]

    def copy(self) -> TorchGENN:
        return copy.deepcopy(self)

    # ------------------------------------------------------------- normalization
    def _set_scaling(self, x, y):
        self.x_mean, self.x_std = x.mean(0), x.std(0) + 1e-12
        self.y_mean, self.y_std = y.mean(0), y.std(0) + 1e-12

    def _to_norm(self, x, y=None, dy=None):
        xn = torch.as_tensor((x - self.x_mean) / self.x_std, dtype=DTYPE)
        yn = None if y is None else torch.as_tensor((y - self.y_mean) / self.y_std, dtype=DTYPE)
        # d(yn)/d(xn) = dy/dx · σx / σy
        if dy is not None:
            dy = np.asarray(dy, dtype=float).reshape(len(x), -1)
        dyn = None if dy is None else torch.as_tensor(dy * self.x_std / self.y_std, dtype=DTYPE)
        return xn, yn, dyn

    # ------------------------------------------------------------------ training
    def group_norms(self) -> list[torch.Tensor]:
        """One tensor per hidden layer: ‖[W_in row j, b_j, W_out col j]‖₂ per neuron."""
        norms = []
        for l_in, l_out in zip(self.layers[:-1], self.layers[1:]):
            sq = (l_in.weight**2).sum(1) + l_in.bias**2 + (l_out.weight**2).sum(0)
            norms.append(torch.sqrt(sq + 1e-16))
        return norms

    def _loss(self) -> torch.Tensor:
        if self.gamma > 0 and self._dyn is not None:
            y_hat, dy_hat = self._forward_with_grad(self._xn, create_graph=True)
            loss = 0.5 * ((y_hat - self._yn) ** 2).mean()
            sq = (dy_hat - self._dyn) ** 2
            sq = sq.sum(1) if self.grad_reduce == "sum" else sq
            loss = loss + self.gamma * 0.5 * sq.mean()
        else:
            loss = 0.5 * ((self._forward(self._xn) - self._yn) ** 2).mean()
        if self.lambd > 0:
            loss = loss + self.lambd * sum((layer.weight**2).sum() for layer in self.layers)
        if self.group_lambd > 0:
            loss = loss + self.group_lambd * sum(g.sum() for g in self.group_norms())
        return loss

    def train_steps(self, adam_iters: int | None = None, lbfgs_iters: int | None = None) -> float:
        """Run Adam then L-BFGS on the stored training data; returns the final loss."""
        adam_iters = self.adam_iters if adam_iters is None else adam_iters
        lbfgs_iters = self.lbfgs_iters if lbfgs_iters is None else lbfgs_iters
        params = list(self.layers.parameters())

        if adam_iters > 0:
            opt = torch.optim.Adam(params, lr=self.lr)
            for _ in range(adam_iters):
                opt.zero_grad()
                loss = self._loss()
                loss.backward()
                opt.step()

        if lbfgs_iters > 0:
            opt = torch.optim.LBFGS(
                params, max_iter=lbfgs_iters, line_search_fn="strong_wolfe",
                tolerance_grad=1e-12, tolerance_change=1e-14,
            )

            def closure():
                opt.zero_grad()
                loss = self._loss()
                loss.backward()
                return loss

            opt.step(closure)

        return float(self._loss().detach())

    def fit(self, x: np.ndarray, y: np.ndarray, dy: np.ndarray | None = None) -> TorchGENN:
        """Fit to inputs ``x`` (n, nx), values ``y`` (n,) or (n, 1) and optional
        gradients ``dy`` (n, nx). Without ``dy`` it is a plain value-only MLP."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError(f"x must be 2-D (n_samples, n_inputs), got shape {x.shape}")
        y = np.asarray(y, dtype=float)
        if y.size != len(x):
            raise ValueError(
                f"y must hold one value per sample (single output), got shape {y.shape} "
                f"for {len(x)} samples"
            )
        y = y.reshape(len(x), 1)
        if dy is not None:
            dy = np.asarray(dy, dtype=float)
            if dy.size != x.size:
                raise ValueError(f"dy must have shape {x.shape} like x, got {dy.shape}")
        self._set_scaling(x, y)
        self._xn, self._yn, self._dyn = self._to_norm(x, y, dy)
        self._build(x.shape[1])
        self.train_steps()
        return self

    # ---------------------------------------------------------------- prediction
    def predict_values(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        xn, _, _ = self._to_norm(np.asarray(x, dtype=float))
        with torch.no_grad():
            yn = self._forward(xn).numpy()
        return yn * self.y_std + self.y_mean

    def predict_gradients(self, x: np.ndarray) -> np.ndarray:
        """Full gradient, shape (n, nx)."""
        self._check_fitted()
        xn, _, _ = self._to_norm(np.asarray(x, dtype=float))
        _, dyn = self._forward_with_grad(xn, create_graph=False)
        return dyn.detach().numpy() * self.y_std / self.x_std

    def predict_derivatives(self, x: np.ndarray, kx: int) -> np.ndarray:
        """SMT-compatible: derivative w.r.t. input ``kx``, shape (n, 1)."""
        return self.predict_gradients(x)[:, kx : kx + 1]

    # ---------------------------------------------------------------- deployment
    def to_module(self) -> nn.Sequential:
        """Standalone ``nn.Sequential`` mapping *raw* inputs to *raw* outputs.

        Input and output standardization are folded into the first and last
        ``Linear`` layers, so the module needs neither this library nor numpy and
        can be exported with ``torch.jit.script``, ``torch.export`` or ONNX.
        Gradients follow from autograd on the module. The weights are copies.
        """
        self._check_fitted()
        sx = torch.as_tensor(self.x_std, dtype=DTYPE)
        mx = torch.as_tensor(self.x_mean, dtype=DTYPE)
        sy = torch.as_tensor(self.y_std, dtype=DTYPE)
        my = torch.as_tensor(self.y_mean, dtype=DTYPE)
        layers = [copy.deepcopy(layer) for layer in self.layers]
        with torch.no_grad():
            first, last = layers[0], layers[-1]
            # W((x - m)/s) + b = (W/s) x + (b - W m/s)
            first.bias -= first.weight @ (mx / sx)
            first.weight /= sx
            # sy (W h + b) + my
            last.weight *= sy[:, None]
            last.bias.mul_(sy).add_(my)
        mods: list[nn.Module] = []
        for layer in layers[:-1]:
            mods += [layer, nn.Tanh()]
        mods.append(layers[-1])
        return nn.Sequential(*mods)
