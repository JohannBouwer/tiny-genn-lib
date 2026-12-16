"""Fit a wide GENN on the 2-D Rosenbrock function, prune it, refit on all data, export.

Run with: uv run python examples/quickstart.py
"""

import numpy as np
import torch

from tiny_genn import TorchGENN, prune, refit

torch.set_num_threads(1)  # about 2x faster for tiny nets


def rosenbrock(x):
    a, b = x[:, 0], x[:, 1]
    y = (1 - a) ** 2 + 100 * (b - a**2) ** 2
    dy = np.stack([-2 * (1 - a) - 400 * a * (b - a**2), 200 * (b - a**2)], axis=1)
    return y[:, None], dy


rng = np.random.default_rng(0)
x_train, x_val, x_test = (rng.uniform(-2, 2, (n, 2)) for n in (30, 30, 1000))
(y_train, dy_train), (y_val, dy_val), (y_test, dy_test) = map(rosenbrock, (x_train, x_val, x_test))

wide = TorchGENN(hidden=[32, 32], group_lambd=1e-5).fit(x_train, y_train, dy_train)
small, history = prune(wide, x_val, y_val, dy_val, n_inits=3)
final = refit(small, np.vstack([x_train, x_val]), np.vstack([y_train, y_val]),
              np.vstack([dy_train, dy_val]))


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


for name, m in (("wide", wide), ("pruned + refit", final)):
    print(f"{name:>15}: {m.architecture}  params={m.n_params:5d}  "
          f"value err={rel(m.predict_values(x_test), y_test):.2e}  "
          f"grad err={rel(m.predict_gradients(x_test), dy_test):.2e}")

net = final.to_module()  # plain torch module, raw inputs -> raw outputs
print(net)
