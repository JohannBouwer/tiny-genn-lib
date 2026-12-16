"""tiny-genn: gradient-enhanced neural networks with structured neuron pruning."""

from importlib.metadata import PackageNotFoundError, version

from .genn import TorchGENN
from .prune import (
    PruneStep,
    debias,
    paired_bootstrap_se,
    prune,
    prune_path,
    refit,
    reinit,
    remove_neurons,
    select_from_path,
    target_error,
    validation_error,
)

try:
    __version__ = version("tiny-genn")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

__all__ = [
    "TorchGENN", "PruneStep", "prune", "prune_path", "select_from_path", "refit",
    "reinit", "debias", "remove_neurons", "validation_error", "paired_bootstrap_se",
    "target_error", "__version__",
]
