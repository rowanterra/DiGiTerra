"""Optional neural network models. They need PyTorch, which requirements-nn.txt installs.

No module outside this package imports PyTorch. The estimator classes import it inside
fit and predict, so the package itself is importable on an installation without PyTorch.
"""

from __future__ import annotations

import importlib.util

INSTALL_COMMAND = "pip install -r requirements-nn.txt"


def torch_installed() -> bool:
    """True when the torch package is present. The package is not imported here."""
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def require_torch():
    """Import torch, or stop with the install command in the message."""
    try:
        import torch
    except ImportError as e:
        raise RuntimeError(
            "This model is a neural network and needs PyTorch, which is not installed. "
            f"Run `{INSTALL_COMMAND}` in the DiGiTerra environment, then start DiGiTerra again."
        ) from e
    return torch
