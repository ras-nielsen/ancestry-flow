"""Precision and platform policy.

This is the *only* module allowed to touch device or precision configuration.
Nothing else in the package may reference a device string, and no array shape may
be a literal anywhere -- shapes come from grid/time objects.

Development runs float64 on CPU. Production runs float32 on GPU with TF32 disabled,
because the binned recursion chains T matrix products and TF32's 10-bit mantissa
loses the normalisation identity well before the scan finishes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Precision:
    x64: bool = True
    matmul: str = "highest"  # "highest" | "high" | "default"
    preallocate: bool = False
    """Let XLA preallocate most of the GPU memory at startup.

    JAX's default preallocates 75% of the card on initialisation, which hides
    real usage in ``nvidia-smi`` and lets one job lock others out of a shared
    GPU. Off by default; preallocation avoids fragmentation and allocator
    overhead, so set ``True`` for a single long job on a dedicated card if that
    matters.
    """

    @staticmethod
    def development() -> "Precision":
        return Precision(x64=True, matmul="highest")

    @staticmethod
    def production() -> "Precision":
        # float32, but TF32 stays off until GPU float32 has been validated
        # against float64.
        return Precision(x64=False, matmul="highest")


def configure(precision: Precision | None = None) -> Precision:
    """Apply precision settings. Must be called before any jax array is created."""
    precision = precision or Precision.development()
    # Set via environment as well so that subprocesses (pytest-xdist workers)
    # inherit the same policy.
    os.environ.setdefault("JAX_ENABLE_X64", "1" if precision.x64 else "0")
    # Must precede the jax import: the allocator is configured at backend
    # initialisation and cannot be changed afterwards.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE",
                          "true" if precision.preallocate else "false")
    import jax

    jax.config.update("jax_enable_x64", precision.x64)
    jax.config.update("jax_default_matmul_precision", precision.matmul)
    return precision


def devices() -> list:
    import jax

    return jax.devices()


def platform() -> str:
    import jax

    return jax.devices()[0].platform
