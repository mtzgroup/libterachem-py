from terachem_util.typing import NDArrayf64

import numpy as np


def signed_floor(x: NDArrayf64, floor: float) -> NDArrayf64:
    return np.where(x >= 0.0, np.maximum(x, floor), np.minimum(x, -floor))


def safe_reciprocal(
    diag: NDArrayf64, x: NDArrayf64 | float = 1.0, floor: float = 1.0e-8
) -> NDArrayf64:
    return x / signed_floor(diag, floor)
