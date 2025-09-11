import numpy as np
from numpy.typing import NDArray


def invsqrtm_spd[T: np.floating](a: NDArray[T]) -> NDArray[T]:
    """Compute A^(-1/2) for a symmetric positive-definite matrix A."""
    w, Q = np.linalg.eigh(a)
    return (Q * (w**-0.5) @ Q.T).astype(a.dtype)
