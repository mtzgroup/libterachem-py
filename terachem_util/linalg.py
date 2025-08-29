import numpy as np


def invsqrtm_spd[T: np.floating](a: np.ndarray[T]) -> np.ndarray[T]:
    """Compute A^(-1/2) for a symmetric positive-definite matrix A."""
    w, Q = np.linalg.eigh(a)
    return Q * (w**-0.5) @ Q.T
