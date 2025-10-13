import numpy as np
from numpy.typing import NDArray

from .typing import NDArrayf64


def invsqrtm_spd[T: np.floating](a: NDArray[T]) -> NDArray[T]:
    """Compute A^(-1/2) for a symmetric positive-definite matrix A."""
    w, Q = np.linalg.eigh(a)
    return (Q * (w**-0.5) @ Q.T).astype(a.dtype)


def diagonalize_fock(fock: NDArrayf64, x: NDArrayf64) -> tuple[NDArrayf64, NDArrayf64]:
    """Solve the Roothaan-Hall equations by diagonalizing the Fock matrix
    in an orthonormal basis. Returns orbital energies and MO coefficients.
    """
    fockp = x @ fock @ x
    evals, cp = np.linalg.eigh(fockp)
    c = x @ cp
    return evals, c


def build_density(c: NDArrayf64, nocc: int, restricted: bool = True) -> NDArrayf64:
    """Build density matrix from MO coefficients."""
    c_occ = c[:, :nocc]
    den = c_occ @ c_occ.T
    if restricted:
        den *= 2
    return den
