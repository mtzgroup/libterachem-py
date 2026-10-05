import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from .typing import NDArrayf64, FockLike

import importlib.util
import logging

logger = logging.getLogger(__name__)

HAS_CUPY = importlib.util.find_spec("cupy") is not None
N_EIGH_GPU = 128 if HAS_CUPY else np.inf


def canonical_orthogonalize[T: np.floating](
    s: NDArray[T], xtol: float = 0.0
) -> NDArray[T]:
    """Compute the canonical orthogonalizer X (nao x nmo) from overlap matrix S,
    dropping eigenvectors of S with eigenvalues below `xtol`.
    """
    w, Q = eigh_maybe_gpu(s)
    keep = w >= xtol
    if n_drop := len(w) - int(keep.sum()):
        logger.warning(
            f"{n_drop} of {len(w)} overlap eigenvalues are below xtol = {xtol:.1e};"
            " removing the linearly dependent combinations"
        )
    return (Q[:, keep] * (w[keep] ** -0.5)).astype(s.dtype)


def diagonalize_fock(fock: NDArrayf64, x: NDArrayf64) -> tuple[NDArrayf64, NDArrayf64]:
    """Solve the Roothaan-Hall equations by diagonalizing the Fock matrix
    in an orthonormal basis. Returns orbital energies and MO coefficients.
    """
    fockp = x.T @ fock @ x
    evals, cp = eigh_maybe_gpu(fockp, overwrite_a=True)
    c = x @ cp
    return evals, c


def gram[T: FockLike](g: T) -> T:
    if isinstance(g, np.ndarray):
        return g @ g.T
    return tuple(x @ x.T for x in g)  # type: ignore


def factor_symmetric(
    a: NDArrayf64, tol: float = 1e-12
) -> tuple[NDArrayf64, NDArrayf64]:
    """Factor symmetric a as L Rᵀ, dropping eigenvalues with |w| <= tol.
    R is L exactly when there is no significant negative eigenvalue.
    """
    w, v = eigh_maybe_gpu(a)
    keep = np.abs(w) > tol
    w, left = w[keep], v[:, keep] * np.sqrt(np.abs(w[keep]))
    if (w > 0).all():
        return left, left
    return left, left * np.sign(w)


def eigh_maybe_gpu[T: np.floating](
    a: NDArray[T], overwrite_a: bool = False
) -> tuple[NDArray[T], NDArray[T]]:
    if a.shape[0] >= N_EIGH_GPU:
        return eigh_gpu(a)
    return eigh(a, overwrite_a=overwrite_a)


def eigh[T: np.floating](
    a: NDArray[T], overwrite_a: bool = False
) -> tuple[NDArray[T], NDArray[T]]:
    return scipy.linalg.eigh(
        a, check_finite=False, overwrite_a=overwrite_a, driver="evd"
    )


def eigh_gpu[T: np.floating](a: NDArray[T]) -> tuple[NDArray[T], NDArray[T]]:
    import cupy as cp

    a_dev = cp.asarray(a)
    evals_dev, cp_dev = cp.linalg.eigh(a_dev)
    return cp.asnumpy(evals_dev), cp.asnumpy(cp_dev)


def asarray[T: np.floating](
    a: NDArray[T], *, device_like: NDArray[T] | None = None
) -> NDArray[T]:
    if not HAS_CUPY:
        return np.asarray(a)
    import cupy as cp

    xp = cp.get_array_module(device_like) if device_like is not None else cp
    return xp.asarray(a)


def asnumpy[T: np.floating](a: NDArray[T]) -> NDArray[T]:
    if not HAS_CUPY:
        return a
    import cupy as cp

    return cp.asnumpy(a)
