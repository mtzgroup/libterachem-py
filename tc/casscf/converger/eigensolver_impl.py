from terachem_util.typing import NDArrayf64

from attrs import frozen
import numpy as np

from typing import Callable


@frozen
class SymmetricMatrixFreeOperator:
    size: int
    matvec: Callable[[NDArrayf64], NDArrayf64]

    def apply(self, x: NDArrayf64) -> NDArrayf64:
        assert x.shape == (self.size,), "vector has wrong shape"
        y = self.matvec(x)
        assert y.shape == (self.size,), "matvec returned wrong shape"
        return y


@frozen
class SmallestEigenpairResult:
    eigenvalue: float
    eigenvector: NDArrayf64
    converged: bool
    num_iter: int
    residual_norm: float
    num_matvec: int


def solve_smallest_eigenpair(
    op: SymmetricMatrixFreeOperator,
    tol: float = 1.0e-7,
    max_iter: int = 200,
    initial_guess: NDArrayf64 | None = None,
    diagonal_preconditioner: NDArrayf64 | None = None,
) -> SmallestEigenpairResult:
    """Minimal single-root Davidson solver for symmetric matrix-free operators."""

    n = op.size
    if initial_guess is not None:
        assert initial_guess.shape == (n,), "initial_guess has wrong shape"
    if diagonal_preconditioner is not None:
        assert diagonal_preconditioner.shape == (n,), (
            "diagonal_preconditioner has wrong shape"
        )
    max_subspace = min(n, max(8, min(32, max_iter + 1)))

    v0 = initial_guess if initial_guess is not None else _default_initial_guess(n)
    av0 = op.apply(v0)
    num_matvec = 1
    v_basis = v0[:, None]
    av_basis = av0[:, None]

    theta = float(np.dot(v0, av0))
    ritz_vec = v0
    resid_norm = float(np.linalg.norm(av0 - theta * ritz_vec))
    num_iter = 0

    for num_iter in range(1, max_iter + 1):
        theta, ritz_coeffs = _solve_projected_eigenproblem(v_basis, av_basis)
        ritz_vec = v_basis @ ritz_coeffs
        a_ritz_vec = av_basis @ ritz_coeffs
        resid = a_ritz_vec - theta * ritz_vec
        resid_norm = float(np.linalg.norm(resid))

        if resid_norm <= tol or v_basis.shape[1] >= n:
            break

        if v_basis.shape[1] >= max_subspace:
            v_basis = ritz_vec[:, None]
            av_basis = a_ritz_vec[:, None]

        correction = _find_correction(resid, v_basis, diagonal_preconditioner, theta, n)
        if correction is None:
            break

        num_matvec += 1
        v_basis = np.column_stack((v_basis, correction))
        av_basis = np.column_stack((av_basis, op.apply(correction)))

    return SmallestEigenpairResult(
        eigenvalue=theta,
        eigenvector=ritz_vec,
        converged=resid_norm <= tol,
        num_iter=num_iter,
        residual_norm=resid_norm,
        num_matvec=num_matvec,
    )


def _solve_projected_eigenproblem(
    v_basis: NDArrayf64, av_basis: NDArrayf64
) -> tuple[float, NDArrayf64]:
    projected = v_basis.T @ av_basis
    projected = 0.5 * (projected + projected.T)
    evals, evecs = np.linalg.eigh(projected)
    idx = int(np.argmin(evals))
    return float(evals[idx]), evecs[:, idx]


def _find_correction(
    resid: NDArrayf64,
    v_basis: NDArrayf64,
    diagonal_preconditioner: NDArrayf64 | None,
    theta: float,
    n: int,
) -> NDArrayf64 | None:
    """Try preconditioned residual, then raw residual, then coordinate expansion."""
    if diagonal_preconditioner is not None:
        preconditioned = _apply_diagonal_preconditioner(
            resid, diagonal_preconditioner, theta
        )
        correction = _orthonormalize_against(preconditioned, v_basis)
        if correction is not None:
            return correction

    correction = _orthonormalize_against(resid, v_basis)
    if correction is not None:
        return correction

    return _find_expansion_seed(n, v_basis)


def _default_initial_guess(size: int) -> NDArrayf64:
    if size == 1:
        return np.array([1.0], dtype=np.float64)
    # Use a full-support deterministic vector to avoid starting exactly in an
    # invariant one-dimensional subspace (e.g. a basis vector of a diagonal op).
    x = np.linspace(1.0, 2.0, size, dtype=np.float64)
    return x / np.linalg.norm(x)


def _orthonormalize_against(
    x: NDArrayf64,
    basis: NDArrayf64,
    tol: float = 1.0e-12,
) -> NDArrayf64 | None:
    if basis.size == 0:
        norm = float(np.linalg.norm(x))
        if norm <= tol:
            return None
        return x / norm

    y = x
    for _ in range(2):
        y = y - basis @ (basis.T @ y)
    norm = float(np.linalg.norm(y))
    if norm <= tol:
        return None
    return y / norm


def _find_expansion_seed(size: int, basis: NDArrayf64) -> NDArrayf64 | None:
    for i in range(size):
        e = np.zeros((size,), dtype=np.float64)
        e[i] = 1.0
        v = _orthonormalize_against(e, basis)
        if v is not None:
            return v
    return None


def _apply_diagonal_preconditioner(
    resid: NDArrayf64,
    diag: NDArrayf64,
    theta: float,
    floor: float = 1.0e-8,
) -> NDArrayf64:
    denom = diag - theta
    denom_safe = np.where(
        np.abs(denom) < floor, np.where(denom >= 0.0, floor, -floor), denom
    )
    return resid / denom_safe
