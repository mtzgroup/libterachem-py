from tc.casscf.converger.eigensolver_impl import (
    SymmetricMatrixFreeOperator,
    solve_smallest_eigenpair,
)

import numpy as np


def _dense_smallest_eigenpair(mat: np.ndarray) -> tuple[float, np.ndarray]:
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    idx = int(np.argmin(evals))
    return float(evals[idx]), evecs[:, idx].copy()


def test_davidson_matches_dense_on_diagonal_operator() -> None:
    diag = np.array([2.0, -3.0, 1.0, 4.0], dtype=np.float64)
    op = SymmetricMatrixFreeOperator(size=diag.size, matvec=lambda x: diag * x)

    r = solve_smallest_eigenpair(op, tol=1.0e-12, max_iter=16)

    assert r.converged
    assert np.isclose(r.eigenvalue, -3.0, atol=1.0e-12)
    assert np.isclose(np.linalg.norm(r.eigenvector), 1.0, atol=1.0e-12)
    resid = op.apply(r.eigenvector) - r.eigenvalue * r.eigenvector
    assert np.linalg.norm(resid) <= 1.0e-10


def test_davidson_matches_dense_on_small_random_symmetric_operator() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(6, 6))
    mat = 0.5 * (a + a.T)
    op = SymmetricMatrixFreeOperator(size=mat.shape[0], matvec=lambda x: mat @ x)

    r = solve_smallest_eigenpair(op, tol=1.0e-12, max_iter=32)
    eval_ref, evec_ref = _dense_smallest_eigenpair(mat)

    assert r.converged
    assert np.isclose(r.eigenvalue, eval_ref, atol=1.0e-10)
    assert np.isclose(np.linalg.norm(r.eigenvector), 1.0, atol=1.0e-10)
    assert np.isclose(abs(float(np.dot(r.eigenvector, evec_ref))), 1.0, atol=1.0e-8)


def test_davidson_reports_nonconvergence_with_tight_iteration_cap() -> None:
    diag = np.array([-2.0, -1.0, 3.0, 5.0], dtype=np.float64)
    op = SymmetricMatrixFreeOperator(size=diag.size, matvec=lambda x: diag * x)

    r = solve_smallest_eigenpair(op, tol=1.0e-14, max_iter=1)

    assert not r.converged
    assert np.isfinite(r.eigenvalue)
    assert r.eigenvector.shape == (diag.size,)
