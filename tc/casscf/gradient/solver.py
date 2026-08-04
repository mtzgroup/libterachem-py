from .operator import LinearResponseOperator
from tc.scf.util import Tabulator
from terachem_util.typing import NDArrayf64

from attrs import frozen
import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres

from timeit import default_timer as timer
import logging

logger = logging.getLogger(__name__)


@frozen
class LinearSolveResult:
    solution: NDArrayf64
    converged: bool
    num_iter: int
    residual_norm: float
    residual_history: list[float]


def solve_linear_system(
    op: LinearResponseOperator,
    rhs: NDArrayf64,
    tol: float = 1.0e-7,
    max_iter: int = 100,
) -> LinearSolveResult:
    last_y = np.empty(0)

    def _apply(x: NDArrayf64) -> NDArrayf64:
        nonlocal last_y
        return (last_y := op.apply(x))

    size = op.layout.size
    assert rhs.shape == (size,), "rhs has wrong shape"
    a = LinearOperator((size, size), matvec=_apply, dtype=np.float64)  # type: ignore
    m = LinearOperator((size, size), matvec=op.precondition, dtype=np.float64)  # type: ignore

    num_iter = 0
    residual_history: list[float] = []
    time_point = timer()
    tab = Tabulator()
    tab.add_field(
        iter=("Iter", "{:5d}"), rnorm=("Rnorm", "{:13.10f}"), time=("Time", "{:5.2f}")
    )
    logger.info(tab.sprint_header())

    def _callback(_: NDArrayf64) -> None:
        nonlocal num_iter, time_point
        num_iter += 1
        rnorm = float(np.linalg.norm(rhs - last_y))
        now = timer()
        tab.add_value(iter=num_iter, rnorm=rnorm, time=now - time_point)
        logger.info(tab.sprint())
        time_point = now
        residual_history.append(rnorm)

    solution, info = lgmres(
        a,
        rhs,
        atol=tol,
        rtol=0.0,
        maxiter=max_iter,
        M=m,
        callback=_callback,
    )
    return LinearSolveResult(
        solution=solution,
        converged=info == 0,
        num_iter=num_iter,
        residual_norm=residual_history[-1],
        residual_history=residual_history,
    )
