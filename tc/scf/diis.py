"""
Direct Inversion of the Iterative Subspace (DIIS) accelerator for SCF calculations
"""

from terachem_util.typing import NDArrayf64, FockLike

import numpy as np
from scipy.linalg import solve, LinAlgError
from attrs import define, field


from collections import deque
import logging
from typing import Sequence

logger = logging.getLogger(__name__)


@define
class DIIS[FT: FockLike]:
    """Direct Inversion of the Iterative Subspace (DIIS) accelerator

    Handles both RHF (single Fock matrix) and UHF (alpha/beta Fock matrices) cases
    """

    max_vec: int = 10
    fock_history: deque[Sequence[NDArrayf64]] = field(init=False)
    error_history: deque[Sequence[NDArrayf64]] = field(init=False)
    n_fock: int | None = field(init=False, default=None)

    def __attrs_post_init__(self):
        self.fock_history = deque(maxlen=self.max_vec)
        self.error_history = deque(maxlen=self.max_vec)

    def reset(self):
        self.fock_history.clear()
        self.error_history.clear()
        self.n_fock = None

    @staticmethod
    def compute_error(
        fock: NDArrayf64, dm: NDArrayf64, s: NDArrayf64, x: NDArrayf64
    ) -> NDArrayf64:
        return x.T @ (fock @ dm @ s - s @ dm @ fock) @ x

    def add_iteration(self, focks: FT, errors: FT):
        _focks = self._wrap_list(focks)
        _errors = self._wrap_list(errors)
        if len(_focks) != len(_errors):
            raise ValueError(
                "Number of Fock matrices must match number of error matrices"
            )
        if self.n_fock is None:
            self.n_fock = len(_focks)
        elif self.n_fock != len(_focks):
            raise ValueError(
                f"Inconsistent number of Fock matrices: expected {self.n_fock}, got {len(focks)}"
            )

        self.fock_history.append(_focks)
        self.error_history.append(_errors)

    def get_latest_drms(self):
        err_sum = sum(np.abs(e) for e in self.error_history[-1])
        return float(np.max(err_sum))

    def extrapolate_fock(self) -> FT:
        n = len(self.error_history)
        if n < 2:
            # Not enough history for DIIS, return most recent Fock(s)
            return self._unwrap_list(self.fock_history[-1])

        assert self.n_fock is not None
        # Build B matrix: B[i,j] = sum over all spins of <e_spin_i|e_spin_j>
        B = np.zeros((n + 1, n + 1))
        for i in range(n):
            for j in range(n):
                # Sum dot products over all spin components
                B[i, j] = sum(
                    np.vdot(self.error_history[i][spin], self.error_history[j][spin])
                    for spin in range(self.n_fock)
                )

        # Constraint: sum of coefficients = 1
        B[n, :n] = 1.0
        B[:n, n] = 1.0
        B[n, n] = 0.0

        # Right-hand side
        rhs = np.zeros(n + 1)
        rhs[n] = 1.0

        try:
            # Solve for coefficients
            coeffs = solve(B, rhs)
        except LinAlgError:
            # Fallback to most recent Fock(s) if DIIS fails
            logger.warning("DIIS extrapolation failed, using most recent Fock matrices")
            return self._unwrap_list(self.fock_history[-1])

        # Extrapolate Fock matrices
        fock_diis_list = []
        for spin in range(self.n_fock):
            fock_diis = np.zeros_like(self.fock_history[0][spin])
            for i in range(n):
                fock_diis += coeffs[i] * self.fock_history[i][spin]
            fock_diis_list.append(fock_diis)

        return self._unwrap_list(fock_diis_list)

    @staticmethod
    def _wrap_list(obj_or_list: FT) -> Sequence[NDArrayf64]:
        if isinstance(obj_or_list, np.ndarray):
            return [obj_or_list]
        return obj_or_list

    @staticmethod
    def _unwrap_list(list_of_obj: Sequence[NDArrayf64]) -> FT:
        if len(list_of_obj) == 1:
            return list_of_obj[0]  # type: ignore
        return list_of_obj  # type: ignore
