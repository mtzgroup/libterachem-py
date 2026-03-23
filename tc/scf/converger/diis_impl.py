"""
Direct Inversion of the Iterative Subspace (DIIS) accelerator for SCF calculations
"""

from terachem_util.typing import NDArrayf64, FockLike

import numpy as np
from scipy.linalg import LinAlgError, LinAlgWarning, solve
from attrs import define, field

import logging
import warnings

logger = logging.getLogger(__name__)


@define
class DIIS[FT: FockLike]:
    """Direct Inversion of the Iterative Subspace (DIIS) accelerator

    Handles both RHF (single Fock matrix) and UHF (alpha/beta Fock matrices) cases
    """

    max_vec: int = 10
    iteration: int = field(init=False, default=-1)
    fock_history: NDArrayf64 = field(init=False)
    error_history: NDArrayf64 = field(init=False)
    B: NDArrayf64 = field(init=False)
    n_fock: int = field(init=False)
    nao: int = field(init=False)

    def _init(self, focks: FT):
        if isinstance(focks, np.ndarray):
            n_fock, fock = 1, focks
        else:
            n_fock, fock = len(focks), focks[0]  # type: ignore
        nao = fock.shape[0]
        # Fock and error vectors are stored in a circular buffer
        self.fock_history = np.zeros((self.max_vec, n_fock * nao * nao))
        self.error_history = np.zeros((self.max_vec, n_fock * nao * nao))
        self.B = np.zeros((self.max_vec + 1, self.max_vec + 1))
        self.n_fock = n_fock
        self.nao = nao

    def reset(self):
        self.iteration = -1

    @staticmethod
    def compute_error(
        fock: NDArrayf64, dm: NDArrayf64, s: NDArrayf64, x: NDArrayf64
    ) -> NDArrayf64:
        fds = fock @ dm @ s
        return x.T @ (fds - fds.T) @ x

    def add_iteration(self, focks: FT, errors: FT):
        if self.iteration == -1:
            self._init(focks)
        self.iteration += 1
        p = self.iteration % self.max_vec
        self.fock_history[p, :] = self._flatten(focks)
        self.error_history[p, :] = self._flatten(errors)

    def get_latest_dmax(self):
        # max_j |err_p,alpha,j| + |err_p,beta,j|
        err = self.error_history[self.iteration % self.max_vec, :]
        nao2 = self.nao * self.nao
        err_sum = sum(np.abs(err[i : i + nao2]) for i in range(0, len(err), nao2))
        return float(np.max(err_sum))

    def extrapolate_fock(self) -> FT:
        # Number of DIIS vectors
        n = min(self.iteration + 1, self.max_vec)
        # Index of the current DIIS vector
        p = self.iteration % self.max_vec

        # for i in [0,n), B_p,i = B_i,p = err_p @ err_i^T
        b_p = self.error_history[p, :] @ self.error_history[:n, :].T
        self.B[p, :n] = self.B[:n, p] = b_p

        if n == 1:
            return self._unflatten(self.fock_history[p, :])

        B = self.B[: n + 1, : n + 1]
        B[n, :n] = B[:n, n] = 1.0
        B[n, n] = 0.0
        rhs = np.zeros(n + 1)
        rhs[n] = 1.0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", category=LinAlgWarning)
                coeffs = solve(B, rhs, assume_a="sym")
        except (LinAlgError, LinAlgWarning):
            logger.debug(
                "DIIS extrapolation fell back to the most recent Fock matrices because "
                "the B matrix was singular or ill-conditioned"
            )
            return self._unflatten(self.fock_history[p, :])

        # Weighted sum of the previous Fock matrices
        fock_diis = np.einsum("i,i...->...", coeffs[:n], self.fock_history[:n, :])
        return self._unflatten(fock_diis)

    @staticmethod
    def _flatten(arr_or_list: FT) -> NDArrayf64:
        if isinstance(arr_or_list, np.ndarray):
            return arr_or_list.reshape(-1)
        return np.concatenate(arr_or_list, axis=None)

    def _unflatten(self, buf: NDArrayf64) -> FT:
        if self.n_fock == 1:
            return buf.reshape(self.nao, self.nao)  # type: ignore
        nao2 = self.nao * self.nao
        return [
            buf[i : i + nao2].reshape(self.nao, self.nao)
            for i in range(0, len(buf), nao2)
        ]  # type: ignore
