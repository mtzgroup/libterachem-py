from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import define, field


@define
class MacroDIIS:
    max_vec: int = 10
    _coeff_history: list[NDArrayf64] = field(init=False, factory=list)
    _error_history: list[NDArrayf64] = field(init=False, factory=list)
    _coeff_shape: tuple[int, ...] | None = field(init=False, default=None)

    def reset(self) -> None:
        self._coeff_history.clear()
        self._error_history.clear()
        self._coeff_shape = None

    def add_iteration(self, coeff: NDArrayf64, error: NDArrayf64) -> None:
        if self._coeff_shape is None:
            self._coeff_shape = coeff.shape

        self._coeff_history.append(coeff.reshape((-1,)).copy())
        self._error_history.append(error.reshape((-1,)).copy())

        if len(self._coeff_history) > self.max_vec:
            self._coeff_history.pop(0)
            self._error_history.pop(0)

    def extrapolate(self) -> NDArrayf64:
        n = len(self._coeff_history)
        assert n > 0, "DIIS history is empty"
        if n == 1:
            return self._coeff_history[-1].reshape(self._coeff_shape)  # type: ignore[arg-type]

        b = np.zeros((n + 1, n + 1), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                b[i, j] = float(np.dot(self._error_history[i], self._error_history[j]))
        b[n, :n] = 1.0
        b[:n, n] = 1.0

        rhs = np.zeros((n + 1,), dtype=np.float64)
        rhs[n] = 1.0

        try:
            coeffs = np.linalg.solve(b, rhs)[:n]
        except np.linalg.LinAlgError:
            return self._coeff_history[-1].reshape(self._coeff_shape)  # type: ignore[arg-type]

        out = np.zeros_like(self._coeff_history[0])
        for i, ci in enumerate(coeffs):
            out += ci * self._coeff_history[i]
        return out.reshape(self._coeff_shape)  # type: ignore[arg-type]
