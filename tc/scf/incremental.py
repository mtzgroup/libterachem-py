from terachem_util.integral import IntWrapper
from terachem_util.basis import BasisInfo
from terachem_util.typing import NDArrayf64

from attrs import define, field
import numpy as np

from collections.abc import Callable
from typing import cast


@define
class IncrementalJKIntegralWrapper:
    """Incremental J/K Fock build for SCF.

    Assumptions:
    - `j_fock` is called first and once per SCF iteration.
    - `j_fock/k_fock` call sequence and parameters do not change throughout the SCF.
    """

    intw: IntWrapper
    reset_interval: int = 8
    _cache: dict[int, tuple[NDArrayf64, NDArrayf64]] = field(factory=dict, init=False)
    _idx: int = field(default=-1, init=False)
    _iters: int = field(default=-1, init=False)

    def j_fock(self, density: NDArrayf64, fock: NDArrayf64, *args, **kwargs):
        self._idx = -1
        self._iters += 1
        if self._iters % self.reset_interval == 0:
            self._cache.clear()

        self._wrap(lambda d, f: self.intw.j_fock(d, f, *args, **kwargs), density, fock)

    def k_fock(self, density: NDArrayf64, fock: NDArrayf64, *args, **kwargs):
        self._wrap(lambda d, f: self.intw.k_fock(d, f, *args, **kwargs), density, fock)

    def _wrap(
        self,
        fn: Callable[[NDArrayf64, NDArrayf64], None],
        density: NDArrayf64,
        fock: NDArrayf64,
    ):
        self._idx += 1
        if self._idx not in self._cache:
            _d, _f = density, np.zeros_like(fock)
        else:
            _d, _f = density - self._cache[self._idx][0], self._cache[self._idx][1]
        fn(_d, _f)
        fock[...] += _f
        self._cache[self._idx] = (density, _f)

    def __getattr__(self, name: str):
        return getattr(self.intw, name)

    def cast(self) -> IntWrapper:
        return cast(IntWrapper, self)


def has_diffuse_functions(bi: BasisInfo) -> bool:
    return any(
        np.any(alpha < 0.01) for shells in bi.shells_by_angmom for _, alpha, _ in shells
    )
