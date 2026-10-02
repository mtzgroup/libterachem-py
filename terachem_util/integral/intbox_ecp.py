from .intbox import _xyz_q
from .protocol import Integrals, IntOptions, BuildHCore, HCoreGrad
from ..ecp import initialize_ecp
from ..system import System
from ..basis import BasisInfo
from ..typing import NDArrayf64

from attrs import define, evolve
import numpy as np

from contextlib import contextmanager
from collections.abc import Iterator
from typing import Self


@contextmanager
def use_intbox_ecp(intw: Integrals) -> Iterator[Integrals]:
    """Apply the effective core potentials carried by `intw.bi`.

    Registers the ECP terms with intbox and augments `build_hcore`/`hcore_grad`
    with the ECP contribution.
    """
    from terachem_box import intbox

    present = [(i, e) for i, e in enumerate(intw.bi.ecp) if e is not None]
    initialize_ecp(intbox, present)

    w = ECPIntegralWrapper.from_integrals(intw)
    try:
        yield evolve(intw, build_hcore=w.build_hcore, hcore_grad=w.hcore_grad)
    finally:
        intbox.clear_ecp()


@define(slots=False)
class ECPIntegralWrapper:
    opts: IntOptions
    system: System
    bi: BasisInfo
    _build_hcore: BuildHCore
    _hcore_grad: HCoreGrad

    @classmethod
    def from_integrals(cls, intw: Integrals) -> Self:
        return cls(intw.opts, intw.system, intw.bi, intw.build_hcore, intw.hcore_grad)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64:
        hcore = self._build_hcore(scale_full_range, scale_long_range, omega)
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
        self.ecp_core(xyzq, hcore, scale_full_range)
        return hcore

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        self._hcore_grad(
            density, grad, ptgrad, scale_full_range, scale_long_range, omega
        )
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
        self.ecp_grad(xyzq, density, grad, ptgrad, scale_full_range)

    def ecp_core(self, xyzq: NDArrayf64, hcore: NDArrayf64, scale: float = 1.0) -> None:
        from terachem_box import intbox

        threpq = self.opts.pq_thre * abs(scale)
        thremmecp = self.opts.thre_mmecp
        intbox.ecp_core(threpq, thremmecp, scale, xyzq, len(xyzq), hcore)

    def ecp_grad(
        self,
        xyzq: NDArrayf64,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale: float = 1.0,
    ) -> None:
        from terachem_box import intbox

        threpq = self.opts.pq_thre * abs(scale)
        thremmecp = self.opts.thre_mmecp
        intbox.ecp_grad(
            threpq, thremmecp, scale, xyzq, len(xyzq), density, grad, ptgrad
        )
