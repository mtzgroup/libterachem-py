from .protocol import Integrals, IntOptions
from ..context import use
from ..system import PeriodicSystem
from ..typing import NDArrayf64

from attrs import define, evolve

from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def use_dft(intw: Integrals) -> Iterator[Integrals]:
    from terachem_box import dftbox

    with use_xc_grid(intw) as intw_grid, use(dftbox):
        xc = XCIntegralWrapper(intw.opts, isinstance(intw.system, PeriodicSystem))
        yield evolve(
            intw_grid,
            xc_fock=xc.xc_fock,
            uxc_fock=xc.uxc_fock,
            xc_grad=xc.xc_grad,
            uxc_grad=xc.uxc_grad,
        )


@contextmanager
def use_xc_grid(intw: Integrals) -> Iterator[Integrals]:
    from terachem_box import gridbox
    from .grid.integrator import setup_grid

    system, bi, opts = intw.system, intw.bi, intw.opts
    with use(gridbox):
        yield evolve(intw, grid=setup_grid(system, bi.shells_by_angmom, opts))


@define(slots=False)
class XCIntegralWrapper:
    opts: IntOptions
    periodic: bool

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        from terachem_box import dftbox

        return dftbox.xc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, fock, self.periodic
        )

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        from terachem_box import dftbox

        da, db = density_a, density_b
        fa, fb = fock_a, fock_b
        return dftbox.uxc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, fa, fb, self.periodic
        )

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        from terachem_box import dftbox

        dftbox.xc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, grad, self.periodic
        )

    def uxc_grad(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem_box import dftbox

        da, db = density_a, density_b
        dftbox.uxc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, grad, self.periodic
        )
