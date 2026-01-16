from .basis import ShellInitializer, populate_basis_shells, BasisInfo
from .system import System, PeriodicSystem
from .linalg import canonical_orthogonalize
from .classical import nn_repulsion
from .context import use, TCBox
from .typing import NDArrayf64

from attrs import define, field
import numpy as np

from contextlib import contextmanager
from typing import Iterator, Self


@define
class IntWrapper:
    """Unified interface for integral boxes."""

    pq_thre: float = 1e-15
    thresp: float = 0.0
    thredp: float = 0.0
    omega: float | None = None
    grid_type: int = 1

    box: ShellInitializer = field(init=False)
    periodic: bool = field(init=False)
    system: System = field(init=False)
    bi: BasisInfo = field(init=False)

    @contextmanager
    def use_for(self, system: System, basis: str, dft: bool = False) -> Iterator[Self]:
        if isinstance(system, PeriodicSystem):
            from terachem import periodicbox as intbox
        else:
            from terachem import intbox
        boxes: list[TCBox] = [intbox]
        if dft:
            from terachem import gridbox, dftbox

            boxes.extend([gridbox, dftbox])

        with use(*boxes):
            self.box = intbox
            self._setup(basis, system, dft)
            yield self

    def _setup(self, basis: str, system: System, dft: bool = False) -> BasisInfo:
        self.system = system
        self.bi = populate_basis_shells(self.box, basis, system.atm_names)
        if isinstance(system, PeriodicSystem):
            from terachem import periodicbox
            from .periodic import setup_periodic_parameters

            assert self.box is periodicbox
            self.periodic = True
            periodic_params = setup_periodic_parameters(
                system.cell, self.bi.shells_by_angmom, omega=self.omega
            )
            periodicbox.update_coors(self.pq_thre, system.geometry, periodic_params)
        else:
            from terachem import intbox

            assert self.box is intbox
            self.periodic = False
            intbox.update_coors(self.pq_thre, system.geometry)
        if dft:
            from .dft import setup_grid

            setup_grid(system, self.bi.shells_by_angmom, self.grid_type)
        return self.bi

    def _setup_guard(self):
        if not hasattr(self, "box"):
            raise ValueError(
                "You must be in the IntWrapper().use_for() context to use this method"
            )

    def nn_repulsion(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> float:
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        system = self.system
        if self.periodic:
            from terachem import periodicbox

            xyzq = np.c_[system.geometry, system.charges]
            return periodicbox.get_nuclear_repulsion(fr, lr, len(xyzq), xyzq)
        else:
            return nn_repulsion(system.geometry, system.charges)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ) -> NDArrayf64:
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        hcore = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        xyzq = np.c_[self.system.geometry, self.system.charges]
        if self.periodic:
            from terachem import periodicbox

            periodicbox.one_e_k_core(hcore)
            periodicbox.one_e_v_core(fr, lr, self.pq_thre, len(xyzq), xyzq, hcore)
        else:
            from terachem import intbox

            intbox.one_e_k_core(hcore)
            omega = self.omega if self.omega is not None and not omega else omega
            intbox.one_e_v_core(fr, lr, omega, self.pq_thre, len(xyzq), xyzq, hcore)
        return hcore

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]:
        self._setup_guard()
        s = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        if self.periodic:
            from terachem import periodicbox

            periodicbox.overlap(s)
        else:
            from terachem import intbox

            intbox.overlap(s)
        x = canonical_orthogonalize(s)
        return s, x

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ) -> None:
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        if self.periodic:
            from terachem import periodicbox

            periodicbox.j_fock_gen(self.thresp, self.thredp, fr, lr, density, fock)
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            intbox.j_fock_gen(self.thresp, self.thredp, fr, lr, omega, density, fock)

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
        *,
        symmetric_density: bool = True,
    ) -> None:
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        if self.periodic:
            from terachem import periodicbox

            periodicbox.k_fock_gen(
                self.thresp, self.thredp, fr, lr, density, symmetric_density, fock
            )
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            (intbox.k_fock_sym if symmetric_density else intbox.k_fock_gen)(
                self.thresp, self.thredp, fr, lr, omega, density, fock
            )

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        self._setup_guard()
        from terachem import dftbox

        return dftbox.xc_fock_ground_state(
            self.thresp, self.thredp, density, fock, self.periodic
        )

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        self._setup_guard()
        from terachem import dftbox

        da, db = density_a, density_b
        fa, fb = fock_a, fock_b
        return dftbox.uxc_fock_ground_state(
            self.thresp, self.thredp, da, db, fa, fb, self.periodic
        )
