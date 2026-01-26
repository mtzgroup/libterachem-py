from .basis import ShellInitializer, populate_basis_shells, BasisInfo
from .system import System, PeriodicSystem
from .linalg import canonical_orthogonalize
from .classical import nn_repulsion, nn_repulsion_grad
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
    thre_oe: float = 1e-12
    thre_jk_grad: float = 1e-11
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

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None:
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        system = self.system
        if self.periodic:
            from terachem import periodicbox

            xyzq = np.c_[system.geometry, system.charges]
            periodicbox.get_nuclear_repulsion_gradient(fr, lr, len(xyzq), xyzq, grad)
        else:
            nn_repulsion_grad(system.geometry, system.charges, grad)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ) -> NDArrayf64:
        self._setup_guard()
        hcore = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        if self.periodic:
            from terachem import periodicbox

            periodicbox.one_e_k_core(hcore)
        else:
            from terachem import intbox

            intbox.one_e_k_core(hcore)
        xyzq = np.c_[self.system.geometry, self.system.charges]
        self.onee_v(xyzq, hcore, scale_full_range, scale_long_range, omega)
        return hcore

    def onee_v(
        self,
        xyzq: NDArrayf64,
        hcore: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ):
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        if self.periodic:
            from terachem import periodicbox

            periodicbox.one_e_v_core(fr, lr, self.thre_oe, len(xyzq), xyzq, hcore)
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            intbox.one_e_v_core(fr, lr, omega, self.thre_oe, len(xyzq), xyzq, hcore)

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ):
        self._setup_guard()
        if self.periodic:
            from terachem import periodicbox

            periodicbox.one_e_k_gradient(density, grad)
        else:
            from terachem import intbox

            intbox.one_e_k_grad(density, grad)
        xyzq = np.c_[self.system.geometry, self.system.charges]
        self.onee_v_grad(
            xyzq, density, grad, ptgrad, scale_full_range, scale_long_range, omega
        )

    def onee_v_grad(
        self,
        xyzq: NDArrayf64,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ):
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        if self.periodic:
            from terachem import periodicbox

            periodicbox.one_e_v_gradient(
                fr, lr, self.thre_oe, len(xyzq), xyzq, density, grad, ptgrad
            )
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            intbox.one_e_v_grad(
                fr, lr, omega, self.thre_oe, len(xyzq), xyzq, density, grad, ptgrad
            )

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

    def overlap_grad(
        self,
        w: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        self._setup_guard()
        if self.periodic:
            from terachem import periodicbox

            periodicbox.overlap_gradient(w, grad, True)
        else:
            from terachem import intbox

            intbox.overlap_grad(w, grad)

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

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ):
        self._setup_guard()
        fr, lr = scale_full_range, scale_long_range
        # Presumably due to some hard-coded value in the pairsorter, IBoxJGrad needs to
        # be called with full range factor of 1.0 (or exactly 0.0).
        if fr >= 1e-6:
            fr, lr = 1.0, lr / fr
            _g = np.zeros_like(grad)
        else:
            fr = 0.0
            _g = grad
        thresp, thredp = self.thre_jk_grad, 0.01 * self.thredp
        if self.periodic:
            from terachem import periodicbox

            periodicbox.j_gradient_gen(
                thresp, thredp, fr, lr, density_left, density_right, _g
            )
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            intbox.j_grad_gen(
                thresp, thredp, fr, lr, omega, density_left, density_right, _g
            )
        if fr != 0.0:
            grad += _g * fr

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

    def k_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ):
        self._setup_guard()
        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.thre_jk_grad, 0.1 * self.thredp
        _g = np.zeros_like(grad)
        if self.periodic:
            from terachem import periodicbox

            sym = symmetric and p1 is p2
            periodicbox.k_gradient_gen(thresp, thredp, fr, lr, p1, p2, sym, _g)
        else:
            from terachem import intbox

            omega = self.omega if self.omega is not None and not omega else omega
            if p1 is p2:
                _k_grad = intbox.k_grad_sym if symmetric else intbox.k_grad_gen
                _k_grad(thresp, thredp, fr, lr, omega, p1, _g)
            else:
                intbox.k_grad_gen_gen(thresp, thredp, fr, lr, omega, p1, p2, _g)
        # The IntBox KGrad routines already include a factor of -0.5
        grad += _g * -2.0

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

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        self._setup_guard()
        from terachem import dftbox

        dftbox.xc_grad_ground_state(
            self.thresp, self.thredp, density, grad, self.periodic
        )

    def uxc_grad(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        self._setup_guard()
        from terachem import dftbox

        da, db = density_a, density_b
        dftbox.uxc_grad_ground_state(
            self.thresp, self.thredp, da, db, grad, self.periodic
        )
