from .basis import BasisInfo
from .system import System, PeriodicSystem
from .linalg import canonical_orthogonalize
from .classical import nn_repulsion, nn_repulsion_grad
from .context import use, ensure_gpubox
from .typing import NDArrayf64

from attrs import define, Factory, evolve
import numpy as np

from contextlib import contextmanager, ExitStack
from logging import getLogger
from typing import Iterator, Protocol, Callable, Self

logger = getLogger(__name__)


def thre_all_or(default: float, *, scale: float = 1.0):
    return Factory(
        lambda self: (
            min(self.thre_all * scale, default)
            if self.thre_all is not None
            else default
        ),
        takes_self=True,
    )


@define
class IntOptions:
    thre_all: float | None = None
    pq_thre: float = thre_all_or(1e-15, scale=0.01)
    w_thre: float = thre_all_or(1e-11)
    thre_oe: float = thre_all_or(1e-12, scale=0.1)
    thre_j: float = thre_all_or(1e-11)
    thre_k: float = thre_all_or(1e-11)
    thre_xc: float = thre_all_or(1e-11)  # known as B_THRE in TeraChem
    thre_jk_grad: float = thre_all_or(1e-11)
    thre_spdp: float = 1e-5
    omega: float | None = None
    grid_type: int = 1

    def double(self) -> Self:
        return evolve(self, thre_spdp=min(self.thre_j, self.thre_k))


class IntWrapper(Protocol):
    """Unified interface for integral boxes."""

    @property
    def system(self) -> System: ...
    @property
    def bi(self) -> BasisInfo: ...

    def nn_repulsion(
        self, scale_full_range: float = 1.0, scale_long_range: float = 0.0
    ) -> float: ...

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None: ...

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64: ...

    def onee_v(
        self,
        xyzq: NDArrayf64,
        hcore: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def onee_v_grad(
        self,
        xyzq: NDArrayf64,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]: ...

    def overlap_grad(self, w: NDArrayf64, grad: NDArrayf64) -> None: ...

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None: ...

    def k_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None: ...

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]: ...

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]: ...

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None: ...

    def uxc_grad(
        self, density_a: NDArrayf64, density_b: NDArrayf64, grad: NDArrayf64
    ) -> None: ...


@contextmanager
def use_integral(
    system: System,
    basis: str,
    dft: bool = False,
    opts: IntOptions | None = None,
) -> Iterator[IntWrapper]:
    opts = opts or IntOptions()
    bi = BasisInfo.from_basis_file(basis, system.atm_names)
    ensure_gpubox()
    with ExitStack() as stack:
        if dft:
            stack.enter_context(use_dft(system, bi, opts.grid_type, opts.w_thre))
        if isinstance(system, PeriodicSystem):
            stack.enter_context(use_periodicbox(system, bi, opts.pq_thre, opts.omega))
            yield PeriodicIntegralWrapper(opts, system, bi)
        else:
            stack.enter_context(use_intbox(system, bi, opts.pq_thre))
            yield IntegralWrapper(opts, system, bi)


@contextmanager
def use_intbox(system: System, bi: BasisInfo, pq_thre: float) -> Iterator[None]:
    from terachem import intbox
    from .basis import initialize_integral_shells

    with use(intbox):
        initialize_integral_shells(intbox, bi.shells_by_angmom)
        intbox.update_coors(pq_thre, system.geometry)
        yield


@contextmanager
def use_periodicbox(
    system: PeriodicSystem, bi: BasisInfo, pq_thre: float, omega: float | None
) -> Iterator[None]:
    from terachem import periodicbox
    from .basis import initialize_integral_shells
    from .periodic import setup_periodic_parameters

    with use(periodicbox):
        initialize_integral_shells(periodicbox, bi.shells_by_angmom)
        periodic_params = setup_periodic_parameters(
            system.cell, bi.shells_by_angmom, omega=omega
        )
        periodicbox.update_coors(pq_thre, system.geometry, periodic_params)
        yield


@contextmanager
def use_dft(
    system: System, bi: BasisInfo, grid_type: int, w_thre: float
) -> Iterator[None]:
    from terachem import gridbox, dftbox
    from .dft import setup_grid

    with use(gridbox, dftbox):
        setup_grid(system, bi.shells_by_angmom, grid_type, w_thre)
        yield


@define(slots=False)
class IntegralWrapper:
    opts: IntOptions
    system: System
    bi: BasisInfo

    def nn_repulsion(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> float:
        return nn_repulsion(self.system.geometry, self.system.charges)

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None:
        nn_repulsion_grad(self.system.geometry, self.system.charges, grad)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ) -> NDArrayf64:
        from terachem import intbox

        hcore = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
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
        omega: float = 0.0,
    ):
        from terachem import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        intbox.one_e_v_core(fr, lr, omega, self.opts.thre_oe, len(xyzq), xyzq, hcore)

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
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
        omega: float = 0.0,
    ):
        from terachem import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        intbox.one_e_v_grad(
            fr, lr, omega, self.opts.thre_oe, len(xyzq), xyzq, density, grad, ptgrad
        )

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]:
        s = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        from terachem import intbox

        intbox.overlap(s)
        x = canonical_orthogonalize(s)
        return s, x

    def overlap_grad(
        self,
        w: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem import intbox

        intbox.overlap_grad(w, grad)

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        intbox.j_fock_gen(
            self.opts.thre_j, self.opts.thre_spdp, fr, lr, omega, density, fock
        )

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import intbox

        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.01 * self.opts.thre_spdp
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        _tc_j_grad(
            fr,
            lr,
            grad,
            lambda fr, lr, _g: intbox.j_grad_gen(
                thresp, thredp, fr, lr, omega, density_left, density_right, _g
            ),
        )

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None:
        from terachem import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        (intbox.k_fock_sym if symmetric_density else intbox.k_fock_gen)(
            self.opts.thre_k, self.opts.thre_spdp, fr, lr, omega, density, fock
        )

    def k_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import intbox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.1 * self.opts.thre_spdp
        omega = self.opts.omega if self.opts.omega is not None and not omega else omega
        _g = np.zeros_like(grad)
        if p1 is p2:
            _k_grad = intbox.k_grad_sym if symmetric else intbox.k_grad_gen
            _k_grad(thresp, thredp, fr, lr, omega, p1, _g)
        else:
            intbox.k_grad_gen_gen(thresp, thredp, fr, lr, omega, p1, p2, _g)
        # The IntBox KGrad routines already include a factor of -0.5
        grad += _g * -2.0

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        from terachem import dftbox

        return dftbox.xc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, fock, False
        )

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        from terachem import dftbox

        da, db = density_a, density_b
        fa, fb = fock_a, fock_b
        return dftbox.uxc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, fa, fb, False
        )

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        from terachem import dftbox

        dftbox.xc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, grad, False
        )

    def uxc_grad(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem import dftbox

        da, db = density_a, density_b
        dftbox.uxc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, grad, False
        )


@define(slots=False)
class PeriodicIntegralWrapper:
    opts: IntOptions
    system: PeriodicSystem
    bi: BasisInfo

    def nn_repulsion(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> float:
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        xyzq = np.c_[self.system.geometry, self.system.charges]
        return periodicbox.get_nuclear_repulsion(fr, lr, len(xyzq), xyzq)

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None:
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        xyzq = np.c_[self.system.geometry, self.system.charges]
        periodicbox.get_nuclear_repulsion_gradient(fr, lr, len(xyzq), xyzq, grad)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> NDArrayf64:
        from terachem import periodicbox

        hcore = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        periodicbox.one_e_k_core(hcore)
        xyzq = np.c_[self.system.geometry, self.system.charges]
        self.onee_v(xyzq, hcore, scale_full_range, scale_long_range, omega)
        return hcore

    def onee_v(
        self,
        xyzq: NDArrayf64,
        hcore: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        self._warn_omega(omega)
        periodicbox.one_e_v_core(fr, lr, self.opts.thre_oe, len(xyzq), xyzq, hcore)

    def hcore_grad(
        self,
        density: NDArrayf64,
        grad: NDArrayf64,
        ptgrad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import periodicbox

        periodicbox.one_e_k_gradient(density, grad)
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
        omega: float = 0.0,
    ):
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        self._warn_omega(omega)
        periodicbox.one_e_v_gradient(
            fr, lr, self.opts.thre_oe, len(xyzq), xyzq, density, grad, ptgrad
        )

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]:
        s = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        from terachem import periodicbox

        periodicbox.overlap(s)
        x = canonical_orthogonalize(s)
        return s, x

    def overlap_grad(
        self,
        w: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem import periodicbox

        periodicbox.overlap_gradient(w, grad, True)

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        self._warn_omega(omega)
        periodicbox.j_fock_gen(
            self.opts.thre_j, self.opts.thre_spdp, fr, lr, density, fock
        )

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.01 * self.opts.thre_spdp
        self._warn_omega(omega)
        _tc_j_grad(
            fr,
            lr,
            grad,
            lambda fr, lr, _g: periodicbox.j_gradient_gen(
                thresp, thredp, fr, lr, density_left, density_right, _g
            ),
        )

    def k_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
        *,
        symmetric_density: bool = True,
    ) -> None:
        from terachem import periodicbox

        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_k, self.opts.thre_spdp
        self._warn_omega(omega)
        periodicbox.k_fock_gen(thresp, thredp, fr, lr, density, symmetric_density, fock)

    def k_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        symmetric: bool,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ):
        from terachem import periodicbox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.1 * self.opts.thre_spdp
        self._warn_omega(omega)
        _g = np.zeros_like(grad)
        sym = symmetric and p1 is p2
        periodicbox.k_gradient_gen(thresp, thredp, fr, lr, p1, p2, sym, _g)
        # The IntBox KGrad routines already include a factor of -0.5
        grad += _g * -2.0

    def xc_fock(self, density: NDArrayf64, fock: NDArrayf64) -> tuple[float, float]:
        from terachem import dftbox

        return dftbox.xc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, fock, True
        )

    def uxc_fock(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        fock_a: NDArrayf64,
        fock_b: NDArrayf64,
    ) -> tuple[float, float]:
        from terachem import dftbox

        da, db = density_a, density_b
        fa, fb = fock_a, fock_b
        return dftbox.uxc_fock_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, fa, fb, True
        )

    def xc_grad(self, density: NDArrayf64, grad: NDArrayf64) -> None:
        from terachem import dftbox

        dftbox.xc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, density, grad, True
        )

    def uxc_grad(
        self,
        density_a: NDArrayf64,
        density_b: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem import dftbox

        da, db = density_a, density_b
        dftbox.uxc_grad_ground_state(
            self.opts.thre_xc, self.opts.thre_spdp, da, db, grad, True
        )

    @staticmethod
    def _warn_omega(omega: float) -> None:
        if omega != 0.0:
            logger.warning(
                "Setting per-function omega is not supported for periodic integrals"
            )


def _tc_j_grad(
    fr: float,
    lr: float,
    grad: NDArrayf64,
    fn: Callable[[float, float, NDArrayf64], None],
) -> None:
    # Presumably due to some hard-coded value in the pairsorter, IBoxJGrad needs to
    # be called with full range factor of 1.0 (or exactly 0.0).
    if fr >= 1e-6:
        fr, lr = 1.0, lr / fr
        _g = np.zeros_like(grad)
    else:
        fr = 0.0
        _g = grad
    fn(fr, lr, _g)
    if fr != 0.0:
        grad += _g * fr
