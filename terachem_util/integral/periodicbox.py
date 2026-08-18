from .intbox import _load_intbox_methods, _tc_j_grad
from .protocol import Integrals, IntOptions
from ..context import use
from ..system import PeriodicSystem
from ..basis import BasisInfo
from ..linalg import canonical_orthogonalize
from ..typing import NDArrayf64

from attrs import define
import numpy as np

import logging
from contextlib import contextmanager
from collections.abc import Iterator

logger = logging.getLogger(__name__)


@contextmanager
def use_periodicbox(intw: Integrals) -> Iterator[Integrals]:
    from terachem import periodicbox
    from ..basis import initialize_integral_shells
    from ..periodic import setup_periodic_parameters

    system, bi, opts = intw.system, intw.bi, intw.opts
    assert isinstance(system, PeriodicSystem)
    with use(periodicbox):
        initialize_integral_shells(periodicbox, bi.shells_by_angmom)
        periodic_params = setup_periodic_parameters(
            system.cell, bi.shells_by_angmom, omega=opts.omega
        )
        periodicbox.update_coors(opts.pq_thre, system.geometry, periodic_params)
        _load_intbox_methods(intw, PeriodicIntegralWrapper(opts, system, bi))
        yield intw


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

    @staticmethod
    def _warn_omega(omega: float) -> None:
        if omega != 0.0:
            logger.warning(
                "Setting per-function omega is not supported for periodic integrals"
            )
