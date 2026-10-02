from .protocol import Integrals, IntOptions
from ..context import use
from ..system import System
from ..basis import BasisInfo
from ..linalg import canonical_orthogonalize
from ..classical import nn_repulsion, nn_repulsion_grad
from ..typing import NDArrayf64, NDArrayInt

from attrs import define, evolve
import numpy as np

from contextlib import contextmanager, ExitStack
from collections.abc import Iterator, Callable


@contextmanager
def use_intbox(intw: Integrals) -> Iterator[Integrals]:
    from terachem_box import intbox
    from ..basis import initialize_integral_shells, initialize_auxbasis_shells

    system, bi, opts = intw.system, intw.bi, intw.opts
    with use(intbox), ExitStack() as stack:
        initialize_integral_shells(intbox, bi.shells_by_angmom)
        if intw.aux_bi is not None:
            intbox.startup_auxiliary()
            stack.callback(intbox.clear_auxiliary, True)
            initialize_auxbasis_shells(intbox, intw.aux_bi.shells_by_angmom)
        intbox.update_coors(opts.pq_thre, system.geometry)
        yield _load_intbox_methods(intw, IntegralWrapper(opts, system, bi))


def _load_intbox_methods(intw: Integrals, w) -> Integrals:
    return evolve(
        intw,
        nn_repulsion=w.nn_repulsion,
        nn_repulsion_grad=w.nn_repulsion_grad,
        build_hcore=w.build_hcore,
        onee_v=w.onee_v,
        hcore_grad=w.hcore_grad,
        onee_v_grad=w.onee_v_grad,
        compute_overlap=w.compute_overlap,
        overlap_grad=w.overlap_grad,
        j_fock=w.j_fock,
        j_grad=w.j_grad,
        k_fock=w.k_fock,
        k_grad=w.k_grad,
    )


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
        return nn_repulsion(*_xyz_q(self.system, self.bi))

    def nn_repulsion_grad(
        self,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
    ) -> None:
        nn_repulsion_grad(*_xyz_q(self.system, self.bi), grad)

    def build_hcore(
        self,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,  # for intbox only
    ) -> NDArrayf64:
        from terachem_box import intbox

        hcore = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        intbox.one_e_k_core(hcore)
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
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
        from terachem_box import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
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
        from terachem_box import intbox

        intbox.one_e_k_grad(density, grad)
        xyzq = np.c_[*_xyz_q(self.system, self.bi)]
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
        from terachem_box import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        intbox.one_e_v_grad(
            fr, lr, omega, self.opts.thre_oe, len(xyzq), xyzq, density, grad, ptgrad
        )

    def compute_overlap(self) -> tuple[NDArrayf64, NDArrayf64]:
        s = np.zeros((self.bi.nao_cart, self.bi.nao_cart))
        from terachem_box import intbox

        intbox.overlap(s)
        x = canonical_orthogonalize(s, self.opts.xtol)
        return s, x

    def overlap_grad(
        self,
        w: NDArrayf64,
        grad: NDArrayf64,
    ) -> None:
        from terachem_box import intbox

        intbox.overlap_grad(w, grad)

    def j_fock(
        self,
        density: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem_box import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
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
        from terachem_box import intbox

        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.01 * self.opts.thre_spdp
        omega = _resolve_omega(self.opts, omega)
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
        from terachem_box import intbox

        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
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
        from terachem_box import intbox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        thresp, thredp = self.opts.thre_jk_grad, 0.1 * self.opts.thre_spdp
        omega = _resolve_omega(self.opts, omega)
        _g = np.zeros_like(grad)
        if p1 is p2:
            _k_grad = intbox.k_grad_sym if symmetric else intbox.k_grad_gen
            _k_grad(thresp, thredp, fr, lr, omega, p1, _g)
        else:
            intbox.k_grad_gen_gen(thresp, thredp, fr, lr, omega, p1, p2, _g)
        # The IntBox KGrad routines already include a factor of -0.5
        grad += _g * -2.0


def _xyz_q(mol: System, bi: BasisInfo) -> tuple[NDArrayf64, NDArrayInt]:
    return mol.geometry, bi.effective_charges(mol)


def _tc_j_grad(
    fr: float,
    lr: float,
    grad: NDArrayf64,
    fn: Callable[[float, float, NDArrayf64], None],
) -> None:
    # Presumably due to some hard-coded value in the pairsorter, IBoxJGrad needs to
    # be called with full range factor of 1.0 (or exactly 0.0).
    if abs(fr) < 1e-6:
        fn(0.0, lr, grad)
    else:
        _g = np.zeros_like(grad)
        fn(1.0, lr / abs(fr), _g)
        grad += _g * fr


def _resolve_omega(opts: IntOptions, omega: float) -> float:
    return opts.omega if opts.omega is not None and not omega else omega
