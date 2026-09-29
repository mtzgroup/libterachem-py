from .intbox import _resolve_omega
from .integral import use_integral, chained
from .protocol import (
    Integrals,
    IntOptions,
    IntegralBase,
    IntegralLayer,
    JKTerms,
)
from ..context import require_single_gpu
from ..typing import NDArrayf64

from attrs import define, evolve, field

from collections.abc import Iterator
from contextlib import contextmanager
from enum import IntEnum
from functools import partial


class DFMode(IntEnum):
    """DFIntegralMode values from intbox.h."""

    FR = 0
    LR_J = 1
    LR_K = 2
    LR_SHARED = 3
    RAW_3C = 4


def use_df_integral_for(
    aux_basis: str, terms: JKTerms = "jk", metric_thre: float = 1e-7
) -> IntegralBase:
    """`use_integral` with density-fitted J/K."""
    return chained(
        partial(use_integral, aux_basis=aux_basis),
        use_df_for(terms, metric_thre),
    )


def use_df_for(terms: JKTerms = "jk", metric_thre: float = 1e-7) -> IntegralLayer:
    assert terms in ("j", "k", "jk"), f"Invalid DF terms: {terms}"

    @contextmanager
    def use_df(intw: Integrals) -> Iterator[Integrals]:
        assert intw.aux_bi is not None, (
            "density fitting requires an auxiliary basis; "
            "use use_df_integral_for or pass aux_basis to use_integral"
        )
        w = DFIntegralWrapper(intw.opts, metric_thre)
        if "j" in terms:
            intw = evolve(intw, j_fock=w.j_fock, j_grad=w.j_grad)
        if "k" in terms:
            intw = evolve(
                intw,
                k_fock=w.k_fock,
                k_fock_mo=w.k_fock_mo,
                k_grad=w.k_grad,
                k_grad_mo=w.k_grad_mo,
            )
        yield intw

    return use_df


@define(slots=False)
class DFIntegralWrapper:
    opts: IntOptions
    metric_thre: float
    # Each long-range J/K fit uses one omega for the lifetime of the context.
    _fitted_omega: dict[DFMode, float] = field(factory=dict, init=False)

    def _fit(self, fr: float, lr: float, omega: float, lr_mode: DFMode) -> None:
        from terachem import intbox

        if lr and self._fitted_omega.get(lr_mode, omega) != omega:
            raise ValueError("DF omega cannot change within an integral context")
        thresp = min(self.opts.thre_j, self.opts.thre_k)
        if fr:
            intbox.density_fitting(
                self.metric_thre,
                thresp,
                self.opts.thre_spdp,
                1.0,
                0.0,
                0.0,
                direct_J=False,
                direct_K=False,
                decompress_Pij=False,
                use_custom_kernel_for_K=False,
                integral_mode=DFMode.FR,
            )
        if lr:
            intbox.density_fitting(
                self.metric_thre,
                thresp,
                self.opts.thre_spdp,
                0.0,
                1.0,
                omega,
                direct_J=False,
                direct_K=False,
                decompress_Pij=False,
                use_custom_kernel_for_K=False,
                integral_mode=lr_mode,
            )
            self._fitted_omega[lr_mode] = omega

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
        omega = _resolve_omega(self.opts, omega)
        self._fit(fr, lr, omega, DFMode.LR_J)
        intbox.dfj_fock_gen(
            density,
            self.opts.thre_j,
            self.opts.thre_spdp,
            fr,
            lr,
            omega,
            fock,
            direct=False,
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
        omega = _resolve_omega(self.opts, omega)
        self._fit(fr, lr, omega, DFMode.LR_K)
        intbox.dfk_fock_gen(
            density, fr, lr, fock, different_J_and_K=1, symmetric=int(symmetric_density)
        )

    def k_fock_mo(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        fock: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem import intbox

        c1, c2 = orbitals_left, orbitals_right
        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        self._fit(fr, lr, omega, DFMode.LR_K)
        n = c1.shape[1]
        intbox.dfk_fock_gen_mo(
            c1,
            c2,
            int(c1 is not c2),
            n,
            n,
            0.5 * fr,
            0.5 * lr,
            fock,
            different_J_and_K=1,
        )

    def j_grad(
        self,
        density_left: NDArrayf64,
        density_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem import intbox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        self._fit(fr, lr, omega, DFMode.LR_J)
        intbox.dfj_grad_gen(
            self.opts.thre_jk_grad,
            0.01 * self.opts.thre_spdp,
            0.5 * fr,
            0.5 * lr,
            omega,
            p1,
            p2,
            different_X_and_Y=int(p1 is not p2),
            grad=grad,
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
    ) -> None:
        from terachem import intbox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        assert symmetric or (p1 is p2), (
            "DF k_grad requires identical nonsymmetric densities"
        )
        require_single_gpu("DF K gradient")
        self._fit(fr, lr, omega, DFMode.LR_K)
        # The asymmetric flag transposes Y; contract both inputs explicitly instead.
        intbox.dfk_grad_gen(
            self.opts.thre_jk_grad,
            0.1 * self.opts.thre_spdp,
            0.5 * fr,
            0.5 * lr,
            omega,
            p1,
            p2,
            different_X_and_Y=int(p1 is not p2 or not symmetric),
            asymmetric_X_or_Y=0,
            grad=grad,
            different_J_and_K=1,
        )

    def k_grad_mo(
        self,
        orbitals_left: NDArrayf64,
        orbitals_right: NDArrayf64,
        grad: NDArrayf64,
        scale_full_range: float = 1.0,
        scale_long_range: float = 0.0,
        omega: float = 0.0,
    ) -> None:
        from terachem import intbox

        c1, c2 = orbitals_left, orbitals_right
        n, nonsym = c1.shape[1], int(c1 is not c2)
        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        self._fit(fr, lr, omega, DFMode.LR_K)
        intbox.dfk_grad_gen_mo(
            self.opts.thre_jk_grad,
            0.1 * self.opts.thre_spdp,
            0.125 * fr,
            0.125 * lr,
            omega,
            c1,
            c2,
            c1,
            c2,
            different_X1_and_X2=nonsym,
            different_Y1_and_Y2=nonsym,
            different_X_and_Y=0,
            Nocc=n,
            NMO=n,
            grad=grad,
            different_J_and_K=1,
        )
