from .intbox import _resolve_omega
from .integral import use_integral, chained
from .protocol import (
    Integrals,
    IntOptions,
    IntegralContext,
    IntegralFactory,
    JKTerms,
)
from ..typing import NDArrayf64

from attrs import define, field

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


def use_df_integral(
    aux_basis: str, terms: JKTerms = "jk", metric_thre: float = 1e-7
) -> IntegralFactory:
    """`use_integral` with density-fitted J/K."""
    return chained(
        partial(use_integral, aux_basis=aux_basis),
        use_intbox_df_for(terms, metric_thre),
    )


def use_intbox_df_for(
    terms: JKTerms = "jk", metric_thre: float = 1e-7
) -> IntegralContext:
    assert terms in ("j", "k", "jk"), f"Invalid DF terms: {terms}"

    @contextmanager
    def use_intbox_df(intw: Integrals) -> Iterator[Integrals]:
        assert intw.aux_bi is not None, (
            "density fitting requires an auxiliary basis; "
            "use use_df_integral or pass aux_basis to use_integral"
        )
        w = DFIntegralWrapper(intw.opts, metric_thre)
        if "j" in terms:
            intw.j_fock, intw.j_grad = w.j_fock, w.j_grad
        if "k" in terms:
            intw.k_fock, intw.k_grad = w.k_fock, w.k_grad
        yield intw

    return use_intbox_df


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
        from terachem import intbox, gpubox

        p1, p2 = density_left, density_right
        fr, lr = scale_full_range, scale_long_range
        omega = _resolve_omega(self.opts, omega)
        assert symmetric or (p1 is p2), (
            "DF k_grad requires identical nonsymmetric densities"
        )
        assert gpubox.GPUBox.num_gp_ustreams() == 1, (
            "DF k_grad requires a single GPU stream"
        )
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
