from ..converger.eigensolver_impl import SymmetricMatrixFreeOperator
from ..converger.orbital_step_impl import apply_orbital_step_blocks
from ..orbital_response import OrbitalStepBlocks, OrbitalStepLayout
from .ah_hessian_components_impl import (
    JKCache,
    build_orbital_hessian_components,
    build_orbital_sigma_matvec_from_components,
)
from .orbital_grad_impl import OrbitalGradient, build_orbital_gradient
from .reference_intermediates import KtupqCache, ReferenceStateIntermediates
from ..ci.protocol import CIResult
from ..integrals import CASSCFIntegrals, build_casscf_integrals
from ..protocol import MOPartition
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import frozen, define, Factory

from typing import Callable, Protocol


@define
class AHInvariantCache:
    hcore: NDArrayf64 | None = None
    e_nuc: float | None = None


@frozen
class SigmaContext:
    intw: IntWrapper
    mo_coeff: NDArrayf64
    mo: MOPartition
    integrals: CASSCFIntegrals
    ci_result: CIResult
    invariants: AHInvariantCache
    hdiag_vec: NDArrayf64


class SigmaStrategy(Protocol):
    def build(
        self, ctx: SigmaContext
    ) -> tuple[Callable[[NDArrayf64], NDArrayf64], NDArrayf64 | None]: ...


@frozen
class DiagonalSigma:
    def build(self, ctx: SigmaContext):
        return build_diagonal_orbital_sigma_matvec(ctx.hdiag_vec), None


@frozen
class FDFixedRDMSigma:
    eps: float = 1e-4

    def build(self, ctx: SigmaContext):
        return build_fd_fixed_rdm_orbital_sigma_matvec(
            ctx.intw,
            ctx.mo_coeff,
            ctx.ci_result,
            ctx.mo,
            ctx.invariants,
            self.eps,
        ), None


@frozen
class AnalyticOrbitalSigma:
    scratch_interval: int = 20
    ktupq_cache: KtupqCache = Factory(
        lambda self: KtupqCache(self.scratch_interval), takes_self=True
    )

    def build(self, ctx: SigmaContext):
        jk_cache_l = JKCache(self.scratch_interval)
        jk_cache_ld = JKCache(self.scratch_interval)
        return build_analytic_orbital_sigma_matvec(
            ctx.intw,
            ctx.mo_coeff,
            ctx.integrals,
            ctx.ci_result,
            ctx.mo,
            self.ktupq_cache,
            (jk_cache_l, jk_cache_ld),
        )


def build_augmented_orbital_ah_operator(
    gradient_blocks: OrbitalStepBlocks,
    orbital_sigma_matvec: Callable[[NDArrayf64], NDArrayf64],
) -> SymmetricMatrixFreeOperator:
    g_vec, layout = gradient_blocks.x, gradient_blocks.layout

    def _matvec(v: NDArrayf64) -> NDArrayf64:
        assert v.shape == (1 + layout.size,)
        alpha = float(v[0])
        x = v[1:]
        hx = orbital_sigma_matvec(x)
        assert hx.shape == (layout.size,)

        out = np.empty_like(v)
        out[0] = float(np.dot(g_vec, x))
        out[1:] = alpha * g_vec + hx
        return out

    return SymmetricMatrixFreeOperator(size=1 + layout.size, matvec=_matvec)


def build_diagonal_orbital_sigma_matvec(
    hdiag_vec: NDArrayf64,
) -> Callable[[NDArrayf64], NDArrayf64]:
    def _matvec(x: NDArrayf64) -> NDArrayf64:
        return hdiag_vec * x

    return _matvec


def build_fd_fixed_rdm_orbital_sigma_matvec(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    ci_result: CIResult,
    mo: MOPartition,
    invariants: AHInvariantCache,
    sigma_fd_eps: float = 1.0e-4,
) -> Callable[[NDArrayf64], NDArrayf64]:
    hcore, e_nuc = _get_hcore_and_enuc(intw, invariants)
    layout = OrbitalStepLayout.from_mo(mo)

    def _orbital_sigma_fd(x: NDArrayf64) -> NDArrayf64:
        if x.shape[0] == 0:
            return x
        step_p = OrbitalStepBlocks(x * sigma_fd_eps, layout)
        step_m = OrbitalStepBlocks(x * -sigma_fd_eps, layout)

        mo_p, _ = apply_orbital_step_blocks(mo_coeff, step_p, mo)
        mo_m, _ = apply_orbital_step_blocks(mo_coeff, step_m, mo)

        grad_p = _build_gradient_fixed_rdm(intw, mo_p, hcore, e_nuc, mo, ci_result)
        grad_m = _build_gradient_fixed_rdm(intw, mo_m, hcore, e_nuc, mo, ci_result)

        gvec_p, gvec_m = grad_p.g.x, grad_m.g.x
        return -(gvec_p - gvec_m) / (2.0 * sigma_fd_eps)

    return _orbital_sigma_fd


def build_analytic_orbital_sigma_matvec(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    integrals: CASSCFIntegrals,
    ci_result: CIResult,
    mo: MOPartition,
    ktupq_cache: KtupqCache,
    jk_cache: tuple[JKCache, JKCache],
) -> tuple[Callable[[NDArrayf64], NDArrayf64], NDArrayf64]:
    reference_state = ReferenceStateIntermediates.build(
        intw, mo_coeff, integrals, mo, ci_result.opdm, ci_result.tpdm, ktupq_cache
    )
    comps = build_orbital_hessian_components(reference_state, integrals.h_frz, mo)
    sigma_matvec = build_orbital_sigma_matvec_from_components(
        intw, mo_coeff, comps, mo, jk_cache
    )
    return sigma_matvec, comps.preconditioner_diag


def _build_gradient_fixed_rdm(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    hcore: NDArrayf64,
    e_nuc: float,
    mo: MOPartition,
    ci_result: CIResult,
) -> OrbitalGradient:
    integrals = build_casscf_integrals(intw, mo, mo_coeff, hcore, e_nuc)
    return build_orbital_gradient(
        intw,
        mo_coeff,
        integrals,
        mo,
        ci_result.opdm,
        ci_result.tpdm,
    )


def _get_hcore_and_enuc(
    intw: IntWrapper,
    invariants: AHInvariantCache,
) -> tuple[NDArrayf64, float]:
    hcore = invariants.hcore
    if hcore is None:
        hcore = intw.build_hcore()
        invariants.hcore = hcore
    e_nuc = invariants.e_nuc
    if e_nuc is None:
        e_nuc = float(intw.nn_repulsion())
        invariants.e_nuc = e_nuc
    return hcore, e_nuc
