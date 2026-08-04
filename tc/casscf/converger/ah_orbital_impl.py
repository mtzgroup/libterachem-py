from .eigensolver_impl import SmallestEigenpairResult, solve_smallest_eigenpair
from .orbital_step_impl import build_diagonal_orbital_step
from ..ci.protocol import CIResult
from ..integrals import CASSCFIntegrals
from ..orbital_response import OrbitalStepBlocks, OrbitalStepLayout
from ..protocol import MOPartition
from ..regularization import signed_floor
from ..response.ah_sigma_impl import (
    AHInvariantCache,
    AnalyticOrbitalSigma,
    SigmaContext,
    SigmaStrategy,
    build_augmented_orbital_ah_operator,
)
from ..response.orbital_grad_impl import OrbitalGradient, build_orbital_gradient
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

import numpy as np
from attrs import define, Factory, frozen

import logging

logger = logging.getLogger(__name__)


@define
class AHDiagnostics:
    iteration: int = 0
    eigvec: NDArrayf64 | None = None
    eigval: float | None = None
    alpha: float | None = None
    eig_residual_norm: float | None = None
    eig_num_iter: int | None = None
    eig_num_matvec: int | None = None
    max_orbital_gradient: float | None = None


@define
class AHOrbitalWorkspace:
    invariants: AHInvariantCache = Factory(AHInvariantCache)
    diagnostics: AHDiagnostics = Factory(AHDiagnostics)


@frozen
class AHEigenOptions:
    hessian_floor: float = 1e-8
    eig_tol: float = 1e-7
    eig_max_iter: int = 200
    alpha_floor: float = 1e-8


@frozen
class AHOrbitalStepResult:
    step: OrbitalStepBlocks
    gradient: OrbitalGradient
    eigenpair: SmallestEigenpairResult
    alpha: float


def orbital_only_augmented_hessian_step(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo: MOPartition,
    integrals: CASSCFIntegrals,
    ci_result: CIResult,
    workspace: AHOrbitalWorkspace,
    opts: AHEigenOptions,
    sigma_strategy: SigmaStrategy | None = None,
) -> AHOrbitalStepResult:
    if sigma_strategy is None:
        sigma_strategy = AnalyticOrbitalSigma()

    grad = build_orbital_gradient(
        intw,
        mo_coeff,
        integrals,
        mo,
        ci_result.opdm,
        ci_result.tpdm,
    )
    g_blocks = grad.g
    hdiag_blocks = OrbitalStepBlocks(
        signed_floor(grad.b.x, opts.hessian_floor), grad.b.layout
    )

    layout = OrbitalStepLayout.from_mo(mo)
    ctx = SigmaContext(
        intw=intw,
        mo_coeff=mo_coeff,
        mo=mo,
        integrals=integrals,
        ci_result=ci_result,
        invariants=workspace.invariants,
        hdiag_vec=hdiag_blocks.x,
    )
    sigma, precond_diag = sigma_strategy.build(ctx)
    op = build_augmented_orbital_ah_operator(g_blocks, sigma)
    eig_guess = _build_ah_eig_initial_guess(layout)
    eig_diag = _build_ah_eig_diagonal_preconditioner(precond_diag, hdiag_blocks.x)
    eig = solve_smallest_eigenpair(
        op, opts.eig_tol, opts.eig_max_iter, eig_guess, eig_diag
    )
    alpha, step = unpack_augmented_ah_vector(eig.eigenvector, layout)
    alpha, step.x = canonicalize_augmented_step(alpha, step.x, opts.alpha_floor)
    if not np.isfinite(alpha) or not np.all(np.isfinite(step.x)):
        logger.warning("Eigenpair solver failed, using fallback diagonal step")
        step, alpha = build_diagonal_orbital_step(g_blocks, hdiag_blocks), 1.0

    _record_diagnostics(workspace.diagnostics, eig, alpha, grad.max_orbital_gradient)

    return AHOrbitalStepResult(step=step, gradient=grad, eigenpair=eig, alpha=alpha)


def canonicalize_augmented_step(
    alpha: float, x: NDArrayf64, alpha_floor: float
) -> tuple[float, NDArrayf64]:
    if abs(alpha) < alpha_floor:
        return np.nan, x
    return 1.0, -x / alpha


def _build_ah_eig_initial_guess(layout: OrbitalStepLayout) -> NDArrayf64:
    size = 1 + layout.size
    guess = np.zeros((size,), dtype=np.float64)
    guess[0] = 1.0
    return guess


def _build_ah_eig_diagonal_preconditioner(
    analytic_precond_diag: NDArrayf64 | None,
    hdiag_vec: NDArrayf64,
) -> NDArrayf64:
    diag = np.empty((1 + hdiag_vec.shape[0],), dtype=np.float64)
    diag[0] = 0.0
    diag[1:] = hdiag_vec

    # Prefer the component-based OO preconditioner diagonal when available.
    p = analytic_precond_diag
    if p is not None and p.shape == hdiag_vec.shape:
        mask = np.isfinite(p) & (np.abs(p) > 1.0e-30)
        if np.any(mask):
            diag_orb = diag[1:]
            diag_orb[mask] = 1.0 / p[mask]
    return diag


def pack_augmented_ah_vector(alpha: float, step: OrbitalStepBlocks) -> NDArrayf64:
    x = step.x
    out = np.empty((1 + step.layout.size,), dtype=np.float64)
    out[0] = alpha
    out[1:] = x
    return out


def unpack_augmented_ah_vector(
    vec: NDArrayf64, layout: OrbitalStepLayout
) -> tuple[float, OrbitalStepBlocks]:
    assert vec.shape == (1 + layout.size,), "augmented AH vector has wrong shape"
    alpha = float(vec[0])
    step = OrbitalStepBlocks(vec[1:].copy(), layout)
    return alpha, step


def _record_diagnostics(
    d: AHDiagnostics,
    eig: SmallestEigenpairResult,
    alpha: float,
    max_orbital_gradient: float,
) -> None:
    d.iteration += 1
    d.eigvec = eig.eigenvector
    d.eigval = eig.eigenvalue
    d.alpha = alpha
    d.eig_residual_norm = eig.residual_norm
    d.eig_num_iter = eig.num_iter
    d.eig_num_matvec = eig.num_matvec
    d.max_orbital_gradient = max_orbital_gradient
