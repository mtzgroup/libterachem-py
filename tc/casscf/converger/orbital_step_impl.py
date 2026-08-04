from ..orbital_response import OrbitalStepBlocks, build_kappa_from_step
from ..protocol import MOPartition
from ..regularization import signed_floor
from terachem_util.typing import NDArrayf64

from scipy.linalg import expm

from typing import cast


def apply_orbital_step(
    mo_coeff: NDArrayf64,
    g_blocks: OrbitalStepBlocks,
    hdiag_blocks: OrbitalStepBlocks,
    mo: MOPartition,
    hessian_floor: float,
) -> tuple[NDArrayf64, NDArrayf64]:
    step = build_diagonal_orbital_step(g_blocks, hdiag_blocks, hessian_floor)
    return apply_orbital_step_blocks(mo_coeff, step, mo)


def build_diagonal_orbital_step(
    g_blocks: OrbitalStepBlocks,
    hdiag_blocks: OrbitalStepBlocks,
    hessian_floor: float | None = None,
) -> OrbitalStepBlocks:
    g, h = g_blocks.x, hdiag_blocks.x
    if hessian_floor is not None:
        h = signed_floor(h, hessian_floor)
    return OrbitalStepBlocks(-g / h, g_blocks.layout)


def apply_orbital_step_blocks(
    mo_coeff: NDArrayf64, step: OrbitalStepBlocks, mo: MOPartition
) -> tuple[NDArrayf64, NDArrayf64]:
    kappa = build_kappa_from_step(step, mo)
    u = expm(kappa)
    mo_new = mo_coeff @ u.T
    return mo_new, cast(NDArrayf64, u)
