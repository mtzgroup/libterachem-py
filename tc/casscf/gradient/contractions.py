from .protocol import (
    CASSCFLagrangian,
    GradientContributions,
)
from .relaxed_density import RelaxedDensity
from ..protocol import MOPartition
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64

import numpy as np


def build_gradient_contributions(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo: MOPartition,
    natom: int,
    state_average_tpdm: NDArrayf64,
    density: RelaxedDensity,
    lagrangian: CASSCFLagrangian,
) -> GradientContributions:
    return GradientContributions(
        nuclear=build_nuclear_gradient(intw, natom),
        core=build_core_gradient(intw, mo_coeff, density.effective_opdm, natom),
        coulomb=build_coulomb_gradient(
            intw,
            mo_coeff,
            mo,
            density,
            lagrangian.orbital_multiplier_matrix,
            state_average_tpdm,
            natom,
        ),
        exchange=build_exchange_gradient(
            intw,
            mo_coeff,
            mo,
            density,
            natom,
        ),
        overlap=build_overlap_gradient(intw, mo_coeff, lagrangian.mo_matrix, natom),
    )


def build_nuclear_gradient(
    intw: IntWrapper,
    natom: int,
) -> NDArrayf64:
    grad = np.zeros((natom, 3), dtype=np.float64)
    intw.nn_repulsion_grad(grad)
    return grad


def build_core_gradient(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    effective_opdm: NDArrayf64,
    natom: int,
) -> NDArrayf64:
    grad = np.zeros((natom, 3), dtype=np.float64)
    ptgrad = np.zeros_like(grad)
    density_ao = transform_mo_density(mo_coeff, effective_opdm)
    intw.hcore_grad(density_ao, grad, ptgrad)
    grad += ptgrad
    return grad


def build_coulomb_gradient(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo: MOPartition,
    density: RelaxedDensity,
    orbital_multiplier_matrix: NDArrayf64,
    state_average_tpdm: NDArrayf64,
    natom: int,
    eig_threshold: float = 1.0e-12,
) -> NDArrayf64:
    grad = np.zeros((natom, 3), dtype=np.float64)
    active = mo.space[1]
    c_active = mo_coeff[:, active]
    inactive_density_mo = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    inactive_density_mo[: mo.n_closed, : mo.n_closed] = 2.0 * np.eye(
        mo.n_closed, dtype=np.float64
    )
    target_active_full = np.zeros_like(density.target_full_opdm)
    target_active_full[active, active] = density.target_rdms.opdm

    target_density_ao = transform_mo_density(mo_coeff, density.target_full_opdm)
    target_active_density_ao = transform_mo_density(mo_coeff, target_active_full)
    intw.j_grad(target_density_ao, target_density_ao, grad)
    intw.j_grad(target_active_density_ao, target_active_density_ao, grad, -1.0)

    if (
        np.linalg.norm(density.orbital_response_opdm) > 0.0
        and np.linalg.norm(density.state_average_full_opdm) > 0.0
    ):
        dt_ao = transform_mo_density(mo_coeff, density.orbital_response_opdm)
        dsa_ao = transform_mo_density(mo_coeff, density.state_average_full_opdm)
        intw.j_grad(dt_ao, dsa_ao, grad)
        intw.j_grad(dsa_ao, dt_ao, grad)

    if (
        np.linalg.norm(density.orbital_response_sa_opdm) > 0.0
        and np.linalg.norm(density.state_average_active_full_opdm) > 0.0
    ):
        dta_ao = transform_mo_density(mo_coeff, density.orbital_response_sa_opdm)
        dsaa_ao = transform_mo_density(mo_coeff, density.state_average_active_full_opdm)
        intw.j_grad(dta_ao, dsaa_ao, grad, -1.0)
        intw.j_grad(dsaa_ao, dta_ao, grad, -1.0)

    if mo.n_closed > 0 and np.linalg.norm(density.ci_response_full_opdm) > 0.0:
        inactive_density_ao = transform_mo_density(mo_coeff, inactive_density_mo)
        ci_response_ao = transform_mo_density(mo_coeff, density.ci_response_full_opdm)
        intw.j_grad(inactive_density_ao, ci_response_ao, grad)
        intw.j_grad(ci_response_ao, inactive_density_ao, grad)

    for eigval, _, pair_density_ao in iter_active_pair_densities(
        c_active,
        density.effective_tpdm,
        threshold=eig_threshold,
    ):
        intw.j_grad(pair_density_ao, pair_density_ao, grad, 0.5 * eigval)

    if state_average_tpdm.size and np.linalg.norm(orbital_multiplier_matrix) > 0.0:
        z_active_rows = orbital_multiplier_matrix[active, :]
        for eigval, pair_density_mo, pair_density_ao in iter_active_pair_densities(
            c_active,
            state_average_tpdm,
            threshold=eig_threshold,
        ):
            bpair_mo = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
            bpair_mo[active, :] += pair_density_mo @ z_active_rows
            bpair_mo[:, active] += z_active_rows.T @ pair_density_mo
            bpair_ao = transform_mo_density(mo_coeff, bpair_mo + bpair_mo.T)
            if np.linalg.norm(bpair_ao) <= eig_threshold:
                continue
            intw.j_grad(bpair_ao, pair_density_ao, grad, 0.5 * eigval)
            intw.j_grad(pair_density_ao, bpair_ao, grad, 0.5 * eigval)

    return grad


def build_exchange_gradient(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo: MOPartition,
    density: RelaxedDensity,
    natom: int,
) -> NDArrayf64:
    grad = np.zeros((natom, 3), dtype=np.float64)
    if mo.n_closed == 0 and np.linalg.norm(density.orbital_response_opdm) == 0.0:
        return grad

    target_active_full = np.zeros_like(density.target_full_opdm)
    active = mo.space[1]
    target_active_full[active, active] = density.target_rdms.opdm
    ci_response_full = density.ci_response_full_opdm

    leading_full_ao = transform_mo_density(
        mo_coeff,
        density.target_full_opdm + ci_response_full,
    )
    leading_active_ao = transform_mo_density(
        mo_coeff,
        target_active_full + ci_response_full,
    )
    intw.k_grad(leading_full_ao, leading_full_ao, grad, True, -0.5)
    intw.k_grad(leading_active_ao, leading_active_ao, grad, True, 0.5)

    dt = density.orbital_response_opdm
    dsa = density.state_average_full_opdm
    dsaa = density.state_average_active_full_opdm
    dta = density.orbital_response_sa_opdm

    if np.linalg.norm(dt) > 0.0 and np.linalg.norm(dsa) > 0.0:
        dt_ao = transform_mo_density(mo_coeff, dt)
        dsa_ao = transform_mo_density(mo_coeff, dsa)
        # K_A,B + K_B,A = (K_A+B,A+B - K_A-B,A-B) / 2
        denp, denm = dt_ao + dsa_ao, dt_ao - dsa_ao
        intw.k_grad(denp, denp, grad, True, -0.25)
        intw.k_grad(denm, denm, grad, True, 0.25)

    if np.linalg.norm(dta) > 0.0 and np.linalg.norm(dsaa) > 0.0:
        dta_ao = transform_mo_density(mo_coeff, dta)
        dsaa_ao = transform_mo_density(mo_coeff, dsaa)
        # K_A,B + K_B,A = (K_A+B,A+B - K_A-B,A-B) / 2
        denp, denm = dta_ao + dsaa_ao, dta_ao - dsaa_ao
        intw.k_grad(denp, denp, grad, True, 0.25)
        intw.k_grad(denm, denm, grad, True, -0.25)

    return grad


def build_overlap_gradient(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    mo_lagrangian: NDArrayf64,
    natom: int,
) -> NDArrayf64:
    grad = np.zeros((natom, 3), dtype=np.float64)
    w_ao = transform_mo_density(mo_coeff, mo_lagrangian)
    intw.overlap_grad(-w_ao, grad)
    return grad


def iter_active_pair_densities(
    c_active: NDArrayf64,
    tpdm: NDArrayf64,
    threshold: float = 1.0e-12,
):
    if tpdm.size == 0:
        return

    n_active = c_active.shape[1]
    eigvals, eigvecs = np.linalg.eigh(tpdm)
    for eigval, eigvec in zip(eigvals, eigvecs.T):
        eigval = float(eigval)
        if abs(eigval) <= threshold:
            continue
        pair_density_mo = eigvec.reshape((n_active, n_active))
        pair_density_ao = transform_subspace_density(
            c_active,
            pair_density_mo + pair_density_mo.T,
        )
        if np.linalg.norm(pair_density_ao) <= threshold:
            continue
        yield eigval, pair_density_mo, pair_density_ao


def transform_mo_density(mo_coeff: NDArrayf64, density_mo: NDArrayf64) -> NDArrayf64:
    return mo_coeff @ density_mo @ mo_coeff.T


def transform_subspace_density(
    c_subspace: NDArrayf64,
    density_subspace: NDArrayf64,
) -> NDArrayf64:
    return c_subspace @ density_subspace @ c_subspace.T
