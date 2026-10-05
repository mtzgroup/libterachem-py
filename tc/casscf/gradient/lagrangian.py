from .protocol import CASSCFLagrangian, ResponseRHS
from .relaxed_density import RelaxedDensity
from ..orbital_response import build_kappa_from_step
from ..protocol import CASSCFResult, MOPartition
from ..response.reference_intermediates import KtupqCache, ReferenceStateIntermediates
from terachem_util.integral import IntWrapper, k_fock_mo_density
from terachem_util.typing import NDArrayf64

import numpy as np


def build_state_specific_lagrangian(
    intw: IntWrapper,
    hcore: NDArrayf64,
    mo: MOPartition,
    reference_state: ReferenceStateIntermediates,
    response: ResponseRHS,
    density: RelaxedDensity,
) -> CASSCFLagrangian:
    z_pq = build_kappa_from_step(response.orbital, mo)
    mo_matrix = build_lagrangian_matrix(intw, hcore, mo, reference_state, density, z_pq)
    return CASSCFLagrangian(orbital_multiplier_matrix=z_pq, mo_matrix=mo_matrix)


def build_state_averaged_lagrangian(
    intw: IntWrapper,
    hcore: NDArrayf64,
    mo: MOPartition,
    result: CASSCFResult,
    density: RelaxedDensity,
) -> CASSCFLagrangian:
    z_pq = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    reference_state = ReferenceStateIntermediates.build(
        intw,
        result.mo_coeff,
        result.integrals,
        mo,
        result.ci_result.opdm,
        result.ci_result.tpdm,
        KtupqCache(1),
    )
    mo_matrix = build_lagrangian_matrix(intw, hcore, mo, reference_state, density, z_pq)
    return CASSCFLagrangian(orbital_multiplier_matrix=z_pq, mo_matrix=mo_matrix)


def build_lagrangian_matrix(
    intw: IntWrapper,
    hcore: NDArrayf64,
    mo: MOPartition,
    reference_state: ReferenceStateIntermediates,
    density: RelaxedDensity,
    orbital_multiplier_matrix: NDArrayf64,
) -> NDArrayf64:
    integrals = reference_state.integrals
    mo_coeff = reference_state.mo_coeff
    hcore_mo = mo_coeff.T @ hcore @ mo_coeff

    de = density.effective_opdm
    pe = density.effective_tpdm
    dt = density.orbital_response_opdm
    dsa = density.state_average_full_opdm
    dsaa = density.state_average_active_full_opdm
    dta = density.orbital_response_sa_opdm

    l_pq = dt @ hcore_mo.T
    active = mo.space[1]
    density_terms = reference_state.build_orbital_derivative_terms(
        de[active, active], pe
    )
    v_tupq = reference_state.v_tupq
    k_tupq = reference_state.k_tupq

    l_pq[:, : mo.n_closed] += 2.0 * integrals.h_frz[:, : mo.n_closed]
    l_pq[:, : mo.n_closed] += 2.0 * density_terms.g_pq[:, : mo.n_closed]
    l_pq[:, active] += density_terms.h_pi
    l_pq[:, active] += density_terms.j_pi

    pijkp, pijpk, pkjip, pkjpi = build_orbital_response_tpdm_intermediates(
        reference_state.reference_terms.tpdm,
        orbital_multiplier_matrix[active, :],
    )
    l_pq += 2.0 * np.einsum(
        "ijkp,ijkq->pq", pijkp, v_tupq[:, :, active, :], optimize=True
    )
    l_pq[active, :] += 2.0 * np.einsum("ijpk,ijqp->kq", pijpk, v_tupq, optimize=True)
    l_pq[active, :] -= 2.0 * np.einsum("kjip,kjpq->iq", pkjip, k_tupq, optimize=True)
    l_pq[active, :] -= 2.0 * np.einsum("kjpi,kjpq->iq", pkjpi, k_tupq, optimize=True)

    l_pq += _build_jk_lagrangian_term(intw, mo_coeff, dsa, dt)
    l_pq += _build_jk_lagrangian_term(intw, mo_coeff, dt, dsa)
    l_pq -= _build_jk_lagrangian_term(intw, mo_coeff, dsaa, dta)
    l_pq -= _build_jk_lagrangian_term(intw, mo_coeff, dta, dsaa)
    return l_pq


def build_orbital_response_tpdm_intermediates(
    sa_active_tpdm: NDArrayf64,
    orbital_active_rows: NDArrayf64,
) -> tuple[NDArrayf64, NDArrayf64, NDArrayf64, NDArrayf64]:
    n_active = orbital_active_rows.shape[0]
    g4 = sa_active_tpdm.reshape((n_active, n_active, n_active, n_active))
    pijkp = np.einsum("ijku,up->ijkp", g4, orbital_active_rows, optimize=True)
    pijpk = np.einsum("ijuk,up->ijpk", g4, orbital_active_rows, optimize=True)
    pkjip = pijkp.transpose((2, 1, 0, 3))
    pkjpi = pijpk.transpose((3, 1, 2, 0))
    return pijkp, pijpk, pkjip, pkjpi


def _build_jk_lagrangian_term(
    intw: IntWrapper,
    mo_coeff: NDArrayf64,
    left_density: NDArrayf64,
    right_density: NDArrayf64,
) -> NDArrayf64:
    j_mo, k_mo = _build_mo_jk(intw, mo_coeff, right_density)
    return left_density @ j_mo.T + 0.5 * (left_density @ k_mo.T)


def _build_mo_jk(
    intw: IntWrapper, mo_coeff: NDArrayf64, density_mo: NDArrayf64
) -> tuple[NDArrayf64, NDArrayf64]:
    density_ao = mo_coeff @ density_mo @ mo_coeff.T
    j_ao = np.zeros_like(density_ao)
    k_ao = np.zeros_like(density_ao)
    intw.j_fock(density_ao, j_ao, 1.0)
    k_fock_mo_density(intw, density_mo, mo_coeff, k_ao, -1.0)
    return mo_coeff.T @ j_ao @ mo_coeff, mo_coeff.T @ k_ao @ mo_coeff
