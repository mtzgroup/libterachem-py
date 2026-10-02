from ..ci.response import sigma, transition_opdm, transition_tpdm
from ..ci.tangent import CIResponseSpace, project_out_ci_states
from ..density import symmetrize_active_matrix, symmetrize_active_pair_tensor
from ..orbital_response import (
    OrbitalStepLayout,
    build_mixed_trial_matrices,
    pack_antisymmetric_matrix,
)
from ..response.reference_intermediates import ReferenceStateIntermediates
from terachem_util.typing import NDArrayf64
from terachem_box import cibox

import numpy as np


def build_transition_gradients(
    reference_state: ReferenceStateIntermediates,
    state_vectors: NDArrayf64,
) -> NDArrayf64:
    mo = reference_state.mo
    n_states = len(state_vectors)
    nc, na, nv = mo.n_closed, mo.n_active, mo.n_virtual
    n_orb = (nc * na) + (nc * nv) + (na * nv)
    gradients = np.zeros((n_states, n_states, n_orb), dtype=np.float64)
    for i, bra in enumerate(state_vectors):
        for j, ket in enumerate(state_vectors):
            rdm_scale = 1.0 if i == j else 2.0
            opdm = rdm_scale * transition_opdm(na, bra, ket)
            tpdm = rdm_scale * transition_tpdm(na, bra, ket)
            overall_scale = 4.0 if i == j else 2.0
            closed_scale = 2.0 if i == j else 0.0
            gradients[i, j] = overall_scale * pack_antisymmetric_matrix(
                _build_mixed_orbital_gradient_matrix(
                    reference_state,
                    opdm,
                    tpdm,
                    closed_scale=closed_scale,
                    closed_gpq_scale=2.0,
                ),
                mo,
            )
    return gradients


def apply_orbital_from_ci_response(
    response_space: CIResponseSpace,
    reference_state: ReferenceStateIntermediates,
    x: NDArrayf64,
) -> NDArrayf64:
    mo = reference_state.mo
    y = np.zeros(OrbitalStepLayout.from_mo(mo).size, dtype=np.float64)
    for w, state_vec, z_proj in _iter_projected_ci_response_blocks(response_space, x):
        overlap = float(np.dot(state_vec, z_proj))
        opdm = 2.0 * transition_opdm(mo.n_active, state_vec, z_proj)
        tpdm = 2.0 * transition_tpdm(mo.n_active, state_vec, z_proj)
        y -= (
            2.0
            * w
            * pack_antisymmetric_matrix(
                _build_mixed_orbital_gradient_matrix(
                    reference_state,
                    opdm,
                    tpdm,
                    closed_scale=4.0 * overlap,
                    closed_gpq_scale=2.0,
                ),
                mo,
            )
        )
    return y


def apply_ci_from_orbital_response(
    response_space: CIResponseSpace,
    reference_state: ReferenceStateIntermediates,
    transition_gradients: NDArrayf64,
    x: NDArrayf64,
) -> NDArrayf64:
    integrals = reference_state.integrals
    mo = reference_state.mo
    d1, d2 = build_mixed_trial_matrices(x, mo)
    alpha = float(np.sum(d1 * integrals.h_frz))
    h_frz, v_tuvw = _build_trial_transformed_ci_hamiltonian(reference_state, d1, d2)
    cibox.load_hamiltonian(h_frz, v_tuvw)
    y_blocks = np.zeros_like(response_space.state_vectors, dtype=np.float64)
    orbital_couplings = transition_gradients @ x
    for i, (w, state_vec) in enumerate(
        zip(
            response_space.state_weights,
            response_space.state_vectors,
            strict=True,
        )
    ):
        y_blocks[i] = w * (
            8.0 * alpha * state_vec
            + sigma(state_vec)
            - orbital_couplings[i] @ response_space.state_vectors
        )
        y_blocks[i] = project_out_ci_states(y_blocks[i], response_space.state_vectors)
    return y_blocks.reshape((-1,))


def _build_trial_transformed_ci_hamiltonian(
    reference_state: ReferenceStateIntermediates,
    d1: NDArrayf64,
    d2: NDArrayf64,
) -> tuple[NDArrayf64, NDArrayf64]:
    integrals = reference_state.integrals
    mo = reference_state.mo
    active = mo.space[1]
    fax = symmetrize_active_matrix(
        2.0 * np.einsum("tupq,pq->tu", reference_state.v_tupq, d1, optimize=True)
        + np.einsum("tupq,pq->tu", reference_state.k_tupq, d1, optimize=True)
    )
    fcx = symmetrize_active_matrix(d2 @ integrals.h_frz[:, active])
    mtuvw = 8.0 * symmetrize_active_pair_tensor(
        np.einsum(
            "tukq,lq->tukl", reference_state.v_tupq[:, :, active, :], d2, optimize=True
        )
    )
    ftx = np.zeros_like(integrals.h_frz)
    ftx[active, active] = 4.0 * (fax + fcx)
    return ftx, mtuvw.reshape((mo.n_active * mo.n_active, -1))


def _iter_projected_ci_response_blocks(
    response_space: CIResponseSpace,
    x: NDArrayf64,
):
    states = response_space.state_vectors
    for weight, state_vec, x_block in zip(
        response_space.state_weights,
        states,
        response_space.reshape_blocks(x),
        strict=True,
    ):
        yield weight, state_vec, project_out_ci_states(x_block, states)


def _build_mixed_orbital_gradient_matrix(
    reference_state: ReferenceStateIntermediates,
    opdm: NDArrayf64,
    tpdm: NDArrayf64,
    closed_scale: float,
    closed_gpq_scale: float,
) -> NDArrayf64:
    density_terms = reference_state.build_orbital_derivative_terms(opdm, tpdm)
    integrals = reference_state.integrals
    mo = reference_state.mo
    x_pq = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    closed, active, _ = mo.space

    x_pq[:, closed] += closed_scale * integrals.h_frz[:, closed]
    x_pq[:, closed] += closed_gpq_scale * density_terms.g_pq[:, closed]
    x_pq[:, active] += density_terms.h_pi
    x_pq[:, active] += density_terms.j_pi
    return x_pq - x_pq.T
