from .response import sigma, transition_opdm, transition_tpdm
from .protocol import CIResult
from ..density import symmetrize_opdm, symmetrize_active_pair_tensor
from ..integrals import CASSCFIntegrals
from ..regularization import safe_reciprocal
from terachem_util.typing import NDArrayf64, NDArrayInt
from terachem_box import cibox

import numpy as np
from attrs import frozen


def build_response_state_indices(
    weights: NDArrayf64, weight_tol: float = 1.0e-15
) -> NDArrayInt:
    indices = np.flatnonzero(np.abs(weights) > weight_tol)
    assert len(indices) > 0, "at least one optimized state is required"
    return indices


@frozen
class CIResponseSpace:
    response_state_indices: NDArrayInt
    state_vectors: NDArrayf64
    state_energies: NDArrayf64
    state_weights: NDArrayf64
    ndets: int

    @classmethod
    def from_ci_result(
        cls,
        ci_result: CIResult,
        state_energies: NDArrayf64,
        weight_tol: float = 1.0e-15,
    ) -> "CIResponseSpace":
        response_state_indices = build_response_state_indices(
            ci_result.state_weights, weight_tol
        )
        return cls(
            response_state_indices=response_state_indices,
            state_vectors=ci_result.ci_vectors[response_state_indices],
            state_energies=state_energies[response_state_indices],
            state_weights=ci_result.state_weights[response_state_indices],
            ndets=ci_result.ci_vectors.shape[1],
        )

    @property
    def n_states(self) -> int:
        return len(self.response_state_indices)

    @property
    def n_ci(self) -> int:
        return self.n_states * self.ndets

    def reshape_blocks(self, ci_response: NDArrayf64) -> NDArrayf64:
        assert ci_response.shape == (self.n_ci,), "CI response vector has wrong shape"
        return ci_response.reshape((self.n_states, self.ndets))


def project_out_ci_states(
    vec: NDArrayf64,
    state_vectors: NDArrayf64,
) -> NDArrayf64:
    states = state_vectors
    if states.ndim == 1:
        states = states.reshape((1, -1))
    coeff = states @ vec
    return vec - states.T @ coeff


def build_shifted_ci_diagonal(
    hii: NDArrayf64,
    response_space: CIResponseSpace,
) -> NDArrayf64:
    return np.concatenate(
        [
            2.0 * weight * (hii - energy)
            for weight, energy in zip(
                response_space.state_weights,
                response_space.state_energies,
                strict=True,
            )
        ]
    )


def apply_state_specific_ci_operator(
    response_space: CIResponseSpace,
    integrals: CASSCFIntegrals,
    x: NDArrayf64,
) -> NDArrayf64:
    x_blocks = response_space.reshape_blocks(x)
    y_blocks = np.zeros_like(x_blocks)
    cibox.load_hamiltonian(integrals.h_frz, integrals.v_tuvw)
    for i, (w, e, x_block) in enumerate(
        zip(
            response_space.state_weights,
            response_space.state_energies,
            x_blocks,
            strict=True,
        )
    ):
        x_proj = project_out_ci_states(x_block, response_space.state_vectors)
        y = 2.0 * w * (sigma(x_proj) - e * x_proj)
        y_blocks[i] = project_out_ci_states(y, response_space.state_vectors)
    return y_blocks.reshape((-1,))


def metric_projected_diagonal_precondition(
    response_space: CIResponseSpace,
    diag: NDArrayf64,
    x: NDArrayf64,
) -> NDArrayf64:
    x_blocks = response_space.reshape_blocks(x)
    diag_blocks = response_space.reshape_blocks(diag)
    y_blocks = np.stack(
        [
            metric_projected_ci_precondition(xb, db, response_space.state_vectors)
            for xb, db in zip(x_blocks, diag_blocks, strict=True)
        ]
    )
    return y_blocks.reshape((-1,))


def metric_projected_ci_precondition(
    x: NDArrayf64,
    diag: NDArrayf64,
    state_vectors: NDArrayf64,
) -> NDArrayf64:
    mx = safe_reciprocal(diag, x)
    m_states = safe_reciprocal(diag[None, :], state_vectors)
    a = state_vectors @ m_states.T
    rhs = state_vectors @ mx
    try:
        coeff = np.linalg.solve(a, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(a, rhs, rcond=None)[0]
    return mx - coeff @ m_states


def build_weighted_ci_response_rdms(
    n_active: int,
    response_space: CIResponseSpace,
    ci_response: NDArrayf64,
) -> tuple[NDArrayf64, NDArrayf64]:
    ci_blocks = response_space.reshape_blocks(ci_response)
    opdm = np.zeros((n_active, n_active), dtype=np.float64)
    tpdm = np.zeros((n_active, n_active, n_active, n_active), dtype=np.float64)
    for weight, state_vec, z_block in zip(
        response_space.state_weights,
        response_space.state_vectors,
        ci_blocks,
        strict=True,
    ):
        opdm_wz = transition_opdm(n_active, state_vec, z_block)
        tpdm_wz = transition_tpdm(n_active, state_vec, z_block, t4=True)
        opdm += weight * (opdm_wz + opdm_wz.T)
        tpdm += weight * (tpdm_wz + tpdm_wz.transpose((1, 0, 3, 2)))
    n2 = n_active * n_active
    return symmetrize_opdm(opdm), symmetrize_active_pair_tensor(tpdm).reshape((n2, n2))
