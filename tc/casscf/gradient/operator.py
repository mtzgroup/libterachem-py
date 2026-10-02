from .protocol import ActiveSpaceRDMs, ResponseRHS
from ..ci.tangent import (
    CIResponseSpace,
    apply_state_specific_ci_operator,
    build_shifted_ci_diagonal,
    metric_projected_diagonal_precondition,
)
from ..ci.response import hii_diagonal, transition_opdm, transition_tpdm
from ..ci.protocol import CIResult
from ..density import symmetrize_opdm, symmetrize_tpdm
from ..orbital_response import OrbitalStepBlocks, OrbitalStepLayout
from ..protocol import CASSCFResult, MOPartition
from ..response.orbital_grad_impl import build_orbital_gradient_cached
from ..response.ah_hessian_components_impl import (
    JKCache,
    apply_orbital_block_preconditioner,
    build_orbital_hessian_components,
    build_orbital_sigma_matvec_from_components,
)
from ..response.reference_intermediates import KtupqCache, ReferenceStateIntermediates
from .transition_couplings import (
    apply_ci_from_orbital_response,
    apply_orbital_from_ci_response,
    build_transition_gradients,
)
from terachem_util.integral import IntWrapper
from terachem_util.typing import NDArrayf64
from terachem_box import cibox

from attrs import frozen
import numpy as np

from functools import partial
from typing import Callable


@frozen
class ResponseLayout:
    orbital: OrbitalStepLayout
    n_ci: int

    @property
    def size(self) -> int:
        return self.orbital.size + self.n_ci

    def pack(self, rhs: ResponseRHS) -> NDArrayf64:
        assert rhs.orbital.layout == self.orbital
        assert rhs.ci.shape == (self.n_ci,)
        return np.concatenate((rhs.orbital.x, rhs.ci))

    def unpack(self, x: NDArrayf64) -> ResponseRHS:
        assert x.shape == (self.size,), "vector has wrong shape"
        n_orb = self.orbital.size
        orbital = OrbitalStepBlocks(x[:n_orb].copy(), self.orbital)
        ci = x[n_orb:].copy()
        return ResponseRHS(orbital=orbital, ci=ci)


@frozen
class LinearResponseOperator:
    layout: ResponseLayout
    matvec: Callable[[NDArrayf64], NDArrayf64]
    preconditioner: Callable[[NDArrayf64], NDArrayf64] | None = None

    def apply(self, x: NDArrayf64) -> NDArrayf64:
        assert x.shape == (self.layout.size,), "vector has wrong shape"
        y = self.matvec(x)
        assert y.shape == (self.layout.size,), "matvec returned wrong shape"
        return y

    def precondition(self, x: NDArrayf64) -> NDArrayf64:
        if self.preconditioner is None:
            return x.copy()
        assert x.shape == (self.layout.size,), "vector has wrong shape"
        y = self.preconditioner(x)
        assert y.shape == (self.layout.size,), "preconditioner returned wrong shape"
        return y


@frozen
class StateSpecificResponseProblem:
    operator: LinearResponseOperator
    rhs: ResponseRHS
    response_space: CIResponseSpace
    reference_state: ReferenceStateIntermediates
    target_rdms: ActiveSpaceRDMs


def build_state_specific_response_problem(
    intw: IntWrapper,
    mo: MOPartition,
    result: CASSCFResult,
    root_index: int,
) -> StateSpecificResponseProblem:
    ci_result = result.ci_result
    response_space = CIResponseSpace.from_ci_result(
        ci_result,
        ci_result.state_energies - result.integrals.e_core,
    )
    target_rdms = _build_state_specific_rdms(mo, ci_result, root_index)
    reference_state = ReferenceStateIntermediates.build(
        intw,
        result.mo_coeff,
        result.integrals,
        mo,
        ci_result.opdm,
        ci_result.tpdm,
        KtupqCache(20),
    )
    operator = build_state_specific_response_operator(
        intw, result.mo_energy, response_space, reference_state
    )
    rhs = _build_state_specific_response_rhs(
        operator.layout, reference_state, target_rdms
    )
    return StateSpecificResponseProblem(
        operator=operator,
        rhs=rhs,
        response_space=response_space,
        reference_state=reference_state,
        target_rdms=target_rdms,
    )


def build_state_specific_response_operator(
    intw: IntWrapper,
    mo_energy: NDArrayf64,
    response_space: CIResponseSpace,
    reference_state: ReferenceStateIntermediates,
) -> LinearResponseOperator:
    mo = reference_state.mo
    mo_coeff = reference_state.mo_coeff
    integrals = reference_state.integrals
    layout = ResponseLayout(
        orbital=OrbitalStepLayout.from_mo(mo),
        n_ci=response_space.n_ci,
    )
    orbital_components = build_orbital_hessian_components(
        reference_state, integrals.h_frz, mo
    )
    sigma_matvec = build_orbital_sigma_matvec_from_components(
        intw,
        mo_coeff,
        orbital_components,
        mo,
        (JKCache(20), JKCache(20)),
    )
    transition_gradients = build_transition_gradients(
        reference_state, response_space.state_vectors
    )
    cibox.load_hamiltonian(integrals.h_frz, integrals.v_tuvw)
    ci_diag = build_shifted_ci_diagonal(hii_diagonal(mo_energy), response_space)
    return build_response_operator(
        layout=layout,
        orbital_matvec=sigma_matvec,
        ci_matvec=partial(apply_state_specific_ci_operator, response_space, integrals),
        orbital_from_ci_matvec=partial(
            apply_orbital_from_ci_response,
            response_space,
            reference_state,
        ),
        ci_from_orbital_matvec=partial(
            apply_ci_from_orbital_response,
            response_space,
            reference_state,
            transition_gradients,
        ),
        orbital_preconditioner=partial(
            apply_orbital_block_preconditioner,
            layout=layout.orbital,
            components=orbital_components,
        ),
        ci_preconditioner=partial(
            metric_projected_diagonal_precondition,
            response_space,
            ci_diag,
        ),
    )


def build_response_operator(
    layout: ResponseLayout,
    orbital_matvec: Callable[[NDArrayf64], NDArrayf64],
    ci_matvec: Callable[[NDArrayf64], NDArrayf64],
    orbital_from_ci_matvec: Callable[[NDArrayf64], NDArrayf64],
    ci_from_orbital_matvec: Callable[[NDArrayf64], NDArrayf64],
    orbital_preconditioner: Callable[[NDArrayf64], NDArrayf64],
    ci_preconditioner: Callable[[NDArrayf64], NDArrayf64],
) -> LinearResponseOperator:
    def _matvec(x: NDArrayf64) -> NDArrayf64:
        blocks = layout.unpack(x)
        orbital_out = orbital_matvec(blocks.orbital.x)
        orbital_out = orbital_out + orbital_from_ci_matvec(blocks.ci)
        ci_out = ci_matvec(blocks.ci)
        ci_out = ci_out + ci_from_orbital_matvec(blocks.orbital.x)
        return layout.pack(
            ResponseRHS(OrbitalStepBlocks(orbital_out, layout.orbital), ci_out)
        )

    def _preconditioner(x: NDArrayf64) -> NDArrayf64:
        blocks = layout.unpack(x)
        orbital_out = blocks.orbital.x
        orbital_out = orbital_preconditioner(orbital_out)
        ci_out = blocks.ci
        ci_out = ci_preconditioner(ci_out)
        return layout.pack(
            ResponseRHS(OrbitalStepBlocks(orbital_out, layout.orbital), ci_out)
        )

    return LinearResponseOperator(
        layout=layout, matvec=_matvec, preconditioner=_preconditioner
    )


def _build_state_specific_response_rhs(
    layout: ResponseLayout,
    reference_state: ReferenceStateIntermediates,
    target_rdms: ActiveSpaceRDMs,
) -> ResponseRHS:
    grad = build_orbital_gradient_cached(
        reference_state, target_rdms.opdm, target_rdms.tpdm
    )
    orbital = OrbitalStepBlocks(grad.g.x.copy(), grad.g.layout)
    return ResponseRHS(
        orbital=orbital,
        ci=np.zeros((layout.n_ci,), dtype=np.float64),
    )


def _build_state_specific_rdms(
    mo: MOPartition,
    ci_result: CIResult,
    root_index: int,
) -> ActiveSpaceRDMs:
    target_vec = ci_result.ci_vectors[root_index]
    opdm = transition_opdm(mo.n_active, target_vec, target_vec)
    tpdm = transition_tpdm(mo.n_active, target_vec, target_vec)
    return ActiveSpaceRDMs(symmetrize_opdm(opdm), symmetrize_tpdm(tpdm))
