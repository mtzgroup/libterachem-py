from .protocol import ActiveSpaceRDMs, ResponseRHS
from ..ci.tangent import CIResponseSpace, build_weighted_ci_response_rdms
from ..density import (
    build_full_target_opdm,
    embed_active_opdm,
    symmetrize_opdm,
    symmetrize_tpdm,
)
from ..orbital_response import build_orbital_response_opdm
from ..protocol import MOPartition
from ..response.reference_intermediates import ReferenceStateIntermediates
from terachem_util.typing import NDArrayf64

from attrs import frozen
import numpy as np


@frozen
class RelaxedDensity:
    mo: MOPartition
    target_rdms: ActiveSpaceRDMs
    state_average_active_opdm: NDArrayf64
    orbital_response_opdm: NDArrayf64
    orbital_response_sa_opdm: NDArrayf64
    ci_response_active_opdm: NDArrayf64
    ci_response_active_tpdm: NDArrayf64

    @property
    def target_full_opdm(self) -> NDArrayf64:
        return build_full_target_opdm(self.mo, self.target_rdms.opdm)

    @property
    def state_average_full_opdm(self) -> NDArrayf64:
        return build_full_target_opdm(self.mo, self.state_average_active_opdm)

    @property
    def state_average_active_full_opdm(self) -> NDArrayf64:
        return embed_active_opdm(self.state_average_active_opdm, self.mo)

    @property
    def ci_response_full_opdm(self) -> NDArrayf64:
        return embed_active_opdm(self.ci_response_active_opdm, self.mo)

    @property
    def effective_opdm(self) -> NDArrayf64:
        return symmetrize_opdm(
            self.target_full_opdm
            + self.orbital_response_opdm
            + self.ci_response_full_opdm
        )

    @property
    def effective_tpdm(self) -> NDArrayf64:
        return symmetrize_tpdm(self.target_rdms.tpdm + self.ci_response_active_tpdm)


def build_state_specific_relaxed_density(
    mo: MOPartition,
    reference_state: ReferenceStateIntermediates,
    response_space: CIResponseSpace,
    target_rdms: ActiveSpaceRDMs,
    response: ResponseRHS,
) -> RelaxedDensity:
    assert response.ci.shape == (response_space.n_ci,), (
        "CI response vector has wrong shape"
    )
    state_average_active_opdm = symmetrize_opdm(reference_state.reference_terms.opdm)
    orbital_response_opdm = build_orbital_response_opdm(
        response.orbital, state_average_active_opdm, mo
    )
    orbital_response_sa_opdm = build_orbital_response_opdm(
        response.orbital,
        state_average_active_opdm,
        mo,
        include_closed_terms=False,
    )
    ci_response_active_opdm, ci_response_active_tpdm = build_weighted_ci_response_rdms(
        mo.n_active, response_space, response.ci
    )
    return RelaxedDensity(
        mo=mo,
        target_rdms=target_rdms,
        state_average_active_opdm=state_average_active_opdm,
        orbital_response_opdm=orbital_response_opdm,
        orbital_response_sa_opdm=orbital_response_sa_opdm,
        ci_response_active_opdm=ci_response_active_opdm,
        ci_response_active_tpdm=ci_response_active_tpdm,
    )


def build_state_averaged_relaxed_density(
    mo: MOPartition, target_rdms: ActiveSpaceRDMs
) -> RelaxedDensity:
    target_rdms = ActiveSpaceRDMs(
        symmetrize_opdm(target_rdms.opdm),
        symmetrize_tpdm(target_rdms.tpdm),
    )
    zeros_full = np.zeros((mo.nmo, mo.nmo), dtype=np.float64)
    return RelaxedDensity(
        mo=mo,
        target_rdms=target_rdms,
        state_average_active_opdm=target_rdms.opdm.copy(),
        orbital_response_opdm=zeros_full.copy(),
        orbital_response_sa_opdm=zeros_full.copy(),
        ci_response_active_opdm=np.zeros_like(target_rdms.opdm),
        ci_response_active_tpdm=np.zeros_like(target_rdms.tpdm),
    )
