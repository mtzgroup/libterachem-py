from tc.casscf.ci import DirectCI
from tc.casscf.orbital_response import OrbitalStepBlocks, OrbitalStepLayout
from tc.casscf.gradient.lagrangian import build_state_averaged_lagrangian
from tc.casscf.gradient.lagrangian import build_state_specific_lagrangian
from tc.casscf.gradient.operator import build_state_specific_response_problem
from tc.casscf.gradient.protocol import ActiveSpaceRDMs, ResponseRHS
from tc.casscf.gradient.relaxed_density import (
    build_state_averaged_relaxed_density,
    build_state_specific_relaxed_density,
)

import numpy as np

from ._test_utils import H4_ACTIVE_SPACE, H4_CHAIN, build_casscf_session


def test_state_specific_relaxed_quantities_preserve_density_invariants() -> None:
    with build_casscf_session(
        H4_CHAIN, DirectCI(root_spaces={1: 2}), H4_ACTIVE_SPACE
    ) as session:
        pre_data, result = session.pre_data, session.result
        problem = build_state_specific_response_problem(
            session.intw,
            pre_data.mo,
            result,
            0,
        )
        layout = OrbitalStepLayout.from_mo(pre_data.mo)
        response = ResponseRHS(
            orbital=OrbitalStepBlocks(
                np.linspace(0.05, 0.25, layout.size, dtype=np.float64), layout
            ),
            ci=np.linspace(-0.3, 0.3, problem.operator.layout.n_ci, dtype=np.float64),
        )
        density = build_state_specific_relaxed_density(
            pre_data.mo,
            problem.reference_state,
            problem.response_space,
            problem.target_rdms,
            response,
        )
        lagrangian = build_state_specific_lagrangian(
            session.intw,
            pre_data.hcore,
            pre_data.mo,
            problem.reference_state,
            response,
            density,
        )

    nmo = pre_data.mo.nmo
    n_active = pre_data.mo.n_active

    assert density.effective_opdm.shape == (nmo, nmo)
    assert density.effective_tpdm.shape == (n_active * n_active, n_active * n_active)
    assert np.allclose(density.effective_opdm, density.effective_opdm.T)
    assert np.allclose(density.effective_tpdm, density.effective_tpdm.T)
    assert np.allclose(
        lagrangian.orbital_multiplier_matrix,
        -lagrangian.orbital_multiplier_matrix.T,
    )
    assert np.isfinite(lagrangian.mo_matrix).all()


def test_state_averaged_relaxed_quantities_have_zero_response_corrections() -> None:
    with build_casscf_session(
        H4_CHAIN, DirectCI(root_spaces={1: 2}), H4_ACTIVE_SPACE
    ) as session:
        pre_data, result = session.pre_data, session.result
        ci = result.ci_result
        density = build_state_averaged_relaxed_density(
            pre_data.mo,
            ActiveSpaceRDMs(ci.opdm, ci.tpdm),
        )
        lagrangian = build_state_averaged_lagrangian(
            session.intw, pre_data.hcore, pre_data.mo, result, density
        )

    assert np.allclose(density.orbital_response_opdm, 0.0)
    assert np.allclose(density.orbital_response_sa_opdm, 0.0)
    assert np.allclose(density.ci_response_full_opdm, 0.0)
    assert np.allclose(density.ci_response_active_opdm, 0.0)
    assert np.allclose(density.ci_response_active_tpdm, 0.0)
    assert np.allclose(density.effective_opdm, density.state_average_full_opdm)
    assert np.allclose(density.effective_tpdm, ci.tpdm)
    assert np.allclose(lagrangian.orbital_multiplier_matrix, 0.0)
    assert np.isfinite(lagrangian.mo_matrix).all()
