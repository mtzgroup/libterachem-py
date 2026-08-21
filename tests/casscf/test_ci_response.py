from tc.casscf.ci import DirectCI
from tc.casscf.ci.response import transition_opdm, transition_tpdm

import numpy as np

from ._test_utils import H2, H4_CHAIN, build_ci_workspace


def test_direct_ci_response_same_state_transition_rdms_match_ci_result():
    solver = DirectCI(root_spaces={1: 1})

    with build_ci_workspace(H2, solver, n_closed=0, n_active=2) as workspace:
        result = workspace.solve()
        ci_vec = result.ci_vectors[0]
        opdm = transition_opdm(workspace.mo.n_active, ci_vec, ci_vec)
        tpdm = transition_tpdm(workspace.mo.n_active, ci_vec, ci_vec)

    assert np.allclose(opdm, result.opdm)
    assert np.allclose(tpdm, result.tpdm)


def test_direct_ci_response_transition_opdm_respects_bra_ket_transpose_symmetry():
    solver = DirectCI(root_spaces={1: 2})

    with build_ci_workspace(H4_CHAIN, solver, n_closed=1, n_active=2) as workspace:
        result = workspace.solve()
        ci_vec0 = result.ci_vectors[0]
        ci_vec1 = result.ci_vectors[1]
        opdm_01 = transition_opdm(workspace.mo.n_active, ci_vec0, ci_vec1)
        opdm_10 = transition_opdm(workspace.mo.n_active, ci_vec1, ci_vec0)

    assert np.allclose(opdm_01, opdm_10.T, atol=1e-10)
