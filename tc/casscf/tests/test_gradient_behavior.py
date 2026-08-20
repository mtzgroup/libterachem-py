from tc.casscf.ci import DirectCI
from tc.casscf.ci.state_average import DynamicWeights, FixedWeights
from tc.casscf.ci.protocol import SpinMultiplicity
from tc.casscf.gradient import StateAveragedTarget, StateSpecificTarget

import pytest
import numpy as np

from ._test_utils import H4_ACTIVE_SPACE, H4_CHAIN, build_casscf_session


def test_single_weight_state_average_gradient_is_force_balanced():
    solver = DirectCI(root_spaces={1: 2}, state_average=FixedWeights([1.0, 0.0]))
    with build_casscf_session(H4_CHAIN, solver, H4_ACTIVE_SPACE) as session:
        state_averaged_gradient = session.gradient(StateAveragedTarget())

    assert np.isfinite(state_averaged_gradient).all()
    assert np.allclose(state_averaged_gradient.sum(axis=0), 0.0, atol=1.0e-6)


def test_state_specific_gradients_distinguish_roots():
    solver = DirectCI(root_spaces={1: 2})
    with build_casscf_session(H4_CHAIN, solver, H4_ACTIVE_SPACE) as session:
        root0_gradient = session.gradient(StateSpecificTarget(0))
        root1_gradient = session.gradient(StateSpecificTarget(1))

    assert not np.allclose(root0_gradient, root1_gradient)
    assert np.allclose(root0_gradient.sum(axis=0), 0.0, atol=1.0e-6)
    assert np.allclose(root1_gradient.sum(axis=0), 0.0, atol=1.0e-6)


def test_state_averaged_gradient_rejects_dynamic_weights() -> None:
    solver = DirectCI(
        root_spaces={SpinMultiplicity.SINGLET: 2},
        state_average=DynamicWeights({SpinMultiplicity.SINGLET: 0}),
    )
    with build_casscf_session(H4_CHAIN, solver, H4_ACTIVE_SPACE) as session:
        with pytest.raises(AssertionError, match="dynamic-weight state-averaged"):
            session.gradient(StateAveragedTarget())
