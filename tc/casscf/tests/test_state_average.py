from tc.casscf.ci.protocol import SpinMultiplicity
from tc.casscf.ci.state_average import DynamicWeights, FixedWeights

import numpy as np


def test_fixed_weights_default_are_uniform() -> None:
    weights = FixedWeights().resolve({SpinMultiplicity.SINGLET: 3}, np.zeros(3))
    assert np.allclose(weights, [1.0 / 3.0] * 3)


def test_fixed_weights_are_normalized() -> None:
    weights = FixedWeights([2.0, 1.0, 1.0]).resolve(
        {SpinMultiplicity.SINGLET: 3}, np.zeros(3)
    )
    assert np.allclose(weights, [0.5, 0.25, 0.25])


def test_dynamic_weights_follow_reference_cubic_band() -> None:
    state_energies = np.array([0.00, 0.05, 0.09, 0.20], dtype=np.float64)
    weights = DynamicWeights({SpinMultiplicity.SINGLET: 1}, bandwidth=0.1).resolve(
        {SpinMultiplicity.SINGLET: 4}, state_energies
    )

    expected = np.array([1.0, 1.0, 0.648, 0.0], dtype=np.float64)
    expected /= np.sum(expected)
    assert np.allclose(weights, expected)
