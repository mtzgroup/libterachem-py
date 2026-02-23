from tc.casscf.converger.ah_sigma_impl import build_augmented_orbital_ah_operator
from tc.casscf.converger.orbital_step_impl import OrbitalStepBlocks, OrbitalStepLayout
from tc.casscf.protocol import MOPartition

import numpy as np


def test_augmented_orbital_ah_operator_is_symmetric_for_custom_sigma() -> None:
    mo = MOPartition(n_closed=2, n_active=1, nmo=5)
    layout = OrbitalStepLayout.from_mo(mo)
    g = OrbitalStepBlocks(
        x=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        layout=layout,
    )
    rng = np.random.default_rng(3)
    a = rng.normal(size=(layout.size, layout.size))
    h = 0.5 * (a + a.T)

    op = build_augmented_orbital_ah_operator(
        gradient_blocks=g,
        orbital_sigma_matvec=lambda x: h @ x,
    )

    x = rng.normal(size=(op.size,))
    y = rng.normal(size=(op.size,))
    lhs = float(np.dot(x, op.apply(y)))
    rhs = float(np.dot(op.apply(x), y))
    assert np.isclose(lhs, rhs, atol=1.0e-12)
