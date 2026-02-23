from tc.casscf.converger.ah_orbital_impl import (
    canonicalize_augmented_step,
    pack_augmented_ah_vector,
    unpack_augmented_ah_vector,
)
from tc.casscf.converger.ah_sigma_impl import (
    build_augmented_orbital_ah_operator,
    build_diagonal_orbital_sigma_matvec,
)
from tc.casscf.converger.orbital_step_impl import OrbitalStepBlocks, OrbitalStepLayout
from tc.casscf.protocol import MOPartition

import numpy as np


def test_orbital_step_block_order() -> None:
    mo = MOPartition(n_closed=2, n_active=1, nmo=5)
    layout = OrbitalStepLayout.from_mo(mo)
    step = OrbitalStepBlocks.allocate(layout)
    step.it[...] = np.array([[10.0], [20.0]])
    step.ia[...] = np.array([[30.0, 31.0], [40.0, 41.0]])
    step.ta[...] = np.array([[50.0, 51.0]])

    vec = step.x
    assert np.array_equal(
        vec, np.array([10.0, 20.0, 30.0, 31.0, 40.0, 41.0, 50.0, 51.0])
    )

    step2 = OrbitalStepBlocks(vec, layout)
    assert np.array_equal(step2.it, np.array([[10.0], [20.0]]))
    assert np.array_equal(step2.ia, np.array([[30.0, 31.0], [40.0, 41.0]]))
    assert np.array_equal(step2.ta, np.array([[50.0, 51.0]]))


def test_orbital_step_vector_layout_size() -> None:
    mo = MOPartition(n_closed=2, n_active=3, nmo=8)
    layout = OrbitalStepLayout.from_mo(mo)
    assert layout.size == (2 * 3) + (2 * 3) + (3 * 3)


def test_augmented_ah_vector_pack_unpack() -> None:
    mo = MOPartition(n_closed=1, n_active=2, nmo=6)
    layout = OrbitalStepLayout.from_mo(mo)
    step = OrbitalStepBlocks(
        x=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]),
        layout=layout,
    )
    vec = pack_augmented_ah_vector(0.25, step)
    alpha, step2 = unpack_augmented_ah_vector(vec, layout)
    assert np.isclose(alpha, 0.25)
    assert np.array_equal(step2.it, step.it)
    assert np.array_equal(step2.ia, step.ia)
    assert np.array_equal(step2.ta, step.ta)


def test_orbital_ah_operator_is_symmetric_for_diagonal_hessian_model() -> None:
    mo = MOPartition(n_closed=2, n_active=1, nmo=5)
    layout = OrbitalStepLayout.from_mo(mo)
    g = OrbitalStepBlocks(
        x=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        layout=layout,
    )
    h = OrbitalStepBlocks(
        x=np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
        layout=layout,
    )
    sigma = build_diagonal_orbital_sigma_matvec(h.x)
    op = build_augmented_orbital_ah_operator(g, sigma)
    x = np.arange(1, op.size + 1, dtype=np.float64)
    y = np.arange(op.size, 0, -1, dtype=np.float64)
    lhs = float(np.dot(x, op.apply(y)))
    rhs = float(np.dot(op.apply(x), y))
    assert np.isclose(lhs, rhs, atol=1.0e-12)


def test_canonicalize_augmented_step() -> None:
    step = OrbitalStepBlocks(
        x=np.array([2.0, 3.0, 4.0]),
        layout=OrbitalStepLayout.from_mo(MOPartition(n_closed=1, n_active=1, nmo=3)),
    )
    alpha, x2 = canonicalize_augmented_step(-2.0, step.x, 1.0e-8)
    step2 = OrbitalStepBlocks(x2, step.layout)
    assert np.isclose(alpha, 1.0)
    assert np.array_equal(step2.it, np.array([[-1.0]]))
    assert np.array_equal(step2.ia, np.array([[-1.5]]))
    assert np.array_equal(step2.ta, np.array([[-2.0]]))
