from tc.casscf import ActiveSpace
from tc.casscf.orbitals import (
    build_active_space_permutation,
    reorder_orbitals,
    reorthogonalize_blockwise,
)
from tc.casscf.protocol import MOPartition

import numpy as np


def test_build_active_space_permutation() -> None:
    asp = ActiveSpace(
        num_closed_orbitals=2, num_active_orbitals=2, active_orbitals=(4, 7)
    )
    perm = build_active_space_permutation(8, asp)
    assert np.array_equal(perm, np.array([0, 1, 3, 6, 2, 4, 5, 7], dtype=np.intp))


def test_reorder_orbitals() -> None:
    asp = ActiveSpace(
        num_closed_orbitals=2, num_active_orbitals=2, active_orbitals=(4, 7)
    )
    C0 = np.eye(8, dtype=np.float64)
    e0 = np.arange(8, dtype=np.float64)
    C1, e1, perm = reorder_orbitals(C0, e0, asp)
    assert np.array_equal(perm, np.array([0, 1, 3, 6, 2, 4, 5, 7], dtype=np.intp))
    assert np.array_equal(C1, C0[:, perm])
    assert np.array_equal(e1, e0[perm])


def test_reorthogonalize_blockwise() -> None:
    rng = np.random.default_rng(7)
    n = 6
    A = rng.standard_normal((n, n))
    overlap = A.T @ A

    C0 = rng.standard_normal((n, n))
    C1 = reorthogonalize_blockwise(
        mo_coeff=C0, overlap=overlap, mo=MOPartition(2, 2, n)
    )
    metric = C1.T @ overlap @ C1
    assert np.allclose(metric, np.eye(n), atol=1e-10)
