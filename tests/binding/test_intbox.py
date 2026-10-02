from terachem_box import intbox
from terachem_util.context import use
from terachem_util.basis import populate_basis_shells
from terachem_util.units import Bohr

import numpy as np
import pytest


def test_overlap():
    atm_names = ["H", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.735]])
    pq_thre = 1e-15

    with use(intbox):
        bi = populate_basis_shells(intbox, "sto-3g", atm_names)
        intbox.update_coors(pq_thre, coords / Bohr)
        s = np.empty((bi.nao_cart, bi.nao_cart))
        intbox.overlap(s)

    assert np.allclose(s, np.array([[1.0, 0.66315], [0.66315, 1.0]]))


# cart -> sph and sph -> cart transformations used in terachem are not the inverse of each other
# i.e. if you transform a matrix into spherical and back to cartesian, the result is not the original matrix:
#      it will carry a constant prefactor for certain entries for d and onwards
# The true inverse operation implementation does not have an intbox wrapper yet (since it's not used anywhere)
# Also, these transformations require the matrix to be 2D and square, but not necessarily symmetric

# Test cases for transformation roundtrip tests (only s and p orbitals)
TRANSFORMATION_CASES = {
    "h2_simple": {
        "atm_names": ["H", "H"],
        "basis": "6-31gss",
        # a perturbed identity matrix
        "matrix_creator": lambda nao: (
            np.eye(nao, dtype=np.float64) + 0.1 * np.arange(nao**2).reshape(nao, nao)
        ),
        "expected_atol": 1e-12,
    },
    "h2_diagonal": {
        "atm_names": ["H", "H"],
        "basis": "6-31gss",
        # a diagonal matrix with increasing values
        "matrix_creator": lambda nao: (
            np.diag(np.arange(1, nao + 1, dtype=np.float64)) + 0.1 * np.ones((nao, nao))
        ),
        "expected_atol": 1e-12,
    },
    "ch2_simple": {
        "atm_names": ["C", "H", "H"],
        "basis": "sto-3g",
        # a perturbed identity matrix
        "matrix_creator": lambda nao: (
            np.eye(nao, dtype=np.float64) + 0.1 * np.arange(nao**2).reshape(nao, nao)
        ),
        "expected_atol": 1e-12,
    },
}


@pytest.mark.parametrize("case", list(TRANSFORMATION_CASES.keys()))
def test_transformation_roundtrip(case):
    """Test spherical -> cartesian -> spherical roundtrip for various cases."""
    test_case = TRANSFORMATION_CASES[case]
    basis = test_case["basis"]

    with use(intbox):
        bi = populate_basis_shells(intbox, basis, test_case["atm_names"])

        # Test spherical to cartesian roundtrip
        m1 = test_case["matrix_creator"](bi.nao_sph)
        m1_cart = bi.spherical_to_cartesian_order2(intbox, m1)
        m1_round = bi.cartesian_to_spherical_order2(intbox, m1_cart)

        # Check dimensions
        assert m1_cart.shape == (bi.nao_cart, bi.nao_cart)
        assert m1_round.shape == (bi.nao_sph, bi.nao_sph)

        # Check roundtrip (works for s and p orbitals)
        assert np.allclose(m1, m1_round, atol=test_case["expected_atol"])


# Test cases for linearity tests
LINEARITY_CASES = {
    "ch4_upper_lower": {
        "atm_names": ["C", "H", "H", "H", "H"],
        "basis": "6-31gss",
        # an upper triangular matrix
        "matrix1_creator": lambda nao: (
            np.eye(nao, dtype=np.float64) + 0.2 * np.triu(np.ones((nao, nao)))
        ),
        # a lower triangular matrix
        "matrix2_creator": lambda nao: (
            np.eye(nao, dtype=np.float64) + 0.3 * np.tril(np.ones((nao, nao)))
        ),
        "coeff1": 2.0,
        "coeff2": 3.0,
        "expected_atol": 1e-12,
    },
}


@pytest.mark.parametrize("case", list(LINEARITY_CASES.keys()))
def test_transformation_linearity(case):
    """Test that transformations are linear operations."""
    test_case = LINEARITY_CASES[case]

    with use(intbox):
        bi = populate_basis_shells(intbox, test_case["basis"], test_case["atm_names"])

        # Create test matrices
        m1 = test_case["matrix1_creator"](bi.nao_sph)
        m2 = test_case["matrix2_creator"](bi.nao_sph)

        # Test linearity: T(a*M1 + b*M2) = a*T(M1) + b*T(M2)
        a, b = test_case["coeff1"], test_case["coeff2"]
        combined = a * m1 + b * m2

        combined_cart = bi.spherical_to_cartesian_order2(intbox, combined)
        m1_cart = bi.spherical_to_cartesian_order2(intbox, m1)
        m2_cart = bi.spherical_to_cartesian_order2(intbox, m2)
        expected_cart = a * m1_cart + b * m2_cart

        assert np.allclose(
            combined_cart, expected_cart, atol=test_case["expected_atol"]
        )


# Test cases for structure preservation tests
STRUCTURE_CASES = {
    "ch4_structured": {
        "atm_names": ["C", "H", "H", "H", "H"],
        "basis": "6-31gss",
        # a structured matrix with specific known ratios
        "matrix_creator": lambda nao: (
            np.eye(nao, dtype=np.float64)
            + (0.5 if nao >= 2 else 0.0) * np.eye(nao, dtype=np.float64)
        ),
        "expected_atol": 1e-10,
    },
}


@pytest.mark.parametrize("case", list(STRUCTURE_CASES.keys()))
def test_transformation_structure_preservation(case):
    """Test that transformations preserve matrix structure and relationships."""
    test_case = STRUCTURE_CASES[case]

    with use(intbox):
        bi = populate_basis_shells(intbox, test_case["basis"], test_case["atm_names"])

        # Create matrix with known structure
        m_struct = test_case["matrix_creator"](bi.nao_sph)
        m_struct_cart = bi.spherical_to_cartesian_order2(intbox, m_struct)
        m_struct_round = bi.cartesian_to_spherical_order2(intbox, m_struct_cart)

        # Check that relative relationships are preserved
        if not np.isclose(m_struct_round[0, 0], 0.0, atol=1e-12):
            # Test ratio preservation
            original_ratio = m_struct[-1, -1] / m_struct[0, 0]
            roundtrip_ratio = m_struct_round[-1, -1] / m_struct_round[0, 0]
            assert np.isclose(
                original_ratio, roundtrip_ratio, atol=test_case["expected_atol"]
            )

            if bi.nao_sph >= 2:
                original_ratio_01 = m_struct[0, 1] / m_struct[0, 0]
                roundtrip_ratio_01 = m_struct_round[0, 1] / m_struct_round[0, 0]
                assert np.isclose(
                    original_ratio_01,
                    roundtrip_ratio_01,
                    atol=test_case["expected_atol"],
                )
