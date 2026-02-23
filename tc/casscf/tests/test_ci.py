from tc.casscf.ci import pack_active_space_info
from tc.casscf.ci.direct import DirectCI
from tc.casscf.integrals import build_casscf_integrals
from tc.casscf.protocol import MOPartition
from terachem_util.integral import IntOptions, use_integral
from terachem_util.linalg import diagonalize_fock
from terachem_util.system import System

import numpy as np
import pytest

H2 = System.from_str("H 0.0 0.0 0.0\nH 0.0 0.0 0.74").with_(spinmult=1)
H3 = System.from_str("H 0.0 0.0 0.0\nH 0.0 0.0 0.74\nH 0.0 0.0 1.48").with_(spinmult=2)


@pytest.mark.parametrize(
    ("mol", "nocc", "root_spaces", "expected_trace"),
    [
        pytest.param(H2, (0, 2), {1: 1}, 2.0, id="singlet"),
        pytest.param(H3, (0, 3), {2: 1}, 3.0, id="doublet"),
        pytest.param(H2, (0, 2), {3: 1}, 2.0, id="triplet"),
        pytest.param(H2, (0, 2), {1: 1, 3: 1}, 2.0, id="mixed-singlet-triplet"),
    ],
)
def test_ci_result_and_integrals(
    mol: System,
    nocc: tuple[int, int],
    root_spaces: dict[int, int],
    expected_trace: float,
) -> None:
    with use_integral(mol, "sto-3g", opts=IntOptions().double()) as intw:
        hcore = intw.build_hcore()
        e_nuc = intw.nn_repulsion()
        _, x = intw.compute_overlap()
        mo_energy, mo_coeff = diagonalize_fock(hcore, x)
        nc, na = nocc
        _, nmo = mo_coeff.shape
        mo = MOPartition(n_closed=nc, n_active=na, nmo=nmo)
        active_space_info = pack_active_space_info(mo, mol)
        integrals = build_casscf_integrals(intw, mo, mo_coeff, hcore, e_nuc)
        result = DirectCI(root_spaces=root_spaces).solve(
            active_space_info, integrals, mo_energy
        )

    assert integrals.h_frz.shape == (nmo, nmo)
    assert integrals.v_tuvw.shape == (na * na, na * na)

    assert np.isclose(result.sa_energy, np.mean(result.state_energies), atol=1e-12)

    assert np.isclose(np.trace(result.opdm), expected_trace, atol=1e-6)

    g = result.tpdm.reshape((na, na, na, na))
    assert np.allclose(g, g.transpose((1, 0, 3, 2)), atol=1e-10)
    assert np.allclose(g, g.transpose((2, 3, 0, 1)), atol=1e-10)
