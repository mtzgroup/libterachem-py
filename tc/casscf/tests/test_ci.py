from tc.casscf.ci.direct import DirectCI
from terachem_util.system import System

import numpy as np
import pytest

from ._test_utils import H2, H3, build_ci_workspace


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
):
    solver = DirectCI(root_spaces=root_spaces)
    nc, na = nocc
    with build_ci_workspace(mol, solver, n_closed=nc, n_active=na) as workspace:
        result = workspace.solve()
        integrals = workspace.integrals
        nmo = workspace.mo.nmo

    assert integrals.h_frz.shape == (nmo, nmo)
    assert integrals.v_tuvw.shape == (na * na, na * na)

    assert np.isclose(result.sa_energy, np.mean(result.state_energies), atol=1e-12)

    assert np.isclose(np.trace(result.opdm), expected_trace, atol=1e-6)

    g = result.tpdm.reshape((na, na, na, na))
    assert np.allclose(g, g.transpose((1, 0, 3, 2)), atol=1e-10)
    assert np.allclose(g, g.transpose((2, 3, 0, 1)), atol=1e-10)


def test_direct_ci_repeated_solve_is_stable_within_single_cibox_session():
    solver = DirectCI(root_spaces={2: 1})
    with build_ci_workspace(H3, solver, n_closed=0, n_active=3) as workspace:
        result1 = workspace.solve()
        result2 = workspace.solve()

    assert np.allclose(result2.state_energies, result1.state_energies, atol=1e-12)
    assert np.allclose(result2.opdm, result1.opdm, atol=1e-12)
    assert np.allclose(result2.tpdm, result1.tpdm, atol=1e-12)
