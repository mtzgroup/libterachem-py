from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci.direct import DirectCI
from tc.casscf.converger import CASSCFConverger, TwoStep, AugmentedHessian
from tc.scf import SCF
from tc.scf.hf import rhf, rohf
from tc.scf.protocol import SCFMethod
from terachem_util.integral import IntOptions
from terachem_util.system import System

from attrs import frozen
import numpy as np
import pytest

from collections.abc import Callable

INTOPTS = IntOptions(thre_spdp=1e-6, thre_all=1e-14)
DEFAULT_MAX_MACRO_ITER = 50


@frozen
class IntegrationCase:
    mol: System
    basis: str
    scf_method: Callable[[], SCFMethod]
    active_space: ActiveSpace
    ci_solver: Callable[[], DirectCI]
    converger: Callable[[], CASSCFConverger]
    expected_scf_energy: float
    expected_state_energies: list[float]
    max_macro_iter: int = DEFAULT_MAX_MACRO_ITER


# fmt: off
BENZENE = System.from_str("""
 C         -0.8680387279        2.3308980288        0.0000000000
 C         -1.9992800986        1.4985612266        0.0000000000
 C          0.4184067779        1.7673826710        0.0000000000
 C          0.5736109152        0.3715305035        0.0000000000
 C         -0.5576304577       -0.4608062986        0.0000000000
 C         -1.8440759615        0.1027090598        0.0000000000
 H         -0.9889477052        3.4183114066        0.0000000000
 H         -3.0014621930        1.9375576868        0.0000000000
 H         -2.7253490877       -0.5457078732        0.0000000000
 H         -0.4367214767       -1.5482196759        0.0000000000
 H          1.2996799041        2.4157996058        0.0000000000
 H          1.5757930099       -0.0674659581        0.0000000000
""")

ETHYLENE_CATION = System.from_str("""
 C         0.0000000031         0.0000000000         0.6768496615
 C        -0.0000000013         0.0000000000        -0.6768496615
 H        -0.0000000017         0.9131427671        -1.2402811864
 H        -0.0000000095         0.9131427671         1.2402811864
 H        -0.0000000159        -0.9131427671         1.2402811864
 H         0.0000000047        -0.9131427671        -1.2402811864
""").with_(charge=1, spinmult=2)
# fmt: on


ETHYLENE_ACTIVE_SPACE = ActiveSpace(num_active_orbitals=2, num_closed_orbitals=7)
ETHYLENE_CI = DirectCI(root_spaces={2: 2})
ETHYLENE_SCF_ENERGY = -77.7077148434
ETHYLENE_REF_STATE_ENERGIES = [
    -77.70706330,
    -77.44029413,
]


@pytest.mark.parametrize(
    ("case"),
    [
        pytest.param(
            IntegrationCase(
                mol=BENZENE,
                basis="6-31g",
                scf_method=rhf,
                active_space=ActiveSpace(
                    num_active_orbitals=6,
                    num_closed_orbitals=18,
                    active_orbitals=(17, 20, 21, 22, 23, 30),
                ),
                ci_solver=lambda: DirectCI(root_spaces={1: 7}),
                converger=lambda: TwoStep(),
                expected_scf_energy=-230.6210292230,
                expected_state_energies=[
                    -230.69378251,
                    -230.51668185,
                    -230.39837531,
                    -230.39837531,
                    -230.38427300,
                    -230.33938300,
                    -230.33938300,
                ],
            ),
            id="benzene",
        ),
        pytest.param(
            IntegrationCase(
                mol=ETHYLENE_CATION,
                basis="6-31gs",
                scf_method=rohf,
                active_space=ETHYLENE_ACTIVE_SPACE,
                ci_solver=lambda: ETHYLENE_CI,
                converger=lambda: TwoStep(),
                expected_scf_energy=ETHYLENE_SCF_ENERGY,
                expected_state_energies=ETHYLENE_REF_STATE_ENERGIES,
            ),
            id="ethylene_cation",
        ),
        pytest.param(
            IntegrationCase(
                mol=ETHYLENE_CATION,
                basis="6-31gs",
                scf_method=rohf,
                active_space=ETHYLENE_ACTIVE_SPACE,
                ci_solver=lambda: ETHYLENE_CI,
                converger=lambda: AugmentedHessian(conv_thre=1.0e-6),
                max_macro_iter=5,
                expected_scf_energy=ETHYLENE_SCF_ENERGY,
                expected_state_energies=ETHYLENE_REF_STATE_ENERGIES,
            ),
            id="ethylene_cation_ah",
        ),
    ],
)
def test_casscf_integration_case(case: IntegrationCase) -> None:
    scf = SCF(
        mol=case.mol,
        basis=case.basis,
        method=case.scf_method(),
        intopts=INTOPTS,
    )
    casscf = CASSCF(
        active_space=case.active_space,
        method=case.ci_solver(),
        converger=case.converger(),
        max_macro_iter=case.max_macro_iter,
    )

    with scf.session() as session:
        assert np.isclose(session.result.energy, case.expected_scf_energy, atol=5.0e-6)

        result = casscf.run(session)
        assert result.converged

        expected_casscf_energy = np.mean(case.expected_state_energies)
        assert np.isclose(result.energy, expected_casscf_energy, atol=5.0e-6)
        assert np.allclose(
            result.ci_result.state_energies, case.expected_state_energies, atol=5.0e-6
        )
