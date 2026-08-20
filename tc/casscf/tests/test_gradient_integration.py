from tc.casscf import ActiveSpace, CASSCF
from tc.casscf.ci.direct import DirectCI
from tc.casscf.converger import TwoStep
from tc.casscf.gradient import StateSpecificTarget
from tc.scf import SCF
from tc.scf.hf import rhf
from tc.scf.protocol import SCFMethod
from terachem_util.integral import IntOptions
from terachem_util.system import System

from .test_integration import BENZENE

from attrs import frozen
import numpy as np
import pytest

from typing import Callable


INTOPTS = IntOptions(thre_spdp=1e-6, thre_all=1e-14)


@frozen
class GradientIntegrationCase:
    mol: System
    basis: str
    scf_method: Callable[[System], SCFMethod]
    active_space: ActiveSpace
    ci_solver: DirectCI
    target: StateSpecificTarget
    expected_gradient: list[tuple[float, float, float]]


@pytest.mark.parametrize(
    ("case"),
    [
        pytest.param(
            GradientIntegrationCase(
                mol=BENZENE,
                basis="6-31g",
                scf_method=rhf,
                active_space=ActiveSpace(
                    num_active_orbitals=6,
                    num_closed_orbitals=18,
                    active_orbitals=(17, 20, 21, 22, 23, 30),
                ),
                ci_solver=DirectCI(root_spaces={1: 7}),
                target=StateSpecificTarget(1),
                expected_gradient=[
                    (0.0051226857, -0.0460716679, 0.0000000001),
                    (0.0424605770, -0.0185994557, -0.0000000001),
                    (-0.0373378936, -0.0274722094, 0.0000000002),
                    (-0.0424605761, 0.0185994563, 0.0000000001),
                    (-0.0051226890, 0.0460716675, -0.0000000001),
                    (0.0373378944, 0.0274722089, -0.0000000002),
                    (-0.0017241192, 0.0155061227, -0.0000000000),
                    (-0.0142907572, 0.0062599339, 0.0000000001),
                    (-0.0125666393, -0.0092461929, 0.0000000001),
                    (0.0017241198, -0.0155061226, 0.0000000000),
                    (0.0125666398, 0.0092461934, -0.0000000001),
                    (0.0142907577, -0.0062599341, -0.0000000001),
                ],
            ),
            id="benzene",
        ),
    ],
)
def test_casscf_gradient_integration_case(case: GradientIntegrationCase) -> None:
    scf = SCF(
        mol=case.mol,
        basis=case.basis,
        method=case.scf_method(case.mol),
        intopts=INTOPTS,
    )
    casscf = CASSCF(
        active_space=case.active_space,
        method=case.ci_solver,
        converger=TwoStep(),
    )

    with scf.session() as s:
        with casscf.session(s) as sc:
            assert sc.result.converged
            gradient = sc.gradient(case.target)
            assert np.allclose(gradient, case.expected_gradient, atol=5.0e-5)
