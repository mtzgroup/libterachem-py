from tc.qmmm import PointCharge
from tc.scf.scf import SCF
from tc.scf.hf import rhf
from terachem_util.system import System
from terachem_util.integral import IntOptions

import pytest
import numpy as np

GEOM_H2O = """
O  -0.868   0.096   0.000
H   0.092   0.096   0.000
H  -1.189   1.001   0.000
"""
GEOM_MM_H2O = """
-0.834   2.156   0.096   0.000
 0.417   2.882   0.187  -0.622
 0.417   2.507  -0.033   0.884
-0.834   2.156   2.096   0.000
 0.417   2.882   2.187  -0.622
 0.417   2.507   1.967   0.884
"""

# fmt: off
PC_CASES = dict(
    pc_h2o=(
        GEOM_H2O,
        GEOM_MM_H2O,
        (0, 1),
        dict(basis="3-21g", max_iter=15),
        -75.5997597680,
        [[ 0.00992109,  0.00948136, -0.00173875],
         [-0.01445590, -0.00472128,  0.00222814],
         [-0.00330834, -0.00562072,  0.00063907]],
        [[ 0.01140829, -0.00211557,  0.00000931],
         [-0.00224692,  0.00049886,  0.00072990],
         [-0.00258815,  0.00093575, -0.00146824],
         [ 0.00407238,  0.00310478,  0.00000521],
         [-0.00126470, -0.00068812,  0.00038139],
         [-0.00153776, -0.00087506, -0.00078603]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "system, system_mm, charge_mult, scf_opts, expected_energy, expected_gradient, expected_gradient_mm",
    PC_CASES.values(),
    ids=PC_CASES.keys(),
)
def test_pointcharge(
    system,
    system_mm,
    charge_mult,
    scf_opts: dict,
    expected_energy,
    expected_gradient,
    expected_gradient_mm,
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method = rhf(mol)
    pc = PointCharge.from_str(system_mm)
    scf = SCF(
        mol,
        method=method,
        external_methods=[pc],
        intopts=IntOptions().double(),
        **scf_opts,
    )

    with scf.session() as s:
        assert s.result.converged
        assert np.isclose(s.energy(), expected_energy, atol=1e-8)
        assert np.allclose(s.gradient(), expected_gradient, atol=1e-7)
        assert np.allclose(pc.mm_gradient(), expected_gradient_mm, atol=1e-7)
