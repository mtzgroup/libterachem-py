from tc.guess import sad_guess, sap_guess
from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf
from terachem_util.integral import IntOptions
from terachem_util.system import System

import pytest

GEOM_H2O = """
H -2.48126  1.95909  2.293070
H -2.60783  2.63895  0.902916
O -2.15230  1.93581  1.384490
"""
GEOM_CH2 = """
C   0.000000   0.000000   0.000000
H   0.000000   0.000000   1.075000
H   0.774202   0.000000  -0.745812
"""


# Reference energies are from TeraChem
# fmt: off
GUESS_CASES = dict(
    # SAD's implementation differs from TeraChem, see sad.py
    sad_rhf_h2o=(sad_guess, GEOM_H2O, (0, 1), rhf, "def2-svpd", -75.8291867876, 1e-3),
    sad_uhf_ch2=(sad_guess, GEOM_CH2, (0, 3), uhf, "def2-svpd", -38.6941061101, 1e-3),
    sap_rhf_h2o=(sap_guess, GEOM_H2O, (0, 1), rhf, "def2-svp",  -75.7352150860, 1e-8),
    sap_uhf_ch2=(sap_guess, GEOM_CH2, (0, 3), uhf, "6-31gs",    -38.7777706745, 1e-8),
)
# fmt: on


@pytest.mark.parametrize(
    "guess_fn, system, charge_mult, method_factory, basis, expected_energy, atol",
    GUESS_CASES.values(),
    ids=GUESS_CASES.keys(),
)
def test_guess_energy(
    guess_fn, system, charge_mult, method_factory, basis, expected_energy, atol
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    scf = SCF(
        mol,
        basis=basis,
        method=method_factory(),
        guess_fn=guess_fn,
        intopts=IntOptions().double(),
        max_iter=1,
    )
    energy = scf.run().energy
    assert energy == pytest.approx(expected_energy, abs=atol)
