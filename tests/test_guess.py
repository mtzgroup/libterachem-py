from tc.guess import sad_guess
from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf
from terachem_util.system import System

import pytest
import numpy as np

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


GUESS_CASES = dict(
    sad_rhf_h2o=(
        sad_guess,
        GEOM_H2O,
        (0, 1),
        rhf,
        dict(basis="def2-svpd"),
        -75.8291867876,
    ),
    sad_uhf_ch2=(
        sad_guess,
        GEOM_CH2,
        (0, 3),
        uhf,
        dict(basis="def2-svpd"),
        -38.6941061101,
    ),
)


@pytest.mark.parametrize(
    "guess_fn, system, charge_mult, method_factory, scf_opts, expected_energy",
    GUESS_CASES.values(),
    ids=GUESS_CASES.keys(),
)
def test_guess_energy(
    guess_fn, system, charge_mult, method_factory, scf_opts, expected_energy
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method = method_factory(mol)
    scf = SCF(mol, method=method, guess_fn=guess_fn, max_iter=1, **scf_opts)
    r = scf.run()
    assert np.isclose(r.energy, expected_energy, atol=1e-8)
