from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf, rohf
from tc.scf.converger import SOSCF
from tc.scf.protocol import SCFMethod
from terachem_util.system import System
from terachem_util.integral import IntOptions

from typing import Callable

import pytest
import numpy as np

GEOM_H2O = """
H -2.48126  1.95909  2.293070
H -2.60783  2.63895  0.902916
O -2.15230  1.93581  1.384490
"""
GEOM_NO = """
N  0.0  0.0  0.0
O  0.0  0.0  1.2
"""

# fmt: off
SOSCF_CASES = dict(
    rhf_h2o=(
        GEOM_H2O,
        (0, 1),
        rhf,
        dict(basis="def2-svp", max_iter=15),
        -75.9614374111,
    ),
    uhf_no=(
        GEOM_NO,
        (0, 2),
        uhf,
        dict(basis="def2-svp", max_iter=30),
        -129.1351648598,
    ),
    rohf_no=(
        GEOM_NO,
        (0, 2),
        rohf,
        dict(basis="def2-svp", max_iter=20),
        -129.1241895648,
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "system, charge_mult, method_factory, scf_opts, expected_energy",
    SOSCF_CASES.values(),
    ids=SOSCF_CASES.keys(),
)
def test_soscf(
    system,
    charge_mult,
    method_factory: Callable[[System], SCFMethod],
    scf_opts: dict,
    expected_energy,
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method = method_factory(mol)
    scf = SCF(
        mol,
        converger=SOSCF(conv_thre=1e-7),
        method=method,
        intopts=IntOptions().double(),
        **scf_opts,
    )

    with scf.session() as s:
        assert s.result.converged
        assert np.isclose(s.energy(), expected_energy, atol=1e-8)
