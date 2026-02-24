from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf, rohf
from tc.scf.converger import DIIS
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
GEOM_OH = """
O 0.0 0.0 0.0
H 0.0 0.0 0.9697
"""
GEOM_CH2 = """
C   0.000000   0.000000   0.000000
H   0.000000   0.000000   1.075000
H   0.774202   0.000000  -0.745812
"""

# fmt: off
DIIS_HF_CASES = dict(
    rhf_h2o=(
        GEOM_H2O,
        (0, 1),
        rhf,
        dict(basis="6-31gs", max_iter=15),
        -76.0098832028,
        [[-0.00511323, -0.00224153,  0.02087353],
         [-0.00814187,  0.01444753, -0.01348253],
         [ 0.0132551 ,  -0.012206 , -0.007391  ]],
    ),
    uhf_oh=(
        GEOM_OH,
        (0, 2),
        uhf,
        dict(basis="6-31gs", max_iter=15),
        -75.3821493777,
        [[ 0.        , -0.        , -0.01170738],
         [-0.        ,  0.        ,  0.01170738]],
    ),
    uhf_o_singlet=(
        "O 0.0 0.0 0.0",
        (0, 1),
        uhf,
        dict(basis="3-21g", max_iter=15),
        -74.3505564786,
        [[0., 0., 0.]],
    ),
    uhf_o_triplet=(
        "O 0.0 0.0 0.0",
        (0, 3),
        uhf,
        dict(basis="3-21g", max_iter=10),
        -74.3936572123,
        [[0., 0., 0.]],
    ),
    uhf_ch2=(
        GEOM_CH2,
        (0, 3),
        uhf,
        dict(basis="6-31gss", max_iter=15),
        -38.9253416127,
        [[ 0.0018772,  0.         ,  0.00079792],
         [-0.0024736, -0.         ,  0.00321127],
         [ 0.0005964, -0.         , -0.0040092 ]],
    ),
    rohf_oh=(
        GEOM_OH,
        (0, 2),
        rohf,
        dict(basis="6-31gs", max_iter=15),
        -75.3782251889,
        [[ 0.        ,  0.        , -0.01254072],
         [-0.        , -0.        ,  0.01254072]],
    ),
    rohf_ch2=(
        GEOM_CH2,
        (0, 3),
        rohf,
        dict(basis="6-31gss", max_iter=15),
        -38.9199963846,
        [[ 0.00616774, -0.        ,  0.00262224],
         [-0.00515498,  0.        ,  0.00355997],
         [-0.00101276,  0.        , -0.00618221]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "system, charge_mult, method_factory, scf_opts, expected_energy, expected_gradient",
    DIIS_HF_CASES.values(),
    ids=DIIS_HF_CASES.keys(),
)
def test_diis_hf(
    system,
    charge_mult,
    method_factory: Callable[[System], SCFMethod],
    scf_opts: dict,
    expected_energy,
    expected_gradient,
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method = method_factory(mol)
    scf = SCF(
        mol, converger=DIIS(), method=method, intopts=IntOptions().double(), **scf_opts
    )

    with scf.session() as s:
        assert s.result.converged
        assert np.isclose(s.energy(), expected_energy, atol=1e-8)
        assert np.allclose(s.gradient(), expected_gradient, atol=1e-7)
