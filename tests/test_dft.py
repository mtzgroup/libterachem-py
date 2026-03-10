from tc.scf.scf import SCF
from tc.scf.dft import rks, uks, roks, functional
from tc.scf.converger import DIIS
from tc.guess import hcore_guess
from terachem_util.system import System
from terachem_util.integral import IntOptions

import pytest
import numpy as np
from scipy.linalg import LinAlgWarning

import warnings

GEOM_HF = """
H 0.0    0.0 0.0
F 0.9158 0.0 0.0
"""
GEOM_H2_10A = """
H 0.0 0.0 0.0
H 10.0 0.0 0.0
"""
GEOM_O2 = """
O 0.0 0.0 0.0
O 0.0 0.0 1.2
"""

# fmt: off
DFT_CASES = dict(
    wb97_kr=(
        "Kr 0.0 0.0 0.0",
        (0, 1),
        (rks, "wb97"),
        dict(basis="def2-svp", max_iter=15),
        -2753.5957144297,
        [[0., 0., 0.]],
    ),
    camb3lyp_he=(
        "He 0.0 0.0 0.0",
        (0, 1),
        (rks, "camb3lyp"),
        dict(basis="cc-pvdz", max_iter=15),
        -2.8929962509,
        [[0., 0., 0.]],
    ),
    wb97x_hf=(
        GEOM_HF,
        (0, 1),
        (rks, "wb97x"),
        dict(basis="6-31g", max_iter=15),
        -100.3807947020,
        [[ 0.03071884, -0.        , -0.        ],
         [-0.03071884,  0.        ,  0.        ]],
    ),
    ub3lyp_h2_10a=(
        GEOM_H2_10A,
        (0, 1),
        (uks, "b3lyp"),
        dict(basis="3-21g", max_iter=15, guess_fn=hcore_guess),
        -0.9946342471,
        [[-0.00000317,  0.        , -0.        ],
         [ 0.00000317, -0.        ,  0.        ]],
    ),
    rob3lyp_o2=(
        GEOM_O2,
        (0, 3),
        (roks, "b3lyp"),
        dict(basis="6-31g", max_iter=10),
        -150.2631895518,
        [[-0.        , -0.        ,  0.07739519],
         [ 0.        ,  0.        , -0.07739519]],
    ),
)
# fmt: on


@pytest.mark.parametrize(
    "system, charge_mult, method_params, scf_opts, expected_energy, expected_gradient",
    DFT_CASES.values(),
    ids=DFT_CASES.keys(),
)
def test_dft(
    system, charge_mult, method_params, scf_opts, expected_energy, expected_gradient
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method_factory, name = method_params
    method = method_factory(mol, *functional(name))
    scf = SCF(
        mol, converger=DIIS(), method=method, intopts=IntOptions().double(), **scf_opts
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=LinAlgWarning)
        with scf.session() as s:
            assert s.result.converged
            assert np.isclose(s.energy(), expected_energy, atol=1e-8)
            assert np.allclose(s.gradient(), expected_gradient, atol=1e-7)
