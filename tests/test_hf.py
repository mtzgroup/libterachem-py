from tc.scf.scf import SCF
from tc.scf.hf import rhf, uhf, rohf
from tc.scf.diis import DIIS
from tc.scf.protocol import SCFMethod
from terachem_util import use, gpubox
from terachem_util.system import System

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

DIIS_HF_CASES = dict(
    rhf_h2o=(
        GEOM_H2O,
        (0, 1),
        rhf,
        dict(basis="6-31gs", max_iter=15),
        -76.0098832028,
    ),
    uhf_oh=(
        GEOM_OH,
        (0, 2),
        uhf,
        dict(basis="6-31gs", max_iter=15),
        -75.3821493777,
    ),
    uhf_o_singlet=(
        "O 0.0 0.0 0.0",
        (0, 1),
        uhf,
        dict(basis="3-21g", max_iter=15),
        -74.3505564786,
    ),
    uhf_o_triplet=(
        "O 0.0 0.0 0.0",
        (0, 3),
        uhf,
        dict(basis="3-21g", max_iter=10),
        -74.3936572123,
    ),
    uhf_ch2=(
        GEOM_CH2,
        (0, 3),
        uhf,
        dict(basis="6-31gss", max_iter=15),
        -38.9253416127,
    ),
    rohf_oh=(
        GEOM_OH,
        (0, 2),
        rohf,
        dict(basis="6-31gs", max_iter=15),
        -75.3782251889,
    ),
    rohf_ch2=(
        GEOM_CH2,
        (0, 3),
        rohf,
        dict(basis="6-31gss", max_iter=15),
        -38.9199963846,
    ),
)


@pytest.fixture(scope="session", autouse=True)
def gpu_context():
    """Initializes GPU context for all tests in the session."""
    with use(gpubox([0])):
        yield


@pytest.mark.parametrize(
    "system, charge_mult, method_factory, scf_opts, expected_energy",
    DIIS_HF_CASES.values(),
    ids=DIIS_HF_CASES.keys(),
)
def test_diis_hf(
    system,
    charge_mult,
    method_factory: Callable[[System], SCFMethod],
    scf_opts: dict,
    expected_energy,
):
    charge, mult = charge_mult
    mol = System.from_str(system).with_(charge=charge, spinmult=mult)
    method = method_factory(mol)
    scf = SCF(mol, diis=DIIS(), method=method, **scf_opts)

    r = scf.run()
    assert r.converged
    assert np.isclose(r.energy, expected_energy, atol=1e-8)
