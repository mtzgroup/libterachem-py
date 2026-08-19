from tc.scf.scf import SCF
from tc.scf.dft import rks, uks, functional_libxc
from tc.scf.converger import DIIS
from terachem_util.system import System
from terachem_util.integral import IntOptions

import pytest
import numpy as np

GEOM_H2O = """
H  -2.48126  1.95909  2.293070
H  -2.60783  2.63895  0.902916
O  -2.15230  1.93581  1.384490
"""

# fmt: off
LIBXC_CASES = dict(
    pbe0_h2o=(  # global hybrid GGA
        (0, 1),
        (rks, "pbe0"),
        -76.2584173470,
        [[ 0.0018909222, -0.0027689012,  0.0014486000],
         [ 0.0016224081, -0.0005620568, -0.0031291860],
         [-0.0035133303,  0.0033309580,  0.0016805861]],
    ),
    scan_h2o=(  # meta-GGA
        (0, 1),
        (rks, "scan"),
        -76.3107759636,
        [[ 0.0029568611, -0.0029254143, -0.0004765216],
         [ 0.0024492056, -0.0025858562, -0.0030351960],
         [-0.0054060667,  0.0055112706,  0.0035117176]],
    ),
    camb3lyp_h2o=(  # range-separated hybrid
        (0, 1),
        (rks, "camb3lyp"),
        -76.3130386837,
        [[ 0.0020267848, -0.0023225664, -0.0000808770],
         [ 0.0019869077, -0.0014734385, -0.0019046302],
         [-0.0040136924,  0.0037960049,  0.0019855072]],
    ),
    upbe0_h2o_cation=(  # unrestricted (polarized libXC init)
        (1, 2),
        (uks, "pbe0"),
        -75.8068242660,
        [[ 0.0104995112,  0.0040268403, -0.0415046226],
         [ 0.0168543515, -0.0294475144,  0.0268653584],
         [-0.0273538626,  0.0254206742,  0.0146392643]],
    ),
)
# fmt: on

LIBXC_PARAMS = [pytest.param(*case, id=name) for name, case in LIBXC_CASES.items()]


@pytest.mark.parametrize(
    "charge_mult, method_params, expected_energy, expected_gradient", LIBXC_PARAMS
)
def test_dft_libxc(charge_mult, method_params, expected_energy, expected_gradient):
    charge, mult = charge_mult
    mol = System.from_str(GEOM_H2O).with_(charge=charge, spinmult=mult)
    method_factory, name = method_params
    method = method_factory(mol, *functional_libxc(name))
    scf = SCF(
        mol,
        "def2-sv_p",
        converger=DIIS(conv_thre=1e-8),
        method=method,
        intopts=IntOptions().double(),
        max_iter=30,
    )

    with scf.session() as s:
        assert s.result.converged
        assert np.isclose(s.energy(), expected_energy, atol=1e-8)
        assert np.allclose(s.gradient(), expected_gradient, atol=1e-7)
