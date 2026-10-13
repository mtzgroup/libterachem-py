from tc.scf.converger import DIIS, SOSCF
from tc.scf.hf import rohf
from tc.scf import SCF
from terachem_util.system import System
from terachem_util.integral import IntOptions

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


# Stretched NO
mol = System.from_str("""
 N  0.0  0.0  0.0
 O  0.0  0.0  1.65
""").with_(spinmult=2)

energies = []
for name, converger in [
    ("DIIS", DIIS(conv_thre=1e-7)),
    # SOSCF starts with DIIS, then switches to quasi-Newton orbital rotations
    ("SOSCF", SOSCF(conv_thre=1e-7, diis_switch_thre=1e-2)),
]:
    scf = SCF(
        mol,
        basis="def2-svp",
        method=rohf(),
        converger=converger,
        # Integrals default to mixed precision; .double() for double precision
        intopts=IntOptions().double(),
        max_iter=30,
    )
    r = scf.run()
    assert r.converged, f"{name} did not converge in {scf.max_iter} iterations"
    print(f"{name} converged to {r.energy:.10f}\n")
    energies.append(r.energy)

assert np.allclose(energies, -128.8906263485, rtol=0, atol=1e-8)
