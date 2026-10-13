from tc.guess import hcore_guess, sad_guess, sap_guess
from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")

e_iter0 = []
for name, guess in [
    ("Hcore", hcore_guess),
    ("SAD", sad_guess),
    ("SAP", sap_guess),
]:
    scf = SCF(
        mol,
        basis="def2-svp",
        method=rhf(),
        guess_fn=guess,
        max_iter=1,
    )
    energy = scf.run().energy
    print(f"{name} guess energy: {energy:.10f}\n")
    e_iter0.append(energy)

assert np.allclose(
    e_iter0,
    [-67.3737970321, -75.8259951192, -75.7352150860],
    rtol=0,
    atol=1e-8,
)
