from terachem_util.system import System
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import use_thc_for
from terachem_util.thc import dft_grid

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
scf = SCF(
    mol,
    # THC is fitted to density-fitted integrals in the auxiliary basis
    basis=("cc-pvdz", "cc-pvdz-ri"),
    method=rhf(),
    # THC points from a coarse DFT grid (grid 0)
    integral_layers=[use_thc_for(dft_grid(0), "jk")],
)

energy = scf.run().energy
print(f"THC-RHF energy: {energy:.10f}")
assert np.isclose(energy, -76.0272808363, rtol=0, atol=1e-8)
