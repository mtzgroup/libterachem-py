from tc.scf.dft import rks, functional
from tc.scf import SCF
from terachem_util.system import PeriodicSystem

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


# periodicity, cell lengths (Angstrom) and angles (degrees)
mol = PeriodicSystem.from_str("""
 3D 5.0 5.0 5.0 90.0 90.0 90.0
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
# A PeriodicSystem switches the integrals to the periodic backend
scf = SCF(mol, basis="def2-svp", method=rks(functional("blyp")))

energy = scf.run().energy
print(f"Periodic BLYP energy: {energy:.10f}")
assert np.isclose(energy, -76.3372235826, rtol=0, atol=1e-8)
