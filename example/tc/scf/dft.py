from tc.scf.dft import rks, functional, functional_libxc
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

# For open-shell Kohn-Sham, use
#   from tc.scf.dft import uks, roks
b3lyp = rks(functional("b3lyp"))
e_b3lyp = SCF(mol, basis="def2-svp", method=b3lyp).run().energy
print(f"B3LYP (built-in): {e_b3lyp:.10f}")

pbe0 = rks(functional_libxc("pbe0"))
e_pbe0 = SCF(mol, basis="def2-svp", method=pbe0).run().energy
print(f"PBE0 (libXC):     {e_pbe0:.10f}")

assert np.allclose(e_b3lyp, -76.3594894667, rtol=0, atol=1e-8)
assert np.allclose(e_pbe0, -76.2774327419, rtol=0, atol=1e-8)
