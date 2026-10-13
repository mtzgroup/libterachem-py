from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


# Alternatively, use `System.from_file(xyz_file_name)` to load from an XYZ file
mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
scf = SCF(mol, basis="def2-svp", method=rhf())

r = scf.run()
assert r.converged

print(f"RHF energy: {r.energy:.10f}")
ne = mol.n_electrons
print(f"HOMO/LUMO: {r.mo_energy[ne // 2 - 1 : ne // 2 + 1]}")
assert np.isclose(r.energy, -75.9614374101, rtol=0, atol=1e-8)
