from tc.scf.hf import uhf, rohf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 O  0.0  0.0  0.0
 H  0.0  0.0  0.9697
""").with_(charge=0, spinmult=2)

scf_uhf = SCF(mol, basis="def2-svp", method=uhf())
r_uhf = scf_uhf.run()
print(f"UHF energy:  {r_uhf.energy:.10f}")
mo_e_alpha, mo_e_beta = r_uhf.mo_energy
na, nb = mol.n_alpha_electrons, mol.n_beta_electrons
print(f"UHF alpha/beta HOMO: {mo_e_alpha[na - 1]:.6f} {mo_e_beta[nb - 1]:.6f}")

scf_rohf = SCF(mol, basis="def2-svp", method=rohf())
r_rohf = scf_rohf.run()
print(f"ROHF energy: {r_rohf.energy:.10f}")

assert np.allclose(r_uhf.energy, -75.3263770130, rtol=0, atol=1e-8)
assert np.allclose(r_rohf.energy, -75.3224561011, rtol=0, atol=1e-8)
