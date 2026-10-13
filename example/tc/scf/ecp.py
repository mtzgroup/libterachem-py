from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H  0.0  0.0  0.0
 Cl 0.0  0.0  1.2746
""")
scf = SCF(mol, basis="lanl2dz_ecp", method=rhf())
# ECP is activated when any atom has an ECP basis

with scf.session() as s:
    print(f"ECP core electrons: {s.intw.bi.n_core_electrons}")
    print(f"Number of basis functions: {s.intw.bi.nao_cart}")
    energy = s.energy()
    grad = s.gradient()
    print(f"RHF/LANL2DZ energy: {energy:.10f}")
    print(f"Gradient along the bond (Hartree/Bohr): {grad[:, 2]}")

assert np.isclose(energy, -15.2767521880, rtol=0, atol=1e-8)
