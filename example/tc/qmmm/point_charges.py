from tc.qmmm import PointCharge
from tc.scf.hf import rhf
from tc.scf import SCF
from terachem_util.system import System

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 O  -0.868   0.096   0.000
 H   0.092   0.096   0.000
 H  -1.189   1.001   0.000
""")
# Columns: (TIP3P) charge, x, y, z
pc = PointCharge.from_str("""
 -0.834   2.156   0.096   0.000
  0.417   2.882   0.187  -0.622
  0.417   2.507  -0.033   0.884
 -0.834   2.156   2.096   0.000
  0.417   2.882   2.187  -0.622
  0.417   2.507   1.967   0.884
""")
scf = SCF(mol, basis="3-21g", method=rhf(), external_methods=[pc])

with scf.session() as s:
    energy = s.energy()
    grad_qm = s.gradient()
    grad_mm = pc.mm_gradient()

print(f"QM/MM energy: {energy:.10f}")
print(f"QM gradient:\n{grad_qm}")
print(f"MM gradient:\n{grad_mm}")
assert np.isclose(energy, -75.5997597680, rtol=0, atol=1e-8)
