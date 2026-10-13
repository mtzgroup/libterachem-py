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
scf = SCF(mol, basis="def2-svp", method=rhf())

# scf.session() defines a context for the integral backend, which can be reused for
# properties and post-SCF calculations. To perform just the SCF itself, you can simply
# call `r = scf.run()`, as shown in the rhf.py example.
with scf.session() as s:
    energy = s.energy()
    grad = s.gradient()

print(f"RHF energy: {energy:.10f}")
print(f"Gradient:\n{grad}")
# fmt: off
ref = [[-0.0059063310, -0.0025513348,  0.0240129722],
       [-0.0094037516,  0.0166595842, -0.0155018010],
       [ 0.0153100826, -0.0141082494, -0.0085111712]]
# fmt: on
assert np.allclose(grad, ref, rtol=0, atol=1e-7)
