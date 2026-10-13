from terachem_util.system import System
from tc.scf import SCF
from tc.scf.hf import rhf
from terachem_util.integral import use_df_for, IntOptions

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
    # (orbital basis, auxiliary basis)
    basis=("cc-pvdz", "cc-pvdz-rifit"),
    method=rhf(),
    # "jk": swap exact J and K for their fitted versions; "j" for RI-J; "k", RI-K
    integral_layers=[use_df_for("jk")],
    # FIXME: The default mixed precision costs DF ~1e-4 Hartree; fitted integrals need double
    intopts=IntOptions().double(),
)

energy = scf.run().energy
print(f"RI-JK energy: {energy:.10f}")
assert np.allclose(energy, -76.0272796735, rtol=0, atol=1e-8)
