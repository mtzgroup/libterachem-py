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
nocc = mol.n_electrons // 2

with scf.session() as s:
    intw, r = s.intw, s.result
    den = r.den
    c_occ, eps_occ = r.mo_coeff[:, :nocc], r.mo_energy[:nocc]
    w = 2 * (c_occ * eps_occ) @ c_occ.T  # energy-weighted density

    grad = np.zeros_like(mol.geometry)
    intw.nn_repulsion_grad(grad)
    intw.overlap_grad(-w, grad)
    # ptgrad receives the force on the point charges, which are the nuclei here
    ptgrad = np.zeros_like(grad)
    intw.hcore_grad(den, grad, ptgrad)
    grad += ptgrad
    intw.j_grad(den, den, grad)
    intw.k_grad(den, den, grad, symmetric=True, scale_full_range=-0.5)

    grad_ref = s.gradient()

print(f"RHF energy: {r.energy:.10f}")
print(f"RHF gradient:\n{grad}")
assert np.allclose(grad, grad_ref, rtol=0, atol=1e-10)
