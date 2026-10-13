from tc.scf.dft import functional
from terachem_util.integral import use_integral
from terachem_util.system import System
from terachem_util.linalg import diagonalize_fock

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
basis = "def2-svp"
xc = functional("blyp")
maxiter = 100
dmax_conv = 1.0e-6
damp = 0.5
nocc = mol.n_electrons // 2


def fock2density(fock, x):
    _, c = diagonalize_fock(fock, x)
    c_occ = c[:, :nocc]
    return (c_occ @ c_occ.T) * 2


with (
    use_integral(mol, basis) as intw,
    xc(intw, polarized=False) as intw,
):
    e_nuc = intw.nn_repulsion()
    hcore = intw.build_hcore()
    s, x = intw.compute_overlap()
    den = fock2density(hcore, x)  # H core guess
    fock_damped = hcore.copy()

    energy, energy_prev = 0.0, 0.0
    for step in range(1, maxiter + 1):
        fock = np.copy(hcore)
        intw.j_fock(den, fock, 1.0)
        energy = 0.5 * np.vdot(fock + hcore, den) + e_nuc
        e_xc, _ = intw.xc_fock(den * 0.5, fock)
        energy += e_xc

        error = x.T @ (fock @ den @ s - s @ den @ fock) @ x
        dmax = np.max(np.abs(error))
        de = energy - energy_prev
        print(
            f"Iteration {step:3d}: E={energy:14.10f} dE={de:+14.10f} dMax={dmax:10.3e}"
        )
        if dmax < dmax_conv:
            break

        energy_prev = energy
        # Damp Fock matrices so that the densities keep integer occupations.
        fock_damped = damp * fock_damped + (1 - damp) * fock
        den = fock2density(fock_damped, x)

print(f"RKS energy: {energy:.10f}")
assert np.isclose(energy, -76.3382168159, rtol=0, atol=1e-8)
