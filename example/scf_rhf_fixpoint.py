"""
Vanilla fixed-point RHF SCF implemented with TeraChem IntBox
"""

from terachem_box import intbox
from terachem_util.context import use, gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.classical import nn_repulsion
from terachem_util.system import System
from terachem_util.linalg import canonical_orthogonalize

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H -2.48126  1.95909  2.293070
 H -2.60783  2.63895  0.902916
 O -2.15230  1.93581  1.384490
""")
basis = "6-31gs"
pq_thre = 1e-15
threspdp = 0.0  # double precision
maxiter = 30
energy_conv = 1.0e-6
drms_conv = 1.0e-3

nocc = mol.n_electrons // 2
e_nuc = nn_repulsion(mol.geometry, mol.charges)


def fock2density(fock, x):
    fockp = x.T @ fock @ x
    _, cp = np.linalg.eigh(fockp)
    c = x @ cp
    c_occ = c[:, :nocc]
    return (c_occ @ c_occ.T) * 2


def evaluate(hcore, fock, den, s, x):
    energy = np.einsum("pq,pq->", fock + hcore, den) / 2 + e_nuc
    diis_e = x @ (fock @ den @ s - s @ den @ fock) @ x
    drms = np.mean(diis_e**2) ** 0.5
    return energy, drms


with use(gpubox([0]), intbox):
    bi = populate_basis_shells(intbox, basis, mol.atm_names)
    intbox.update_coors(pq_thre, mol.geometry)

    hcore = np.zeros((bi.nao_cart, bi.nao_cart))
    intbox.one_e_k_core(hcore)
    xyzq = np.c_[mol.geometry, mol.charges]
    intbox.one_e_v_core(1.0, 0.0, 0.0, pq_thre, len(xyzq), xyzq, hcore)

    s = np.empty((bi.nao_cart, bi.nao_cart))
    intbox.overlap(s)
    x = canonical_orthogonalize(s)
    den = fock2density(hcore, x)  # H core guess

    energy, energy_prev = 0.0, 0.0
    for step in range(maxiter):
        fock = np.copy(hcore)
        intbox.j_fock_gen(0.0, threspdp, 1.0, 0.0, 0.0, den, fock)
        intbox.k_fock_sym(0.0, threspdp, -0.5, 0.0, 0.0, den, fock)

        energy, drms = evaluate(hcore, fock, den, s, x)
        print(
            f"SCF iteration {step + 1:2d}:  E={energy:12.6f}  dE={energy - energy_prev:10.3e}  dRMS={drms:10.3e}"
        )
        if abs(energy - energy_prev) < energy_conv and drms < drms_conv:
            print("SCF converged")
            break

        energy_prev = energy
        den = fock2density(fock, x)

    else:
        print(f"SCF did not converge after {maxiter} iterations")

assert np.isclose(energy, -76.0098829258, atol=1e-8)
