"""
Vanilla fixed-point periodic RHF SCF implemented with TeraChem PeriodicBox
"""

from terachem_box import periodicbox
from terachem_util.context import use, gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.periodic import setup_periodic_parameters
from terachem_util.system import PeriodicSystem
from terachem_util.linalg import canonical_orthogonalize

import numpy as np

import logging

logging.basicConfig(level=logging.INFO)


mol = PeriodicSystem.from_str("""
 3D 100.0 100.0 100.0 90.0 90.0 90.0
 H  0.0  0.0    0.0
 H  0.0  0.0  100.735
""")
basis = "cc-pvdz"
pq_thre = 1e-15
threspdp = 0.0  # double precision
maxiter = 30
energy_conv = 1.0e-6
drms_conv = 1.0e-3

nocc = mol.n_electrons // 2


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


with use(gpubox([0]), periodicbox):
    bi = populate_basis_shells(periodicbox, basis, mol.atm_names)
    periodic_params = setup_periodic_parameters(mol.cell, bi.shells_by_angmom)
    periodicbox.update_coors(pq_thre, mol.geometry, periodic_params)

    xyzq = np.c_[mol.geometry, mol.charges]
    e_nuc = periodicbox.get_nuclear_repulsion(1.0, 0.0, len(xyzq), xyzq)
    hcore = np.zeros((bi.nao_cart, bi.nao_cart))
    periodicbox.one_e_k_core(hcore)
    periodicbox.one_e_v_core(1.0, 0.0, pq_thre, len(xyzq), xyzq, hcore)

    s = np.empty((bi.nao_cart, bi.nao_cart))
    periodicbox.overlap(s)
    x = canonical_orthogonalize(s)
    den = fock2density(hcore, x)  # H core guess

    energy, energy_prev = 0.0, 0.0
    for step in range(maxiter):
        fock = np.copy(hcore)
        periodicbox.j_fock_gen(0.0, threspdp, 1.0, 0.0, den, fock)
        periodicbox.k_fock_gen(0.0, threspdp, -0.5, 0.0, den, True, fock)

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

assert np.isclose(energy, -1.1136100038, atol=1e-8)
