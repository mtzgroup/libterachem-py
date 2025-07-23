"""
Vanilla fixed-point periodic RHF SCF implemented with TeraChem PeriodicBox
"""

from terachem import periodicbox
from terachem_util import use, use_gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.periodic import setup_periodic_parameters
from terachem_util.data import atomic_numbers
from terachem_util.units import Bohr

import numpy as np
import scipy

import logging

logging.basicConfig(level=logging.INFO)


# fmt: off
atm_names = ["H", "H"]
coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 100.735]])
cell = [100.0, 100.0, 100.0, 90.0, 90.0, 90.0]
# fmt: on
basis = "cc-pvdz"
pq_thre = 1e-15
threspdp = 0.0  # double precision
maxiter = 30
energy_conv = 1.0e-6
drms_conv = 1.0e-3

coords /= Bohr
charges = atomic_numbers[atm_names]
nocc = np.sum(charges) // 2


def fock2density(fock, x):
    fockp = x @ fock @ x
    _, cp = np.linalg.eigh(fockp)
    c = x @ cp
    c_occ = c[:, :nocc]
    return (c_occ @ c_occ.T) * 2


def evaluate(hcore, fock, den, s, x):
    energy = np.einsum("pq,pq->", fock + hcore, den) / 2 + e_nuc
    diis_e = x @ (fock @ den @ s - s @ den @ fock) @ x
    drms = np.mean(diis_e**2) ** 0.5
    return energy, drms


with (
    use_gpubox([0]),
    use(periodicbox),
):
    bi = populate_basis_shells(basis, atm_names, periodic=True)
    periodic_params = setup_periodic_parameters(cell, bi.shells)
    periodicbox.update_coors(pq_thre, coords, periodic_params)

    e_nuc = periodicbox.get_nuclear_repulsion(
        1.0, 0.0, len(charges), np.c_[coords, charges]
    )
    hcore = np.zeros((bi.nao_cart, bi.nao_cart))
    periodicbox.one_e_k_core(hcore)
    periodicbox.one_e_v_core(
        1.0, 0.0, pq_thre, len(charges), np.c_[coords, charges], hcore
    )

    s = np.empty((bi.nao_cart, bi.nao_cart))
    periodicbox.overlap(s)
    x = np.linalg.inv(scipy.linalg.sqrtm(s))
    den = fock2density(hcore, x)  # H core guess

    energy_prev = 0.0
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
