"""
PySCF with TeraChem IntBox J/K integrals
Adapted from https://github.com/pyscf/pyscf/blob/master/examples/scf/43-custom_get_jk.py
"""

from terachem import intbox
from terachem_util import use, use_gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.units import Bohr

import numpy as np
from pyscf import gto, scf

import logging

logging.basicConfig(level=logging.INFO)
np.set_printoptions(threshold=8, linewidth=120)

# fmt: off
atm_names = ["H", "H"]
coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.735]])
# fmt: on
basis = "sto-3g"
pq_thre = 1e-15
threspdp = 0.0  # double precision

with (
    use_gpubox([0]),
    use(intbox),
):
    nao, bi = populate_basis_shells(basis, atm_names)
    intbox.update_coors(pq_thre, coords / Bohr)

    def get_jk(mol, dm, *args, **kwargs):
        # PySCF represents quantities in spherical basis
        dm = bi.spherical_to_cartesian_rank2(dm)
        # zero out, since intbox accumulates
        j, k = np.zeros_like(dm), np.zeros_like(dm)
        print(f"density matrix {dm.shape}: {dm.ravel()}")
        intbox.j_fock_gen(0.0, threspdp, 1.0, 0.0, 0.0, dm, j)
        intbox.k_fock_sym(0.0, threspdp, 1.0, 0.0, 0.0, dm, k)
        return bi.cartesian_to_spherical_rank2(j), bi.cartesian_to_spherical_rank2(k)

    mol = gto.M(atom=list(zip(atm_names, coords)), basis=basis)
    # PySCF HF reference
    mf = scf.RHF(mol).run()
    print("HF total energy (PySCF) =", mf.e_tot)

    # Overwrite the default get_jk to apply the new J/K builder
    mf.get_jk = get_jk  # type: ignore
    mf.kernel()
    print("HF total energy (TeraChem J/K) =", mf.e_tot)
