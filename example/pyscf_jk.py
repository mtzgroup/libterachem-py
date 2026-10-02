"""
PySCF with TeraChem IntBox J/K integrals
Adapted from https://github.com/pyscf/pyscf/blob/master/examples/scf/43-custom_get_jk.py
"""

from terachem_box import intbox
from terachem_util.context import use, gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.system import System

import numpy as np
from pyscf import gto, scf

import logging

logging.basicConfig(level=logging.INFO)
np.set_printoptions(threshold=8, linewidth=120)


# H2O, RHF/sto-3g
m = System.from_str("""
 O  0.0  0.0   0.0
 H  0.0  1.25  0.735
 H  0.0  1.25 -0.735
""")
basis = "sto-3g"
pq_thre = 1e-15
threspdp = 0.0  # double precision

with use(gpubox([0]), intbox):
    bi = populate_basis_shells(intbox, basis, m.atm_names)
    intbox.update_coors(pq_thre, m.geometry)

    def get_jk(mol, dm, *args, **kwargs):
        # PySCF represents quantities in spherical basis
        dm_cart = bi.spherical_to_cartesian_order2(intbox, dm)
        # zero out, since intbox accumulates
        j = np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64)
        k = np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64)
        intbox.j_fock_gen(0.0, threspdp, 1.0, 0.0, 0.0, dm_cart, j)
        intbox.k_fock_sym(0.0, threspdp, 1.0, 0.0, 0.0, dm_cart, k)
        j_sph = bi.cartesian_to_spherical_order2(intbox, j)
        k_sph = bi.cartesian_to_spherical_order2(intbox, k)
        return j_sph, k_sph

    mol = gto.M(atom=list(zip(m.atm_names, m.geometry)), basis=basis, unit="Bohr")
    # PySCF HF reference
    mf_pyscf = scf.RHF(mol).run()
    print("**** HF total energy (PySCF) =", mf_pyscf.e_tot)

    # Overwrite the default get_jk to apply the new J/K builder
    mf_tc = scf.RHF(mol)
    mf_tc.get_jk = get_jk  # type: ignore
    mf_tc.kernel()
    print("**** HF total energy (TeraChem J/K) =", mf_tc.e_tot)

    assert np.isclose(mf_tc.e_tot, mf_pyscf.e_tot, atol=1e-8)
