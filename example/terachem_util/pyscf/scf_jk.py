"""
PySCF RHF with TeraChem J/K integrals
Adapted from https://github.com/pyscf/pyscf/blob/master/examples/scf/43-custom_get_jk.py
"""

from terachem_box import intbox
from terachem_util.integral import IntOptions, use_integral
from terachem_util.system import System

import numpy as np
from pyscf import gto, scf

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 O  0.0  0.0   0.0
 H  0.0  1.25  0.735
 H  0.0  1.25 -0.735
""")
basis = "sto-3g"
mol_pyscf = gto.M(atom=list(zip(mol.atm_names, mol.geometry)), basis=basis, unit="Bohr")

opts = IntOptions(thre_all=1e-14).double()
with use_integral(mol, basis, opts) as intw:
    bi = intw.bi

    def get_jk(mol, dm, *args, **kwargs):
        # PySCF works in spherical AOs, TeraChem in Cartesian AOs
        dm_cart = bi.spherical_to_cartesian_order2(intbox, dm)
        j_cart = np.zeros((bi.nao_cart, bi.nao_cart))
        k_cart = np.zeros((bi.nao_cart, bi.nao_cart))
        intw.j_fock(dm_cart, j_cart)
        intw.k_fock(dm_cart, k_cart)
        j = bi.cartesian_to_spherical_order2(intbox, j_cart)
        k = bi.cartesian_to_spherical_order2(intbox, k_cart)
        return j, k

    e_pyscf = scf.RHF(mol_pyscf).kernel()

    mf = scf.RHF(mol_pyscf)
    mf.get_jk = get_jk  # type: ignore
    e_tc = mf.kernel()

print(f"RHF energy (PySCF J/K)   : {e_pyscf:.10f}")
print(f"RHF energy (TeraChem J/K): {e_tc:.10f}")
assert np.isclose(e_tc, e_pyscf, rtol=0, atol=1e-8)  # type: ignore
