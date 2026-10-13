"""
PySCF CASSCF with TeraChem J/K integrals
"""

from terachem_box import intbox
from terachem_util.integral import IntOptions, use_integral
from terachem_util.system import System

import numpy as np
from pyscf import gto, scf, mcscf

import logging

logging.basicConfig(level=logging.INFO)


mol = System.from_str("""
 H  -1.8688403152   6.4596723700   0.0000000000
 H  -5.6719415207   3.6614533803   0.0000000000
 H  -5.1501633720  -1.0312384249   0.0000000000
 H  -0.8252839841  -2.9257111695   0.0000000000
 H   2.4560390695   4.5651996290   0.0000000000
 H   2.9778172191  -0.1274921836   0.0000000000
 C  -1.6403554620   4.4047589008   0.0000000000
 C  -3.7780918344   2.8318703005   0.0000000000
 C   0.7906742193   3.3398692071   0.0000000000
 C   1.0839675323   0.7020908989   0.0000000000
 C  -1.0537688443  -0.8707977012   0.0000000000
 C  -3.4847985218   0.1940919936   0.0000000000
""")
basis = "6-31gs"
mol_pyscf = gto.M(atom=list(zip(mol.atm_names, mol.geometry)), basis=basis, unit="Bohr")


def casscf(mf):
    mc = mcscf.CASSCF(mf, 2, 2)
    return mc.kernel(mc.sort_mo([21, 22]))[0]  # type: ignore


opts = IntOptions(thre_all=1e-14).double()
with use_integral(mol, basis, opts) as intw:
    bi = intw.bi

    def jk(dm, hermi):
        # PySCF works in spherical AOs, TeraChem in Cartesian AOs
        dm_cart = bi.spherical_to_cartesian_order2(intbox, dm)
        j_cart = np.zeros((bi.nao_cart, bi.nao_cart))
        k_cart = np.zeros((bi.nao_cart, bi.nao_cart))
        intw.j_fock(dm_cart, j_cart)
        intw.k_fock(dm_cart, k_cart, symmetric_density=hermi == 1)
        j = bi.cartesian_to_spherical_order2(intbox, j_cart)
        k = bi.cartesian_to_spherical_order2(intbox, k_cart)
        return j, k

    def get_jk(mol, dm, hermi=1, *args, **kwargs):
        dms = np.asarray(dm)
        vj, vk = zip(*(jk(d, hermi) for d in dms.reshape(-1, *dms.shape[-2:])))
        return np.reshape(vj, dms.shape), np.reshape(vk, dms.shape)

    e_pyscf = casscf(scf.RHF(mol_pyscf).run())

    mf = scf.RHF(mol_pyscf)
    mf.get_jk = get_jk  # type: ignore
    e_tc = casscf(mf.run())

print(f"CASSCF energy (PySCF J/K)   : {e_pyscf:.10f}")
print(f"CASSCF energy (TeraChem J/K): {e_tc:.10f}")
assert np.isclose(e_tc, e_pyscf, rtol=0, atol=1e-8)
