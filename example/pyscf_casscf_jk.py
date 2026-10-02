"""
PySCF CASSCF with TeraChem IntBox J/K integrals
"""

from terachem_box import intbox
from terachem_util.context import use, gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.system import System

import numpy as np
from pyscf import gto, scf, mcscf

import logging

logging.basicConfig(level=logging.INFO)
np.set_printoptions(threshold=8, linewidth=120)

# C6H6, RHF/cc-pVDZ, CASSCF(6,6)
m = System.from_str("""
 H         -1.8688403152        6.4596723700        0.0000000000
 H         -5.6719415207        3.6614533803        0.0000000000
 H         -5.1501633720       -1.0312384249        0.0000000000
 H         -0.8252839841       -2.9257111695        0.0000000000
 H          2.4560390695        4.5651996290        0.0000000000
 H          2.9778172191       -0.1274921836        0.0000000000
 C         -1.6403554620        4.4047589008        0.0000000000
 C         -3.7780918344        2.8318703005        0.0000000000
 C          0.7906742193        3.3398692071        0.0000000000
 C          1.0839675323        0.7020908989        0.0000000000
 C         -1.0537688443       -0.8707977012        0.0000000000
 C         -3.4847985218        0.1940919936        0.0000000000
""")

basis = "6-31gs"
pq_thre = 1e-15
thredp = 0.0
thresp = 0.0
# this is equivalent to a full FP64 precision calculation
# also PySCF's default, and it does not have a mixed precision option

with use(gpubox([0]), intbox):
    bi = populate_basis_shells(intbox, basis, m.atm_names)
    intbox.update_coors(pq_thre, m.geometry)

    def get_jk(mol, dm, with_j=True, with_k=True, *args, **kwargs):
        dm = np.asarray(dm, order="C")
        is_single_dm = dm.ndim == 2
        dms = dm[None, ...] if is_single_dm else dm
        n_dm = dms.shape[0]

        vj_list, vk_list = [], []

        for i in range(n_dm):
            dm_i = dms[i]

            # Transform PySCF spherical to TeraChem cartesian
            dm_cart = bi.spherical_to_cartesian_order2(intbox, dm_i)

            # Compute J and K matrices
            j_raw = np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64)
            k_raw = np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64)
            intbox.j_fock_gen(thresp, thredp, 1.0, 0.0, 0.0, dm_cart, j_raw)
            intbox.k_fock_gen(thresp, thredp, 1.0, 0.0, 0.0, dm_cart, k_raw)

            # Transform back to PySCF spherical
            j_sph = bi.cartesian_to_spherical_order2(intbox, j_raw)
            k_sph = bi.cartesian_to_spherical_order2(intbox, k_raw)

            if with_j:
                vj_list.append(j_sph)
            if with_k:
                vk_list.append(k_sph)

        # Output: match PySCF's convention
        if with_j:
            vj = np.stack(vj_list, axis=0)
            if is_single_dm:
                vj = vj[0]
        else:
            vj = None
        if with_k:
            vk = np.stack(vk_list, axis=0)
            if is_single_dm:
                vk = vk[0]
        else:
            vk = None

        if with_j and with_k:
            return vj, vk
        elif with_j:
            return vj
        elif with_k:
            return vk
        else:
            return None

    mol = gto.M(
        atom=list(zip(m.atm_names, m.geometry)),
        cart=False,
        verbose=4,
        symmetry=False,
        basis=basis,
        unit="Bohr",
    )

    mf = scf.RHF(mol)
    mf.run()

    # PySCF CASSCF reference
    mycas_pyscf = mcscf.CASSCF(mf, 2, 2)
    mo = mycas_pyscf.sort_mo([21, 22])
    mycas_pyscf.verbose = 4
    mycas_pyscf.kernel(mo)
    print("**** CASSCF total energy (PySCF) =", mycas_pyscf.e_tot)

    # Overwrite the default get_jk to apply the new J/K builder
    mycas_tc = mcscf.CASSCF(mf, 2, 2)
    mo = mycas_tc.sort_mo([21, 22])
    mycas_tc.get_jk = get_jk  # type: ignore
    mycas_tc.verbose = 4
    mycas_tc.kernel(mo)
    print("**** CASSCF total energy (TeraChem J/K) =", mycas_tc.e_tot)

    assert np.isclose(mycas_tc.e_tot, mycas_pyscf.e_tot, atol=1e-8)
