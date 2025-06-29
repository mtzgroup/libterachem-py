"""
PySCF CASSCF with TeraChem IntBox J/K integrals
"""

from terachem import intbox
from terachem_util import use, use_gpubox
from terachem_util.basis import populate_basis_shells
from terachem_util.units import Bohr

import numpy as np
from pyscf import gto, scf, mcscf

import logging

logging.basicConfig(level=logging.INFO)
np.set_printoptions(threshold=8, linewidth=120)

# C6H6, RHF/cc-pVDZ, CASSCF(6,6)
# fmt: off
coords = """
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
"""
# fmt: on

lines = coords.strip().split("\n")
atm_names = [line.split()[0] for line in lines]
coords = np.array([[float(x) for x in line.split()[1:]] for line in lines])

basis = "cc-pvdz"
pq_thre = 1e-15
threspdp = 0.0  # double precision

with (
    use_gpubox([0]),
    use(intbox),
):
    bi = populate_basis_shells(basis, atm_names)
    intbox.update_coors(pq_thre, coords / Bohr)

    def get_jk(mol, dm, with_j=True, with_k=True, *args, **kwargs):
        # PySCF represents quantities in spherical basis
        to_angmom_sph, to_atom_sph = bi.get_reorder_indices_sph()
        to_angmom_cart, to_atom_cart = bi.get_reorder_indices_cart()

        dm = np.asarray(dm, order="C")
        is_single_dm = dm.ndim == 2
        dms = dm[None, ...] if is_single_dm else dm
        n_dm = dms.shape[0]

        vj_list, vk_list = [], []

        for i in range(n_dm):
            dm_i = dms[i]

            dm_work_j = bi.pyscf_to_terachem_rank2(dm_i)
            dm_work_k = bi.pyscf_to_terachem_rank2(dm_i)

            j_raw, k_raw = (
                np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64),
                np.zeros((bi.nao_cart, bi.nao_cart), dtype=np.float64),
            )
            intbox.j_fock_gen(0.0, threspdp, 1.0, 0.0, 0.0, dm_work_j, j_raw)
            intbox.k_fock_gen(0.0, threspdp, 1.0, 0.0, 0.0, dm_work_k, k_raw)

            j_sph = bi.terachem_to_pyscf_rank2(j_raw)
            k_sph = bi.terachem_to_pyscf_rank2(k_raw)

            if with_j:
                vj_list.append(j_sph)
            if with_k:
                vk_list.append(k_sph)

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
        atom=list(zip(atm_names, coords)),
        cart=False,
        verbose=4,
        symmetry=False,
        basis=basis,
    )

    mf = scf.RHF(mol)
    mf.run()

    # PySCF CASSCF reference
    mycas_pyscf = mcscf.CASSCF(mf, 6, 6)
    mo = mycas_pyscf.sort_mo([17, 20, 21, 22, 23, 30])
    mycas_pyscf.verbose = 4
    mycas_pyscf.kernel(mo)
    print("**** CASSCF total energy (PySCF) =", mycas_pyscf.e_tot)

    # Overwrite the default get_jk to apply the new J/K builder
    mycas_tc = mcscf.CASSCF(mf, 6, 6)
    mo = mycas_tc.sort_mo([17, 20, 21, 22, 23, 30])
    mycas_tc.get_jk = get_jk  # type: ignore
    mycas_tc.verbose = 4
    mycas_tc.kernel(mo)
    print("**** CASSCF total energy (TeraChem J/K) =", mycas_tc.e_tot)

    assert abs(mycas_tc.e_tot - mycas_pyscf.e_tot) < 1e-8
